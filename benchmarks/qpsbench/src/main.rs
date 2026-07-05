//! qpsbench_eval — library-level QPS benchmark for Zeppelin on real embedding
//! datasets.
//!
//! Flow per run: unique random namespace, create namespace (cosine), ingest
//! the corpus in batches via the WAL writer, compact once into an SQ8 IVF-Flat
//! segment, warm the production manifest cache path, run a serial latency
//! phase, then run 500 closed-loop concurrent queries through the same
//! `execute_query` entry point used by the recall grader.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::env;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use thiserror::Error;
use tokio::process::Command;
use uuid::Uuid;
use zeppelin::cache::manifest_cache::ManifestCache;
use zeppelin::compaction::Compactor;
use zeppelin::config::{Config, StorageBackend, StorageConfig};
use zeppelin::error::ZeppelinError;
use zeppelin::index::quantization::QuantizationType;
use zeppelin::namespace::manager::NamespaceManager;
use zeppelin::query::{execute_query, QueryParams};
use zeppelin::storage::ZeppelinStore;
use zeppelin::types::{ConsistencyLevel, DistanceMetric, VectorEntry};
use zeppelin::wal::manifest::SegmentRef;
use zeppelin::wal::{Manifest, WalReader, WalWriter};

use benchlib::counting::{counting_store, ArtifactClass, GetCounter, ALL_CLASSES};

const INGEST_BATCH_SIZE: usize = 1_000;
const QUERY_MAX_ATTEMPTS: usize = 3;
const DEFAULT_WARMUP_QUERIES: usize = 20;
const DEFAULT_SERIAL_QUERIES: usize = 200;
const DEFAULT_CONCURRENT_QUERIES: usize = 500;
const DEFAULT_RETRIEVAL_TOP_K: usize = 100;
const DEFAULT_MANIFEST_CACHE_TTL_MS: u64 = 500;
const DEFAULT_MIN_CLUSTER_GETS_PER_QUERY: f64 = 5.0;

#[derive(Debug, Error)]
enum QpsbenchError {
    #[error("{0}")]
    Usage(String),
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("utf8 error: {0}")]
    Utf8(#[from] std::str::Utf8Error),
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("zeppelin error: {0}")]
    Zeppelin(#[from] ZeppelinError),
    #[error("invalid qpsbench configuration: {0}")]
    Config(String),
    #[error("dataset integrity check failed: {0}")]
    Data(String),
    #[error("eval integrity check failed: {0}")]
    Integrity(String),
}

type Result<T> = std::result::Result<T, QpsbenchError>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DatasetName {
    Dbpedia100k,
    Dbpedia1m,
    Scifact,
}

impl DatasetName {
    fn parse(value: &str) -> Result<Self> {
        match value {
            "dbpedia100k" => Ok(Self::Dbpedia100k),
            "dbpedia1m" => Ok(Self::Dbpedia1m),
            "scifact" => Ok(Self::Scifact),
            other => Err(QpsbenchError::Usage(format!(
                "invalid --dataset {other}; expected dbpedia100k, dbpedia1m, or scifact"
            ))),
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::Dbpedia100k => "dbpedia100k",
            Self::Dbpedia1m => "dbpedia1m",
            Self::Scifact => "scifact",
        }
    }
}

#[derive(Debug)]
struct Cli {
    dataset: DatasetName,
    nprobe: usize,
    workers: usize,
    data_dir: PathBuf,
    out_prefix: String,
    query_offset: usize,
    json: bool,
    allow_warm_clusters: bool,
    pq_diagnostics: bool,
    pq_diagnostics_out: Option<PathBuf>,
    zeppelin_checkout: PathBuf,
    warmup_queries: usize,
    serial_queries: usize,
    concurrent_queries: usize,
    retrieval_top_k: usize,
    manifest_cache_ttl_ms: u64,
    min_cluster_gets_per_query: f64,
}

#[derive(Debug, Default, Deserialize)]
struct QpsbenchConfig {
    #[serde(flatten)]
    base: QpsbenchSettings,
    #[serde(default)]
    profiles: HashMap<String, QpsbenchSettings>,
}

#[derive(Debug, Default, Deserialize)]
struct QpsbenchSettings {
    dataset: Option<String>,
    nprobe: Option<usize>,
    workers: Option<usize>,
    data_dir: Option<PathBuf>,
    out_prefix: Option<String>,
    query_offset: Option<usize>,
    json: Option<bool>,
    allow_warm_clusters: Option<bool>,
    pq_diagnostics: Option<bool>,
    pq_diagnostics_out: Option<PathBuf>,
    zeppelin_checkout: Option<PathBuf>,
    warmup_queries: Option<usize>,
    serial_queries: Option<usize>,
    concurrent_queries: Option<usize>,
    retrieval_top_k: Option<usize>,
    manifest_cache_ttl_ms: Option<u64>,
    min_cluster_gets_per_query: Option<f64>,
}

impl QpsbenchSettings {
    fn merge(&mut self, other: Self) {
        if other.dataset.is_some() {
            self.dataset = other.dataset;
        }
        if other.nprobe.is_some() {
            self.nprobe = other.nprobe;
        }
        if other.workers.is_some() {
            self.workers = other.workers;
        }
        if other.data_dir.is_some() {
            self.data_dir = other.data_dir;
        }
        if other.out_prefix.is_some() {
            self.out_prefix = other.out_prefix;
        }
        if other.query_offset.is_some() {
            self.query_offset = other.query_offset;
        }
        if other.json.is_some() {
            self.json = other.json;
        }
        if other.allow_warm_clusters.is_some() {
            self.allow_warm_clusters = other.allow_warm_clusters;
        }
        if other.pq_diagnostics.is_some() {
            self.pq_diagnostics = other.pq_diagnostics;
        }
        if other.pq_diagnostics_out.is_some() {
            self.pq_diagnostics_out = other.pq_diagnostics_out;
        }
        if other.zeppelin_checkout.is_some() {
            self.zeppelin_checkout = other.zeppelin_checkout;
        }
        if other.warmup_queries.is_some() {
            self.warmup_queries = other.warmup_queries;
        }
        if other.serial_queries.is_some() {
            self.serial_queries = other.serial_queries;
        }
        if other.concurrent_queries.is_some() {
            self.concurrent_queries = other.concurrent_queries;
        }
        if other.retrieval_top_k.is_some() {
            self.retrieval_top_k = other.retrieval_top_k;
        }
        if other.manifest_cache_ttl_ms.is_some() {
            self.manifest_cache_ttl_ms = other.manifest_cache_ttl_ms;
        }
        if other.min_cluster_gets_per_query.is_some() {
            self.min_cluster_gets_per_query = other.min_cluster_gets_per_query;
        }
    }
}

#[derive(Debug, Deserialize)]
struct DatasetMeta {
    corpus_n: usize,
    query_n: usize,
    dims: usize,
    metric: String,
    gt_k: usize,
    #[serde(default)]
    #[allow(dead_code)]
    reference_ndcg10: Option<f64>,
}

struct Dataset {
    meta: DatasetMeta,
    /// Row-major corpus vectors, `corpus_n * dims` f32.
    corpus: Vec<f32>,
    corpus_ids: Vec<String>,
    /// Row-major query vectors, `query_n * dims` f32.
    queries: Vec<f32>,
    query_ids: Vec<String>,
    /// Flat ground truth, `query_n * gt_k` u32 corpus row indices, best first.
    ground_truth: Vec<u32>,
    /// query_id -> (doc_id -> relevance score); scifact only.
    #[allow(dead_code)]
    qrels: Option<HashMap<String, HashMap<String, u32>>>,
}

#[derive(Debug, Serialize)]
struct Report {
    qps: f64,
    serial_ms: SerialLatencyMs,
    concurrent_ms: ConcurrentLatencyMs,
    recall_at_10: f64,
    recall_at_100: f64,
    gets_per_query_by_class: BTreeMap<String, f64>,
    gets_per_query_mean: f64,
    bytes_per_query_mean: f64,
    policy: PolicyReport,
    nprobe: usize,
    workers: usize,
    query_offset: usize,
    git_commit: String,
    ingest_secs: f64,
    compact_secs: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pq_diagnostics: Option<PqDiagnosticsReport>,
}

#[derive(Debug, Serialize)]
struct SerialLatencyMs {
    mean: f64,
    p50: f64,
    p95: f64,
    p99: f64,
}

#[derive(Debug, Serialize)]
struct ConcurrentLatencyMs {
    p50: f64,
    p95: f64,
    p99: f64,
}

#[derive(Debug, Serialize)]
struct PolicyReport {
    manifest_cache_warm: bool,
    pin_bootstrap: bool,
    clusters_cold: bool,
}

#[derive(Debug)]
struct QueryMeasurement {
    query_idx: usize,
    latency_ms: f64,
    retrieved_rows: Vec<u32>,
    diagnostics: Option<IvfFlatSearchDiagnostics>,
}

struct QueryRunResult {
    retrieved_rows: Vec<u32>,
    diagnostics: Option<IvfFlatSearchDiagnostics>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct IvfRowRef {
    cluster_idx: usize,
}

#[derive(Debug)]
struct IvfFlatSearchDiagnostics {
    scan_clusters: Vec<usize>,
    resident_pq: Option<ResidentPqDiagnostics>,
    final_rows: Vec<IvfRowRef>,
}

#[derive(Debug)]
struct ResidentPqDiagnostics {
    exact_rerank_rows: Vec<IvfRowRef>,
    depth_rows: Vec<PqDepthRows>,
}

#[derive(Debug)]
struct PqDepthRows {
    depth: usize,
    rows: Vec<IvfRowRef>,
}

#[derive(Debug, Serialize)]
struct PqDiagnosticsReport {
    query_count: usize,
    missing_query_diagnostics: usize,
    selected_clusters: CoverageReport,
    exact_rerank_rows: CoverageReport,
    final_rows: CoverageReport,
    pq_depths: BTreeMap<String, CoverageReport>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    per_query_path: Option<String>,
}

#[derive(Debug, Clone, Copy, Serialize)]
struct CoverageReport {
    recall_at_10: f64,
    recall_at_100: f64,
}

#[derive(Debug, Serialize)]
struct PqQueryDiagnosticsLine {
    query_idx: usize,
    query_id: String,
    selected_clusters: CoverageReport,
    exact_rerank_rows: CoverageReport,
    final_rows: CoverageReport,
    pq_depths: BTreeMap<String, CoverageReport>,
}

#[tokio::main]
async fn main() {
    match run().await {
        Ok(()) => {}
        Err(err) => {
            eprintln!("qpsbench_eval error: {err}");
            std::process::exit(1);
        }
    }
}

async fn run() -> Result<()> {
    let Some(cli) = parse_cli(env::args().skip(1))? else {
        println!("{}", usage());
        return Ok(());
    };
    if cli.pq_diagnostics {
        return Err(QpsbenchError::Config(
            "PQ diagnostics are unavailable with the current zeppelin query API".into(),
        ));
    }
    if cli.pq_diagnostics {
        env::set_var("ZEPPELIN_PQ_DIAGNOSTICS", "1");
    }

    if cli.retrieval_top_k < 100 {
        return Err(QpsbenchError::Integrity(format!(
            "retrieval depth is {}; expected at least 100",
            cli.retrieval_top_k
        )));
    }

    let config = Config::load(None)?;
    if config.indexing.quantization != QuantizationType::Scalar {
        return Err(QpsbenchError::Config(format!(
            "qpsbench_eval must measure the production SQ8 path; resolved quantization was {:?}",
            config.indexing.quantization
        )));
    }

    let dataset_dir = cli.data_dir.join(cli.dataset.as_str());
    eprintln!(
        "loading dataset {} from {}",
        cli.dataset.as_str(),
        dataset_dir.display()
    );
    let dataset = Arc::new(load_dataset(cli.dataset, &dataset_dir)?);
    ensure_query_window(&dataset, &cli)?;

    let git_commit = zeppelin_git_commit(&cli.zeppelin_checkout).await?;
    let raw_store = ZeppelinStore::from_config(&minio_storage_config()?)?;
    let (store, counter) = counting_store(&raw_store);

    let namespace = format!("qpsbench-{}-{}", cli.dataset.as_str(), Uuid::new_v4());
    eprintln!("namespace: {namespace}");

    let outcome = evaluate(
        &cli, &config, dataset, &store, &counter, &namespace, git_commit,
    )
    .await;

    // Cleanup runs regardless of eval outcome so failed runs do not leak
    // objects into the bucket; cleanup failure on the success path is fatal.
    let cleanup = cleanup_namespace(&store, &namespace).await;
    let report = outcome?;
    let deleted = cleanup?;
    if deleted == 0 {
        return Err(QpsbenchError::Integrity(format!(
            "cleanup deleted zero objects for namespace {namespace}"
        )));
    }
    eprintln!("cleanup: deleted {deleted} objects under {namespace}/");

    write_report(&cli.out_prefix, cli.nprobe, &report).await?;
    if cli.json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        print_human_report(&report);
    }
    Ok(())
}

fn parse_cli<I>(args: I) -> Result<Option<Cli>>
where
    I: IntoIterator<Item = String>,
{
    let args: Vec<String> = args.into_iter().collect();
    let mut settings = config_settings_from_args(&args)?;

    let mut dataset = settings
        .dataset
        .take()
        .map(|value| DatasetName::parse(&value))
        .transpose()?;
    let mut nprobe = settings.nprobe.unwrap_or(16);
    let mut workers = settings.workers.unwrap_or(8);
    let mut data_dir = settings.data_dir.unwrap_or_else(default_data_dir);
    let mut out_prefix = settings.out_prefix;
    let mut query_offset = settings.query_offset.unwrap_or(0);
    let mut json = settings.json.unwrap_or(false);
    let mut allow_warm_clusters = settings.allow_warm_clusters.unwrap_or(false);
    let mut pq_diagnostics = settings.pq_diagnostics.unwrap_or(false);
    let mut pq_diagnostics_out = settings.pq_diagnostics_out;
    let mut zeppelin_checkout = settings.zeppelin_checkout.unwrap_or_else(|| {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../../zeppelin")
            .to_path_buf()
    });
    let mut warmup_queries = settings.warmup_queries.unwrap_or(DEFAULT_WARMUP_QUERIES);
    let mut serial_queries = settings.serial_queries.unwrap_or(DEFAULT_SERIAL_QUERIES);
    let mut concurrent_queries = settings
        .concurrent_queries
        .unwrap_or(DEFAULT_CONCURRENT_QUERIES);
    let mut retrieval_top_k = settings.retrieval_top_k.unwrap_or(DEFAULT_RETRIEVAL_TOP_K);
    let mut manifest_cache_ttl_ms = settings
        .manifest_cache_ttl_ms
        .unwrap_or(DEFAULT_MANIFEST_CACHE_TTL_MS);
    let mut min_cluster_gets_per_query = settings
        .min_cluster_gets_per_query
        .unwrap_or(DEFAULT_MIN_CLUSTER_GETS_PER_QUERY);

    let mut iter = args.into_iter();
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "--help" | "-h" => return Ok(None),
            "--config" | "--profile" => {
                let _ = next_value(&mut iter, &arg)?;
            }
            "--json" => json = true,
            "--allow-warm-clusters" => allow_warm_clusters = true,
            "--pq-diagnostics" => pq_diagnostics = true,
            "--pq-diagnostics-out" => {
                pq_diagnostics = true;
                pq_diagnostics_out = Some(PathBuf::from(next_value(
                    &mut iter,
                    "--pq-diagnostics-out",
                )?));
            }
            "--dataset" => {
                dataset = Some(DatasetName::parse(&next_value(&mut iter, "--dataset")?)?);
            }
            "--nprobe" => {
                nprobe = parse_positive_usize("--nprobe", &next_value(&mut iter, "--nprobe")?)?;
            }
            "--workers" => {
                workers = parse_positive_usize("--workers", &next_value(&mut iter, "--workers")?)?;
            }
            "--query-offset" => {
                let value = next_value(&mut iter, "--query-offset")?;
                query_offset = value.parse::<usize>().map_err(|_| {
                    QpsbenchError::Usage(format!("--query-offset: invalid value {value}"))
                })?;
            }
            "--out-prefix" => {
                out_prefix = Some(next_value(&mut iter, "--out-prefix")?);
            }
            "--data-dir" => {
                data_dir = PathBuf::from(next_value(&mut iter, "--data-dir")?);
            }
            "--zeppelin-checkout" => {
                zeppelin_checkout = PathBuf::from(next_value(&mut iter, "--zeppelin-checkout")?);
            }
            "--warmup-queries" => {
                warmup_queries = parse_positive_usize(
                    "--warmup-queries",
                    &next_value(&mut iter, "--warmup-queries")?,
                )?;
            }
            "--serial-queries" => {
                serial_queries = parse_positive_usize(
                    "--serial-queries",
                    &next_value(&mut iter, "--serial-queries")?,
                )?;
            }
            "--concurrent-queries" => {
                concurrent_queries = parse_positive_usize(
                    "--concurrent-queries",
                    &next_value(&mut iter, "--concurrent-queries")?,
                )?;
            }
            "--retrieval-top-k" => {
                retrieval_top_k = parse_positive_usize(
                    "--retrieval-top-k",
                    &next_value(&mut iter, "--retrieval-top-k")?,
                )?;
            }
            "--manifest-cache-ttl-ms" => {
                manifest_cache_ttl_ms = parse_positive_u64(
                    "--manifest-cache-ttl-ms",
                    &next_value(&mut iter, "--manifest-cache-ttl-ms")?,
                )?;
            }
            "--min-cluster-gets-per-query" => {
                let value = next_value(&mut iter, "--min-cluster-gets-per-query")?;
                min_cluster_gets_per_query = value.parse::<f64>().map_err(|e| {
                    QpsbenchError::Usage(format!(
                        "--min-cluster-gets-per-query requires a number, got {value}: {e}"
                    ))
                })?;
            }
            other => {
                return Err(QpsbenchError::Usage(format!(
                    "unknown argument {other}\n{}",
                    usage()
                )));
            }
        }
    }

    let dataset = dataset
        .ok_or_else(|| QpsbenchError::Usage(format!("--dataset is required\n{}", usage())))?;
    let out_prefix = out_prefix
        .ok_or_else(|| QpsbenchError::Usage(format!("--out-prefix is required\n{}", usage())))?;

    Ok(Some(Cli {
        dataset,
        nprobe,
        workers,
        data_dir,
        out_prefix,
        query_offset,
        json,
        allow_warm_clusters,
        pq_diagnostics,
        pq_diagnostics_out,
        zeppelin_checkout,
        warmup_queries,
        serial_queries,
        concurrent_queries,
        retrieval_top_k,
        manifest_cache_ttl_ms,
        min_cluster_gets_per_query,
    }))
}

fn config_settings_from_args(args: &[String]) -> Result<QpsbenchSettings> {
    let mut config_path = None;
    let mut profile = "dev".to_string();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--config" => {
                i += 1;
                let value = args
                    .get(i)
                    .ok_or_else(|| QpsbenchError::Usage("--config requires a value".into()))?;
                config_path = Some(PathBuf::from(value));
            }
            "--profile" => {
                i += 1;
                let value = args
                    .get(i)
                    .ok_or_else(|| QpsbenchError::Usage("--profile requires a value".into()))?;
                profile = value.clone();
            }
            _ => {}
        }
        i += 1;
    }

    let Some(path) = config_path else {
        return Ok(QpsbenchSettings::default());
    };
    let content = std::fs::read_to_string(&path)?;
    let mut config: QpsbenchConfig = toml::from_str(&content)
        .map_err(|e| QpsbenchError::Config(format!("{}: {e}", path.display())))?;
    let mut settings = config.base;
    if let Some(profile_settings) = config.profiles.remove(&profile) {
        settings.merge(profile_settings);
    } else if profile != "dev" {
        return Err(QpsbenchError::Usage(format!(
            "profile {profile:?} not found in {}",
            path.display()
        )));
    }
    Ok(settings)
}

fn next_value<I>(iter: &mut I, flag: &str) -> Result<String>
where
    I: Iterator<Item = String>,
{
    iter.next()
        .ok_or_else(|| QpsbenchError::Usage(format!("{flag} requires a value")))
}

fn parse_positive_usize(flag: &str, value: &str) -> Result<usize> {
    let parsed = value.parse::<usize>().map_err(|e| {
        QpsbenchError::Usage(format!(
            "{flag} requires a positive integer, got {value}: {e}"
        ))
    })?;
    if parsed == 0 {
        return Err(QpsbenchError::Usage(format!(
            "{flag} requires a positive integer, got 0"
        )));
    }
    Ok(parsed)
}

fn parse_positive_u64(flag: &str, value: &str) -> Result<u64> {
    let parsed = value.parse::<u64>().map_err(|e| {
        QpsbenchError::Usage(format!(
            "{flag} requires a positive integer, got {value}: {e}"
        ))
    })?;
    if parsed == 0 {
        return Err(QpsbenchError::Usage(format!(
            "{flag} requires a positive integer, got 0"
        )));
    }
    Ok(parsed)
}

fn usage() -> &'static str {
    "usage: qpsbench_eval [--config <path>] [--profile <name>] --dataset dbpedia100k \
     [--nprobe <n>] [--workers <n>] --out-prefix <name> [--query-offset <n>] \
     [--data-dir <path>] [--zeppelin-checkout <path>] [--warmup-queries <n>] [--serial-queries <n>] \
     [--concurrent-queries <n>] [--retrieval-top-k <n>] [--json] \
     [--allow-warm-clusters] [--pq-diagnostics] [--pq-diagnostics-out <path>]"
}

fn default_data_dir() -> PathBuf {
    PathBuf::from("data")
}

fn required_env(name: &str) -> Result<String> {
    env::var(name).map_err(|_| QpsbenchError::Config(format!("{name} is required")))
}

fn minio_storage_config() -> Result<StorageConfig> {
    let backend = env::var("TEST_BACKEND").unwrap_or_else(|_| "minio".to_string());
    if backend != "minio" {
        return Err(QpsbenchError::Config(format!(
            "qpsbench_eval requires TEST_BACKEND=minio, got {backend}"
        )));
    }

    Ok(StorageConfig {
        backend: StorageBackend::S3,
        bucket: required_env("TEST_S3_BUCKET")?,
        s3_region: Some("us-east-1".to_string()),
        s3_endpoint: Some(required_env("MINIO_ENDPOINT")?),
        s3_access_key_id: Some(required_env("MINIO_ACCESS_KEY")?),
        s3_secret_access_key: Some(required_env("MINIO_SECRET_KEY")?),
        s3_allow_http: true,
    })
}

fn load_dataset(name: DatasetName, dir: &Path) -> Result<Dataset> {
    let meta: DatasetMeta = serde_json::from_slice(&std::fs::read(dir.join("meta.json"))?)?;
    if meta.metric != "cosine" {
        return Err(QpsbenchError::Data(format!(
            "dataset metric is {}, harness only supports cosine",
            meta.metric
        )));
    }

    let corpus = read_f32_file(&dir.join("corpus_vectors.f32"), meta.corpus_n * meta.dims)?;
    let corpus_ids = read_id_file(&dir.join("corpus_ids.txt"), meta.corpus_n)?;
    let queries = read_f32_file(&dir.join("query_vectors.f32"), meta.query_n * meta.dims)?;
    let query_ids = read_id_file(&dir.join("query_ids.txt"), meta.query_n)?;
    let ground_truth = read_u32_file(
        &dir.join("ground_truth_top100.u32"),
        meta.query_n * meta.gt_k,
    )?;

    for &row in &ground_truth {
        if row as usize >= meta.corpus_n {
            return Err(QpsbenchError::Data(format!(
                "ground truth row index {row} out of range for corpus of {}",
                meta.corpus_n
            )));
        }
    }

    let qrels = match name {
        DatasetName::Scifact => Some(read_qrels(&dir.join("qrels.tsv"))?),
        DatasetName::Dbpedia100k | DatasetName::Dbpedia1m => None,
    };

    Ok(Dataset {
        meta,
        corpus,
        corpus_ids,
        queries,
        query_ids,
        ground_truth,
        qrels,
    })
}

fn read_f32_file(path: &Path, expected_len: usize) -> Result<Vec<f32>> {
    let bytes = std::fs::read(path)?;
    if bytes.len() != expected_len * 4 {
        return Err(QpsbenchError::Data(format!(
            "{} is {} bytes, expected {} ({} f32 values)",
            path.display(),
            bytes.len(),
            expected_len * 4,
            expected_len
        )));
    }
    Ok(bytes
        .chunks_exact(4)
        .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect())
}

fn read_u32_file(path: &Path, expected_len: usize) -> Result<Vec<u32>> {
    let bytes = std::fs::read(path)?;
    if bytes.len() != expected_len * 4 {
        return Err(QpsbenchError::Data(format!(
            "{} is {} bytes, expected {} ({} u32 values)",
            path.display(),
            bytes.len(),
            expected_len * 4,
            expected_len
        )));
    }
    Ok(bytes
        .chunks_exact(4)
        .map(|chunk| u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect())
}

fn read_id_file(path: &Path, expected_len: usize) -> Result<Vec<String>> {
    let content = std::fs::read_to_string(path)?;
    let ids: Vec<String> = content.lines().map(str::to_string).collect();
    if ids.len() != expected_len {
        return Err(QpsbenchError::Data(format!(
            "{} has {} lines, expected {expected_len}",
            path.display(),
            ids.len()
        )));
    }
    if ids.iter().any(String::is_empty) {
        return Err(QpsbenchError::Data(format!(
            "{} contains empty id lines",
            path.display()
        )));
    }
    Ok(ids)
}

fn read_qrels(path: &Path) -> Result<HashMap<String, HashMap<String, u32>>> {
    let content = std::fs::read_to_string(path)?;
    let mut qrels: HashMap<String, HashMap<String, u32>> = HashMap::new();
    for (line_no, line) in content.lines().enumerate() {
        if line.is_empty() {
            continue;
        }
        let mut parts = line.split('\t');
        let (Some(query_id), Some(doc_id), Some(score)) =
            (parts.next(), parts.next(), parts.next())
        else {
            return Err(QpsbenchError::Data(format!(
                "{} line {}: expected query_id\\tdoc_id\\tscore, got {line:?}",
                path.display(),
                line_no + 1
            )));
        };
        let score: u32 = score.parse().map_err(|e| {
            QpsbenchError::Data(format!(
                "{} line {}: bad relevance score {score:?}: {e}",
                path.display(),
                line_no + 1
            ))
        })?;
        qrels
            .entry(query_id.to_string())
            .or_default()
            .insert(doc_id.to_string(), score);
    }
    if qrels.is_empty() {
        return Err(QpsbenchError::Data(format!(
            "{} contained no qrels",
            path.display()
        )));
    }
    Ok(qrels)
}

fn ensure_query_window(dataset: &Dataset, cli: &Cli) -> Result<()> {
    let required = cli
        .query_offset
        .checked_add(cli.concurrent_queries)
        .ok_or_else(|| QpsbenchError::Usage("--query-offset overflowed".into()))?;
    if required > dataset.meta.query_n {
        return Err(QpsbenchError::Usage(format!(
            "--query-offset {} leaves {} queries, but qpsbench requires {}",
            cli.query_offset,
            dataset.meta.query_n.saturating_sub(cli.query_offset),
            cli.concurrent_queries
        )));
    }
    let serial_required = cli
        .query_offset
        .checked_add(cli.serial_queries)
        .ok_or_else(|| QpsbenchError::Usage("--query-offset overflowed".into()))?;
    if serial_required > dataset.meta.query_n {
        return Err(QpsbenchError::Usage(format!(
            "--query-offset {} leaves {} queries, but serial phase requires {}",
            cli.query_offset,
            dataset.meta.query_n.saturating_sub(cli.query_offset),
            cli.serial_queries
        )));
    }
    let warmup_required = cli
        .query_offset
        .checked_add(cli.warmup_queries)
        .ok_or_else(|| QpsbenchError::Usage("--query-offset overflowed".into()))?;
    if warmup_required > dataset.meta.query_n {
        return Err(QpsbenchError::Usage(format!(
            "--query-offset {} leaves {} queries, but warmup requires {}",
            cli.query_offset,
            dataset.meta.query_n.saturating_sub(cli.query_offset),
            cli.warmup_queries
        )));
    }
    if dataset.meta.gt_k < cli.retrieval_top_k {
        return Err(QpsbenchError::Data(format!(
            "ground truth depth is {}, expected at least {}",
            dataset.meta.gt_k, cli.retrieval_top_k
        )));
    }
    Ok(())
}

async fn evaluate(
    cli: &Cli,
    config: &Config,
    dataset: Arc<Dataset>,
    store: &ZeppelinStore,
    counter: &GetCounter,
    namespace: &str,
    git_commit: String,
) -> Result<Report> {
    let dims = dataset.meta.dims;

    // --- Ingest ---
    let ingest_start = Instant::now();
    let manager = NamespaceManager::new(store.clone());
    manager
        .create(namespace, dims, DistanceMetric::Cosine)
        .await?;

    let writer = WalWriter::new(store.clone());
    let mut ingested = 0usize;
    while ingested < dataset.meta.corpus_n {
        let batch_end = (ingested + INGEST_BATCH_SIZE).min(dataset.meta.corpus_n);
        let mut batch = Vec::with_capacity(batch_end - ingested);
        for row in ingested..batch_end {
            batch.push(VectorEntry {
                id: dataset.corpus_ids[row].clone(),
                values: dataset.corpus[row * dims..(row + 1) * dims].to_vec(),
                attributes: None,
            });
        }
        let (_fragment, _manifest) = writer.append(namespace, batch, Vec::new()).await?;
        ingested = batch_end;
        if ingested % 10_000 == 0 || ingested == dataset.meta.corpus_n {
            eprintln!(
                "ingested {ingested}/{} vectors ({:.1}s)",
                dataset.meta.corpus_n,
                ingest_start.elapsed().as_secs_f64()
            );
        }
    }
    let ingest_secs = ingest_start.elapsed().as_secs_f64();

    // --- Compact ---
    let compact_start = Instant::now();
    let compactor = Compactor::new(
        store.clone(),
        WalReader::new(store.clone()),
        config.compaction.clone(),
        config.indexing.clone(),
    );
    let result = compactor.compact(namespace).await?;
    if result.segment_id.is_none() {
        return Err(QpsbenchError::Integrity(
            "compaction did not produce a segment".into(),
        ));
    }
    let compact_secs = compact_start.elapsed().as_secs_f64();
    eprintln!("compaction finished in {compact_secs:.1}s");

    let (actual_clusters, segment_quantization, _active_segment) =
        verify_compacted_segment(store, namespace, dataset.meta.corpus_n).await?;
    if segment_quantization != QuantizationType::Scalar {
        return Err(QpsbenchError::Integrity(format!(
            "active segment quantization is {segment_quantization:?}, expected Scalar/SQ8"
        )));
    }
    if cli.nprobe > actual_clusters {
        return Err(QpsbenchError::Usage(format!(
            "--nprobe {} exceeds compacted cluster count {actual_clusters}",
            cli.nprobe
        )));
    }

    let corpus_row_by_id = Arc::new(corpus_row_lookup(&dataset)?);
    let row_locations: Option<Arc<HashMap<String, IvfRowRef>>> = None;
    let manifest_cache = Arc::new(ManifestCache::new(Duration::from_millis(
        cli.manifest_cache_ttl_ms,
    )));

    // --- Warmup ---
    eprintln!(
        "warmup: {} queries with manifest cache TTL {}ms",
        cli.warmup_queries, cli.manifest_cache_ttl_ms
    );
    counter.reset();
    let wal_reader = WalReader::new(store.clone());
    for rel_idx in 0..cli.warmup_queries {
        let query_idx = cli.query_offset + rel_idx;
        let _ = run_query_with_retries(QueryRun {
            store,
            wal_reader: &wal_reader,
            dataset: &dataset,
            corpus_row_by_id: &corpus_row_by_id,
            namespace,
            query_idx,
            nprobe: cli.nprobe,
            oversample_factor: config.indexing.oversample_factor,
            manifest_cache: &manifest_cache,
            retrieval_top_k: cli.retrieval_top_k,
        })
        .await?;
    }

    // --- Serial latency phase ---
    eprintln!("serial phase: {} sequential queries", cli.serial_queries);
    let mut serial_latencies_ms = Vec::with_capacity(cli.serial_queries);
    for rel_idx in 0..cli.serial_queries {
        let query_idx = cli.query_offset + rel_idx;
        let request_start = Instant::now();
        let _ = run_query_with_retries(QueryRun {
            store,
            wal_reader: &wal_reader,
            dataset: &dataset,
            corpus_row_by_id: &corpus_row_by_id,
            namespace,
            query_idx,
            nprobe: cli.nprobe,
            oversample_factor: config.indexing.oversample_factor,
            manifest_cache: &manifest_cache,
            retrieval_top_k: cli.retrieval_top_k,
        })
        .await?;
        serial_latencies_ms.push(request_start.elapsed().as_secs_f64() * 1000.0);
        if (rel_idx + 1) % 50 == 0 || rel_idx + 1 == cli.serial_queries {
            eprintln!("serial queried {}/{}", rel_idx + 1, cli.serial_queries);
        }
    }
    let serial_ms = serial_latency_stats(&serial_latencies_ms)?;

    // --- Concurrent QPS phase ---
    eprintln!(
        "concurrent phase: {} closed-loop workers, {} total queries",
        cli.workers, cli.concurrent_queries
    );
    counter.reset();
    let wall_start = Instant::now();
    let mut handles = Vec::with_capacity(cli.workers);
    for worker_id in 0..cli.workers {
        let store = store.clone();
        let dataset = Arc::clone(&dataset);
        let corpus_row_by_id = Arc::clone(&corpus_row_by_id);
        let namespace = namespace.to_string();
        let manifest_cache = Arc::clone(&manifest_cache);
        let nprobe = cli.nprobe;
        let oversample_factor = config.indexing.oversample_factor;
        let query_offset = cli.query_offset;
        let workers = cli.workers;
        let concurrent_queries = cli.concurrent_queries;
        let retrieval_top_k = cli.retrieval_top_k;

        handles.push(tokio::spawn(async move {
            let wal_reader = WalReader::new(store.clone());
            let mut measurements = Vec::new();
            let mut rel_idx = worker_id;
            while rel_idx < concurrent_queries {
                let query_idx = query_offset + rel_idx;
                let request_start = Instant::now();
                let query_result = run_query_with_retries(QueryRun {
                    store: &store,
                    wal_reader: &wal_reader,
                    dataset: &dataset,
                    corpus_row_by_id: &corpus_row_by_id,
                    namespace: &namespace,
                    query_idx,
                    nprobe,
                    oversample_factor,
                    manifest_cache: &manifest_cache,
                    retrieval_top_k,
                })
                .await?;
                measurements.push(QueryMeasurement {
                    query_idx,
                    latency_ms: request_start.elapsed().as_secs_f64() * 1000.0,
                    retrieved_rows: query_result.retrieved_rows,
                    diagnostics: query_result.diagnostics,
                });
                rel_idx += workers;
            }
            Ok::<_, QpsbenchError>(measurements)
        }));
    }

    let mut measurements = Vec::with_capacity(cli.concurrent_queries);
    for handle in handles {
        let worker_measurements = handle
            .await
            .map_err(|err| QpsbenchError::Integrity(format!("worker task failed: {err}")))??;
        measurements.extend(worker_measurements);
    }
    let wall_secs = wall_start.elapsed().as_secs_f64();
    if measurements.len() != cli.concurrent_queries {
        return Err(QpsbenchError::Integrity(format!(
            "concurrent phase recorded {} queries, expected {}",
            measurements.len(),
            cli.concurrent_queries
        )));
    }

    let qps = cli.concurrent_queries as f64 / wall_secs;
    let concurrent_latencies_ms: Vec<f64> = measurements
        .iter()
        .map(|measurement| measurement.latency_ms)
        .collect();
    let concurrent_ms = concurrent_latency_stats(&concurrent_latencies_ms)?;
    let (recall_at_10, recall_at_100) = recall_from_measurements(&dataset, &measurements)?;
    let pq_diagnostics = if cli.pq_diagnostics {
        let row_locations = row_locations.as_ref().ok_or_else(|| {
            QpsbenchError::Integrity("PQ diagnostics requested without row locations".into())
        })?;
        Some(write_pq_diagnostics_report(cli, &dataset, &measurements, row_locations).await?)
    } else {
        None
    };
    let gets_per_query_by_class = gets_per_query_by_class(counter, cli.concurrent_queries);
    let gets_per_query_mean = counter.total_gets() as f64 / cli.concurrent_queries as f64;
    let bytes_per_query_mean = counter.total_get_bytes() as f64 / cli.concurrent_queries as f64;

    if counter.gets_for(ArtifactClass::Wal) != 0 {
        return Err(QpsbenchError::Integrity(
            "concurrent phase performed WAL GETs; eventual reads must be segment-only here".into(),
        ));
    }

    let cluster_gets_per_query =
        counter.gets_for(ArtifactClass::Cluster) as f64 / cli.concurrent_queries as f64;
    let clusters_cold = cluster_gets_per_query >= cli.min_cluster_gets_per_query;
    if !clusters_cold {
        if cli.allow_warm_clusters {
            eprintln!(
                "WARN cluster GETs/query {cluster_gets_per_query:.2} below cold-policy floor \
                 {:.2}; continuing because --allow-warm-clusters was set",
                cli.min_cluster_gets_per_query
            );
        } else {
            return Err(QpsbenchError::Integrity(format!(
                "cluster GETs/query {cluster_gets_per_query:.2} below cold-policy floor \
                 {:.2}; rerun only with --allow-warm-clusters if intentional",
                cli.min_cluster_gets_per_query
            )));
        }
    }

    Ok(Report {
        qps,
        serial_ms,
        concurrent_ms,
        recall_at_10,
        recall_at_100,
        gets_per_query_by_class,
        gets_per_query_mean,
        bytes_per_query_mean,
        policy: PolicyReport {
            manifest_cache_warm: true,
            pin_bootstrap: false,
            clusters_cold,
        },
        nprobe: cli.nprobe,
        workers: cli.workers,
        query_offset: cli.query_offset,
        git_commit,
        ingest_secs,
        compact_secs,
        pq_diagnostics,
    })
}

fn corpus_row_lookup(dataset: &Dataset) -> Result<HashMap<String, u32>> {
    let corpus_row_by_id: HashMap<String, u32> = dataset
        .corpus_ids
        .iter()
        .enumerate()
        .map(|(row, id)| (id.clone(), row as u32))
        .collect();
    if corpus_row_by_id.len() != dataset.meta.corpus_n {
        return Err(QpsbenchError::Data(
            "corpus ids are not unique; recall mapping would be ambiguous".into(),
        ));
    }
    Ok(corpus_row_by_id)
}

async fn write_pq_diagnostics_report(
    cli: &Cli,
    dataset: &Dataset,
    measurements: &[QueryMeasurement],
    row_locations: &HashMap<String, IvfRowRef>,
) -> Result<PqDiagnosticsReport> {
    let mut selected = CoverageAccumulator::default();
    let mut exact_rerank = CoverageAccumulator::default();
    let mut final_rows = CoverageAccumulator::default();
    let mut depth_accumulators: BTreeMap<usize, CoverageAccumulator> = BTreeMap::new();
    let mut missing_query_diagnostics = 0usize;
    let mut per_query_lines = Vec::new();

    for measurement in measurements {
        let Some(diagnostics) = measurement.diagnostics.as_ref() else {
            missing_query_diagnostics += 1;
            continue;
        };
        let gt_locations = ground_truth_locations(
            dataset,
            row_locations,
            measurement.query_idx,
            cli.retrieval_top_k,
        )?;
        let scan_clusters: HashSet<usize> = diagnostics.scan_clusters.iter().copied().collect();
        let selected_report = coverage_by_predicate(&gt_locations, |row| {
            scan_clusters.contains(&row.cluster_idx)
        });
        selected.add(selected_report);

        let exact_report = diagnostics
            .resident_pq
            .as_ref()
            .map(|pq| {
                let rows: HashSet<IvfRowRef> = pq.exact_rerank_rows.iter().copied().collect();
                coverage_by_predicate(&gt_locations, |row| rows.contains(row))
            })
            .unwrap_or(CoverageReport {
                recall_at_10: 0.0,
                recall_at_100: 0.0,
            });
        exact_rerank.add(exact_report);

        let final_set: HashSet<IvfRowRef> = diagnostics.final_rows.iter().copied().collect();
        let final_report = coverage_by_predicate(&gt_locations, |row| final_set.contains(row));
        final_rows.add(final_report);

        let mut per_query_depths = BTreeMap::new();
        if let Some(pq) = diagnostics.resident_pq.as_ref() {
            for depth_rows in &pq.depth_rows {
                let rows: HashSet<IvfRowRef> = depth_rows.rows.iter().copied().collect();
                let report = coverage_by_predicate(&gt_locations, |row| rows.contains(row));
                depth_accumulators
                    .entry(depth_rows.depth)
                    .or_default()
                    .add(report);
                per_query_depths.insert(depth_rows.depth.to_string(), report);
            }
        }

        per_query_lines.push(PqQueryDiagnosticsLine {
            query_idx: measurement.query_idx,
            query_id: dataset.query_ids[measurement.query_idx].clone(),
            selected_clusters: selected_report,
            exact_rerank_rows: exact_report,
            final_rows: final_report,
            pq_depths: per_query_depths,
        });
    }

    let per_query_path = pq_diagnostics_output_path(cli);
    if let Some(path) = per_query_path.as_ref() {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                tokio::fs::create_dir_all(parent).await?;
            }
        }
        let mut jsonl = String::new();
        for line in &per_query_lines {
            jsonl.push_str(&serde_json::to_string(line)?);
            jsonl.push('\n');
        }
        tokio::fs::write(path, jsonl).await?;
    }

    Ok(PqDiagnosticsReport {
        query_count: measurements.len(),
        missing_query_diagnostics,
        selected_clusters: selected.finish(),
        exact_rerank_rows: exact_rerank.finish(),
        final_rows: final_rows.finish(),
        pq_depths: depth_accumulators
            .into_iter()
            .map(|(depth, accumulator)| (depth.to_string(), accumulator.finish()))
            .collect(),
        per_query_path: per_query_path.map(|path| path.display().to_string()),
    })
}

fn pq_diagnostics_output_path(cli: &Cli) -> Option<PathBuf> {
    if let Some(path) = &cli.pq_diagnostics_out {
        return Some(path.clone());
    }
    if !cli.pq_diagnostics {
        return None;
    }
    Some(PathBuf::from(format!(
        "{}_np{}_pqdiag.jsonl",
        cli.out_prefix, cli.nprobe
    )))
}

fn ground_truth_locations(
    dataset: &Dataset,
    row_locations: &HashMap<String, IvfRowRef>,
    query_idx: usize,
    retrieval_top_k: usize,
) -> Result<Vec<IvfRowRef>> {
    let gt =
        &dataset.ground_truth[query_idx * dataset.meta.gt_k..(query_idx + 1) * dataset.meta.gt_k];
    gt.iter()
        .take(retrieval_top_k)
        .map(|&row| {
            let id = dataset.corpus_ids.get(row as usize).ok_or_else(|| {
                QpsbenchError::Integrity(format!("ground-truth row {row} out of corpus-id range"))
            })?;
            row_locations.get(id).copied().ok_or_else(|| {
                QpsbenchError::Integrity(format!(
                    "ground-truth vector id {id} missing from IVF row-location map"
                ))
            })
        })
        .collect()
}

fn coverage_by_predicate<F>(gt_locations: &[IvfRowRef], mut contains: F) -> CoverageReport
where
    F: FnMut(&IvfRowRef) -> bool,
{
    CoverageReport {
        recall_at_10: coverage_at_k(gt_locations, 10, &mut contains),
        recall_at_100: coverage_at_k(gt_locations, 100, &mut contains),
    }
}

fn coverage_at_k<F>(gt_locations: &[IvfRowRef], k: usize, contains: &mut F) -> f64
where
    F: FnMut(&IvfRowRef) -> bool,
{
    let hits = gt_locations
        .iter()
        .take(k)
        .filter(|row| contains(row))
        .count();
    hits as f64 / k as f64
}

#[derive(Default)]
struct CoverageAccumulator {
    count: usize,
    recall_at_10: f64,
    recall_at_100: f64,
}

impl CoverageAccumulator {
    fn add(&mut self, report: CoverageReport) {
        self.count += 1;
        self.recall_at_10 += report.recall_at_10;
        self.recall_at_100 += report.recall_at_100;
    }

    fn finish(self) -> CoverageReport {
        if self.count == 0 {
            return CoverageReport {
                recall_at_10: 0.0,
                recall_at_100: 0.0,
            };
        }
        CoverageReport {
            recall_at_10: self.recall_at_10 / self.count as f64,
            recall_at_100: self.recall_at_100 / self.count as f64,
        }
    }
}

struct QueryRun<'a> {
    store: &'a ZeppelinStore,
    wal_reader: &'a WalReader,
    dataset: &'a Dataset,
    corpus_row_by_id: &'a HashMap<String, u32>,
    namespace: &'a str,
    query_idx: usize,
    nprobe: usize,
    oversample_factor: usize,
    manifest_cache: &'a Arc<ManifestCache>,
    retrieval_top_k: usize,
}

async fn run_query_with_retries(params: QueryRun<'_>) -> Result<QueryRunResult> {
    let QueryRun {
        store,
        wal_reader,
        dataset,
        corpus_row_by_id,
        namespace,
        query_idx,
        nprobe,
        oversample_factor,
        manifest_cache,
        retrieval_top_k,
    } = params;

    let dims = dataset.meta.dims;
    let query_id = &dataset.query_ids[query_idx];
    let query = &dataset.queries[query_idx * dims..(query_idx + 1) * dims];

    // Bounded retry for transient object-store failures (shared MinIO can
    // drop connections mid-body). Retries are logged loudly; persistent
    // failures still abort the run.
    let mut attempt = 0usize;
    let response = loop {
        attempt += 1;
        let result = execute_query(QueryParams {
            store,
            wal_reader,
            namespace,
            query,
            top_k: retrieval_top_k,
            nprobe,
            filter: None,
            consistency: ConsistencyLevel::Eventual,
            distance_metric: DistanceMetric::Cosine,
            oversample_factor,
            rerank_coalesce_gap_bytes: zeppelin::config::DEFAULT_RERANK_COALESCE_GAP_BYTES,
            cache: None,
            manifest_cache: Some(manifest_cache),
        })
        .await;
        match result {
            Ok(response) => break response,
            Err(err) if attempt < QUERY_MAX_ATTEMPTS => {
                eprintln!(
                    "WARN query {query_id} attempt {attempt}/{QUERY_MAX_ATTEMPTS} failed: \
                     {err}; retrying"
                );
                tokio::time::sleep(Duration::from_millis(500 * attempt as u64)).await;
            }
            Err(err) => return Err(err.into()),
        }
    };

    if response.scanned_fragments != 0 {
        return Err(QpsbenchError::Integrity(format!(
            "query {query_id} scanned {} WAL fragments; expected compacted segment-only reads",
            response.scanned_fragments
        )));
    }
    if response.scanned_segments != 1 {
        return Err(QpsbenchError::Integrity(format!(
            "query {query_id} scanned {} segments; expected exactly one",
            response.scanned_segments
        )));
    }
    if response.results.len() < retrieval_top_k {
        return Err(QpsbenchError::Integrity(format!(
            "query {query_id} returned {} results; retrieval depth must be at least {}",
            response.results.len(),
            retrieval_top_k
        )));
    }

    let retrieved_rows = response
        .results
        .iter()
        .map(|result| {
            corpus_row_by_id
                .get(result.id.as_str())
                .copied()
                .ok_or_else(|| {
                    QpsbenchError::Integrity(format!(
                        "query {query_id} returned unknown vector id {}",
                        result.id
                    ))
                })
        })
        .collect::<Result<Vec<_>>>()?;

    Ok(QueryRunResult {
        retrieved_rows,
        diagnostics: None,
    })
}

fn recall_from_measurements(
    dataset: &Dataset,
    measurements: &[QueryMeasurement],
) -> Result<(f64, f64)> {
    let gt_k = dataset.meta.gt_k;
    let mut recall_at_10 = 0.0f64;
    let mut recall_at_100 = 0.0f64;
    for measurement in measurements {
        let gt =
            &dataset.ground_truth[measurement.query_idx * gt_k..(measurement.query_idx + 1) * gt_k];
        recall_at_10 += recall_at_k(&measurement.retrieved_rows, gt, 10);
        recall_at_100 += recall_at_k(&measurement.retrieved_rows, gt, 100);
    }
    let query_n = measurements.len() as f64;
    Ok((recall_at_10 / query_n, recall_at_100 / query_n))
}

/// recall@k = |retrieved_top_k ∩ GT_top_k| / k, with GT truncated to top-k.
fn recall_at_k(retrieved: &[u32], ground_truth: &[u32], k: usize) -> f64 {
    let gt_top_k: HashSet<u32> = ground_truth.iter().take(k).copied().collect();
    let hits = retrieved
        .iter()
        .take(k)
        .filter(|row| gt_top_k.contains(row))
        .count();
    hits as f64 / k as f64
}

fn serial_latency_stats(samples_ms: &[f64]) -> Result<SerialLatencyMs> {
    if samples_ms.is_empty() {
        return Err(QpsbenchError::Integrity(
            "cannot compute serial latency stats from zero samples".into(),
        ));
    }
    Ok(SerialLatencyMs {
        mean: samples_ms.iter().sum::<f64>() / samples_ms.len() as f64,
        p50: percentile_ms(samples_ms, 0.50)?,
        p95: percentile_ms(samples_ms, 0.95)?,
        p99: percentile_ms(samples_ms, 0.99)?,
    })
}

fn concurrent_latency_stats(samples_ms: &[f64]) -> Result<ConcurrentLatencyMs> {
    if samples_ms.is_empty() {
        return Err(QpsbenchError::Integrity(
            "cannot compute concurrent latency stats from zero samples".into(),
        ));
    }
    Ok(ConcurrentLatencyMs {
        p50: percentile_ms(samples_ms, 0.50)?,
        p95: percentile_ms(samples_ms, 0.95)?,
        p99: percentile_ms(samples_ms, 0.99)?,
    })
}

fn percentile_ms(samples_ms: &[f64], percentile: f64) -> Result<f64> {
    if samples_ms.is_empty() {
        return Err(QpsbenchError::Integrity(
            "cannot compute percentile from zero samples".into(),
        ));
    }
    let mut sorted = samples_ms.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let rank = (percentile * sorted.len() as f64).ceil() as usize;
    let idx = rank.saturating_sub(1).min(sorted.len() - 1);
    Ok(sorted[idx])
}

fn gets_per_query_by_class(counter: &GetCounter, query_count: usize) -> BTreeMap<String, f64> {
    ALL_CLASSES
        .iter()
        .map(|&class| {
            (
                class.name().to_string(),
                counter.gets_for(class) as f64 / query_count as f64,
            )
        })
        .filter(|(_, per_query)| *per_query > 0.0)
        .collect()
}

async fn verify_compacted_segment(
    store: &ZeppelinStore,
    namespace: &str,
    expected_vectors: usize,
) -> Result<(usize, QuantizationType, SegmentRef)> {
    let manifest = Manifest::read(store, namespace)
        .await?
        .ok_or_else(|| QpsbenchError::Integrity("manifest missing after compaction".into()))?;
    let active_segment_id = manifest
        .active_segment
        .as_ref()
        .ok_or_else(|| QpsbenchError::Integrity("no active segment after compaction".into()))?;
    let segment = manifest
        .segments
        .iter()
        .find(|candidate| candidate.id == *active_segment_id)
        .ok_or_else(|| {
            QpsbenchError::Integrity(format!(
                "active segment {active_segment_id} missing from manifest segments"
            ))
        })?;

    if !manifest.uncompacted_fragments().is_empty() {
        return Err(QpsbenchError::Integrity(format!(
            "compaction left {} WAL fragments; queries would include a WAL path",
            manifest.uncompacted_fragments().len()
        )));
    }
    if segment.vector_count != expected_vectors {
        return Err(QpsbenchError::Integrity(format!(
            "compacted segment has {} vectors, expected {expected_vectors}",
            segment.vector_count
        )));
    }
    if segment.hierarchical {
        return Err(QpsbenchError::Integrity(
            "active segment is hierarchical, expected IVF-Flat".into(),
        ));
    }
    if segment.cluster_count == 0 {
        return Err(QpsbenchError::Integrity(
            "active segment has zero clusters".into(),
        ));
    }
    Ok((segment.cluster_count, segment.quantization, segment.clone()))
}

async fn cleanup_namespace(store: &ZeppelinStore, namespace: &str) -> Result<usize> {
    let prefix = format!("{namespace}/");
    Ok(store.delete_prefix(&prefix).await?)
}

async fn zeppelin_git_commit(checkout: &Path) -> Result<String> {
    let output = Command::new("git")
        .arg("-C")
        .arg(checkout)
        .args(["rev-parse", "HEAD"])
        .output()
        .await?;
    if !output.status.success() {
        let stderr = std::str::from_utf8(&output.stderr)?;
        return Err(QpsbenchError::Config(format!(
            "failed to read zeppelin git commit: {stderr}"
        )));
    }
    Ok(std::str::from_utf8(&output.stdout)?.trim().to_string())
}

async fn write_report(prefix: &str, nprobe: usize, report: &Report) -> Result<()> {
    let results_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("results");
    tokio::fs::create_dir_all(&results_dir).await?;
    let path = results_dir.join(format!("{prefix}_np{nprobe}.json"));
    tokio::fs::write(&path, serde_json::to_vec_pretty(report)?).await?;
    eprintln!("wrote {}", path.display());
    Ok(())
}

fn print_human_report(report: &Report) {
    println!("qpsbench_eval");
    println!(
        "qps={:.2} nprobe={} workers={} query_offset={}",
        report.qps, report.nprobe, report.workers, report.query_offset
    );
    println!(
        "serial_ms: mean={:.2} p50={:.2} p95={:.2} p99={:.2}",
        report.serial_ms.mean, report.serial_ms.p50, report.serial_ms.p95, report.serial_ms.p99
    );
    println!(
        "concurrent_ms: p50={:.2} p95={:.2} p99={:.2}",
        report.concurrent_ms.p50, report.concurrent_ms.p95, report.concurrent_ms.p99
    );
    println!(
        "recall: @10={:.4} @100={:.4}",
        report.recall_at_10, report.recall_at_100
    );
    println!(
        "gets/query: total={:.2} bytes={:.0}",
        report.gets_per_query_mean, report.bytes_per_query_mean
    );
    for (class, per_query) in &report.gets_per_query_by_class {
        println!("  {class:<10} {per_query:.2}/query");
    }
    println!(
        "policy: manifest_cache_warm={} pin_bootstrap={} clusters_cold={}",
        report.policy.manifest_cache_warm, report.policy.pin_bootstrap, report.policy.clusters_cold
    );
    println!("git_commit={}", report.git_commit);
}
