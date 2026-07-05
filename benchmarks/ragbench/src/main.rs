//! ragbench_eval — benchmarks the Zeppelin vector engine on real-embedding
//! datasets (dbpedia100k, scifact) against exact ground truth.
//!
//! Flow per run: unique random namespace, create namespace (cosine), ingest
//! the corpus in batches via the WAL writer, compact once into an SQ8
//! IVF-Flat segment, then run every query at consistency=eventual with the
//! requested nprobe. Reports recall@10/recall@100 vs exact ground truth,
//! nDCG@10 from qrels (scifact), mean ms/query, and GETs/query by artifact
//! class via a counting `ObjectStore` wrapper.

use std::collections::HashMap;
use std::env;
use std::fmt;
use std::path::{Path, PathBuf};
use std::time::Instant;

use serde::{Deserialize, Serialize};
use thiserror::Error;
use uuid::Uuid;
use zeppelin::compaction::Compactor;
use zeppelin::config::{Config, StorageBackend, StorageConfig};
use zeppelin::error::ZeppelinError;
use zeppelin::index::quantization::QuantizationType;
use zeppelin::namespace::manager::NamespaceManager;
use zeppelin::query::{execute_query, QueryParams};
use zeppelin::storage::ZeppelinStore;
use zeppelin::types::{ConsistencyLevel, DistanceMetric, VectorEntry};
use zeppelin::wal::{Manifest, WalReader, WalWriter};

use benchlib::counting::{counting_store, ArtifactClass, ClassStats, GetCounter, ALL_CLASSES};

const INGEST_BATCH_SIZE: usize = 1_000;
/// Max attempts per query; retries cover transient object-store failures on
/// a shared MinIO (e.g. "error decoding response body" mid-GET).
const QUERY_MAX_ATTEMPTS: usize = 3;
const RECALL_KS: [usize; 2] = [10, 100];
const NDCG_K: usize = 10;

#[derive(Debug, Error)]
enum RagbenchError {
    #[error("{0}")]
    Usage(String),
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("zeppelin error: {0}")]
    Zeppelin(#[from] ZeppelinError),
    #[error("invalid ragbench configuration: {0}")]
    Config(String),
    #[error("dataset integrity check failed: {0}")]
    Data(String),
    #[error("eval integrity check failed: {0}")]
    Integrity(String),
}

type Result<T> = std::result::Result<T, RagbenchError>;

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
            other => Err(RagbenchError::Usage(format!(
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

#[derive(Debug, Clone, Copy)]
enum NprobeArg {
    Count(usize),
    All,
}

impl fmt::Display for NprobeArg {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Count(value) => write!(f, "{value}"),
            Self::All => write!(f, "all"),
        }
    }
}

#[derive(Debug)]
struct Cli {
    dataset: DatasetName,
    /// One or more nprobe values (comma-separated on the CLI). All values
    /// are evaluated against the SAME ingested+compacted index in one run.
    nprobes: Vec<NprobeArg>,
    top_k: usize,
    data_dir: PathBuf,
    json: bool,
    /// Evaluate only the first N queries per nprobe (explicit subset;
    /// recorded in the report as query_count vs dataset query_n). Either one
    /// value applied to every nprobe or one per nprobe. Empty = all queries.
    query_limits: Vec<usize>,
    /// If set, write each nprobe's report to `<prefix>_np<n>.json` as soon
    /// as that phase completes (crash-resilient partial results).
    out_prefix: Option<String>,
    /// Skip the first N queries before applying --query-limit (dev/holdout
    /// query-split support: executor runs offset 0, verifier runs offset 500).
    query_offset: usize,
}

#[derive(Debug, Default, Deserialize)]
struct RagbenchConfig {
    #[serde(flatten)]
    base: RagbenchSettings,
    #[serde(default)]
    profiles: HashMap<String, RagbenchSettings>,
}

#[derive(Debug, Default, Deserialize)]
struct RagbenchSettings {
    dataset: Option<String>,
    nprobe: Option<String>,
    top_k: Option<usize>,
    data_dir: Option<PathBuf>,
    json: Option<bool>,
    query_limit: Option<String>,
    out_prefix: Option<String>,
    query_offset: Option<usize>,
}

impl RagbenchSettings {
    fn merge(&mut self, other: Self) {
        if other.dataset.is_some() {
            self.dataset = other.dataset;
        }
        if other.nprobe.is_some() {
            self.nprobe = other.nprobe;
        }
        if other.top_k.is_some() {
            self.top_k = other.top_k;
        }
        if other.data_dir.is_some() {
            self.data_dir = other.data_dir;
        }
        if other.json.is_some() {
            self.json = other.json;
        }
        if other.query_limit.is_some() {
            self.query_limit = other.query_limit;
        }
        if other.out_prefix.is_some() {
            self.out_prefix = other.out_prefix;
        }
        if other.query_offset.is_some() {
            self.query_offset = other.query_offset;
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
    qrels: Option<HashMap<String, HashMap<String, u32>>>,
}

#[derive(Debug, Serialize)]
struct Report {
    dataset: String,
    corpus_n: usize,
    query_n: usize,
    dims: usize,
    metric: String,
    quantization: String,
    nprobe_requested: String,
    nprobe_resolved: usize,
    actual_clusters: usize,
    oversample_factor: usize,
    top_k: usize,
    /// Depth actually retrieved per query (max of top_k and recall depths).
    retrieval_top_k: usize,
    consistency: String,
    ingest_secs: f64,
    compact_secs: f64,
    ingest_plus_compact_secs: f64,
    query_count: usize,
    mean_ms_per_query: f64,
    total_query_secs: f64,
    recall_at_10: f64,
    recall_at_100: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    ndcg_at_10: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reference_ndcg10: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    ndcg10_delta_vs_reference: Option<f64>,
    gets_per_query_mean: f64,
    get_bytes_per_query_mean: f64,
    gets_per_query_by_class: HashMap<String, f64>,
    get_totals_by_class: HashMap<String, ClassStats>,
    cleanup_deleted_objects: usize,
}

#[tokio::main]
async fn main() {
    match run().await {
        Ok(()) => {}
        Err(err) => {
            eprintln!("ragbench_eval error: {err}");
            std::process::exit(1);
        }
    }
}

async fn run() -> Result<()> {
    let Some(cli) = parse_cli(env::args().skip(1))? else {
        println!("{}", usage());
        return Ok(());
    };

    let config = Config::load(None)?;
    if config.indexing.quantization != QuantizationType::Scalar {
        return Err(RagbenchError::Config(format!(
            "ragbench_eval must measure the production SQ8 path; resolved quantization was {:?}",
            config.indexing.quantization
        )));
    }

    let dataset_dir = cli.data_dir.join(cli.dataset.as_str());
    eprintln!(
        "loading dataset {} from {}",
        cli.dataset.as_str(),
        dataset_dir.display()
    );
    let dataset = load_dataset(cli.dataset, &dataset_dir)?;

    if !cli.query_limits.is_empty()
        && cli.query_limits.len() != 1
        && cli.query_limits.len() != cli.nprobes.len()
    {
        return Err(RagbenchError::Usage(format!(
            "--query-limit takes 1 value or one per --nprobe value ({} given, {} nprobes)",
            cli.query_limits.len(),
            cli.nprobes.len()
        )));
    }

    let raw_store = ZeppelinStore::from_config(&minio_storage_config()?)?;
    let (store, counter) = counting_store(&raw_store);

    let namespace = format!("ragbench-{}-{}", cli.dataset.as_str(), Uuid::new_v4());
    eprintln!("namespace: {namespace}");

    let outcome = evaluate(&cli, &config, &dataset, &store, &counter, &namespace).await;

    // Cleanup runs regardless of eval outcome so failed runs don't leak
    // objects into the bucket; cleanup failure on the success path is fatal.
    let cleanup = cleanup_namespace(&store, &namespace).await;
    let reports = outcome?;
    let deleted = cleanup?;
    if deleted == 0 {
        return Err(RagbenchError::Integrity(format!(
            "cleanup deleted zero objects for namespace {namespace}"
        )));
    }
    eprintln!("cleanup: deleted {deleted} objects under {namespace}/");

    let reports: Vec<Report> = reports
        .into_iter()
        .map(|report| Report {
            cleanup_deleted_objects: deleted,
            ..report
        })
        .collect();
    // Rewrite per-phase files with the final cleanup count.
    if let Some(prefix) = cli.out_prefix.as_deref() {
        for report in &reports {
            write_phase_report(prefix, report)?;
        }
    }
    if cli.json {
        if reports.len() == 1 {
            println!("{}", serde_json::to_string_pretty(&reports[0])?);
        } else {
            println!("{}", serde_json::to_string_pretty(&reports)?);
        }
    } else {
        for report in &reports {
            print_human_report(report);
        }
    }
    Ok(())
}

fn write_phase_report(prefix: &str, report: &Report) -> Result<()> {
    let path = format!("{prefix}_np{}.json", report.nprobe_resolved);
    std::fs::write(&path, serde_json::to_string_pretty(report)?)?;
    eprintln!("wrote {path}");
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
    let mut nprobes = settings
        .nprobe
        .take()
        .map(|value| parse_nprobes(&value))
        .transpose()?
        .unwrap_or_else(|| vec![NprobeArg::Count(16)]);
    let mut top_k = settings.top_k.unwrap_or(10);
    let mut data_dir = settings.data_dir.unwrap_or_else(default_data_dir);
    let mut json = settings.json.unwrap_or(false);
    let mut query_limits = settings
        .query_limit
        .take()
        .map(|value| parse_query_limits(&value))
        .transpose()?
        .unwrap_or_default();
    let mut out_prefix = settings.out_prefix;
    let mut query_offset = settings.query_offset.unwrap_or(0);

    let mut iter = args.into_iter();
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "--help" | "-h" => return Ok(None),
            "--config" | "--profile" => {
                let _ = next_value(&mut iter, &arg)?;
            }
            "--json" => json = true,
            "--dataset" => {
                dataset = Some(DatasetName::parse(&next_value(&mut iter, "--dataset")?)?);
            }
            "--nprobe" => {
                let value = next_value(&mut iter, "--nprobe")?;
                nprobes = parse_nprobes(&value)?;
            }
            "--query-limit" => {
                let value = next_value(&mut iter, "--query-limit")?;
                query_limits = parse_query_limits(&value)?;
            }
            "--query-offset" => {
                let value = next_value(&mut iter, "--query-offset")?;
                query_offset = value.parse::<usize>().map_err(|_| {
                    RagbenchError::Usage(format!("--query-offset: invalid value {value}"))
                })?;
            }
            "--out-prefix" => {
                out_prefix = Some(next_value(&mut iter, "--out-prefix")?);
            }
            "--top-k" => {
                top_k = parse_positive_usize("--top-k", &next_value(&mut iter, "--top-k")?)?;
            }
            "--data-dir" => {
                data_dir = PathBuf::from(next_value(&mut iter, "--data-dir")?);
            }
            other => {
                return Err(RagbenchError::Usage(format!(
                    "unknown argument {other}\n{}",
                    usage()
                )));
            }
        }
    }

    let dataset = dataset
        .ok_or_else(|| RagbenchError::Usage(format!("--dataset is required\n{}", usage())))?;
    Ok(Some(Cli {
        dataset,
        nprobes,
        top_k,
        data_dir,
        json,
        query_limits,
        out_prefix,
        query_offset,
    }))
}

fn config_settings_from_args(args: &[String]) -> Result<RagbenchSettings> {
    let mut config_path = None;
    let mut profile = "dev".to_string();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--config" => {
                i += 1;
                let value = args
                    .get(i)
                    .ok_or_else(|| RagbenchError::Usage("--config requires a value".into()))?;
                config_path = Some(PathBuf::from(value));
            }
            "--profile" => {
                i += 1;
                let value = args
                    .get(i)
                    .ok_or_else(|| RagbenchError::Usage("--profile requires a value".into()))?;
                profile = value.clone();
            }
            _ => {}
        }
        i += 1;
    }

    let Some(path) = config_path else {
        return Ok(RagbenchSettings::default());
    };
    let content = std::fs::read_to_string(&path)?;
    let mut config: RagbenchConfig = toml::from_str(&content)
        .map_err(|e| RagbenchError::Config(format!("{}: {e}", path.display())))?;
    let mut settings = config.base;
    if let Some(profile_settings) = config.profiles.remove(&profile) {
        settings.merge(profile_settings);
    } else if profile != "dev" {
        return Err(RagbenchError::Usage(format!(
            "profile {profile:?} not found in {}",
            path.display()
        )));
    }
    Ok(settings)
}

fn parse_nprobes(value: &str) -> Result<Vec<NprobeArg>> {
    let nprobes = value
        .split(',')
        .map(|part| {
            if part == "all" {
                Ok(NprobeArg::All)
            } else {
                Ok(NprobeArg::Count(parse_positive_usize("--nprobe", part)?))
            }
        })
        .collect::<Result<Vec<_>>>()?;
    if nprobes.is_empty() {
        return Err(RagbenchError::Usage(
            "--nprobe requires at least one value".into(),
        ));
    }
    Ok(nprobes)
}

fn parse_query_limits(value: &str) -> Result<Vec<usize>> {
    value
        .split(',')
        .map(|part| parse_positive_usize("--query-limit", part))
        .collect::<Result<Vec<_>>>()
}

fn next_value<I>(iter: &mut I, flag: &str) -> Result<String>
where
    I: Iterator<Item = String>,
{
    iter.next()
        .ok_or_else(|| RagbenchError::Usage(format!("{flag} requires a value")))
}

fn parse_positive_usize(flag: &str, value: &str) -> Result<usize> {
    let parsed = value.parse::<usize>().map_err(|e| {
        RagbenchError::Usage(format!(
            "{flag} requires a positive integer, got {value}: {e}"
        ))
    })?;
    if parsed == 0 {
        return Err(RagbenchError::Usage(format!(
            "{flag} requires a positive integer, got 0"
        )));
    }
    Ok(parsed)
}

fn usage() -> &'static str {
    "usage: ragbench_eval [--config <path>] [--profile <name>] \
     --dataset dbpedia100k|dbpedia1m|scifact \
     [--nprobe <n>[,<n>...]|all] [--query-limit <n>[,<n>...]] [--out-prefix <path>] \
     [--query-offset <n>] [--top-k <k>] [--data-dir <path>] [--json]"
}

fn default_data_dir() -> PathBuf {
    PathBuf::from("data")
}

fn required_env(name: &str) -> Result<String> {
    env::var(name).map_err(|_| RagbenchError::Config(format!("{name} is required")))
}

fn minio_storage_config() -> Result<StorageConfig> {
    let backend = env::var("TEST_BACKEND").unwrap_or_else(|_| "minio".to_string());
    if backend != "minio" {
        return Err(RagbenchError::Config(format!(
            "ragbench_eval requires TEST_BACKEND=minio, got {backend}"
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
        return Err(RagbenchError::Data(format!(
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
            return Err(RagbenchError::Data(format!(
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
        return Err(RagbenchError::Data(format!(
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
        return Err(RagbenchError::Data(format!(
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
        return Err(RagbenchError::Data(format!(
            "{} has {} lines, expected {expected_len}",
            path.display(),
            ids.len()
        )));
    }
    if ids.iter().any(String::is_empty) {
        return Err(RagbenchError::Data(format!(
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
            return Err(RagbenchError::Data(format!(
                "{} line {}: expected query_id\\tdoc_id\\tscore, got {line:?}",
                path.display(),
                line_no + 1
            )));
        };
        let score: u32 = score.parse().map_err(|e| {
            RagbenchError::Data(format!(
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
        return Err(RagbenchError::Data(format!(
            "{} contained no qrels",
            path.display()
        )));
    }
    Ok(qrels)
}

async fn evaluate(
    cli: &Cli,
    config: &Config,
    dataset: &Dataset,
    store: &ZeppelinStore,
    counter: &GetCounter,
    namespace: &str,
) -> Result<Vec<Report>> {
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
        return Err(RagbenchError::Integrity(
            "compaction did not produce a segment".into(),
        ));
    }
    let compact_secs = compact_start.elapsed().as_secs_f64();
    eprintln!("compaction finished in {compact_secs:.1}s");

    let (actual_clusters, segment_quantization) =
        verify_compacted_segment(store, namespace, dataset.meta.corpus_n).await?;
    if segment_quantization != QuantizationType::Scalar {
        return Err(RagbenchError::Integrity(format!(
            "active segment quantization is {segment_quantization:?}, expected Scalar/SQ8"
        )));
    }

    // Retrieve deep enough for every recall depth in one pass.
    let retrieval_top_k = RECALL_KS
        .iter()
        .copied()
        .chain([cli.top_k, NDCG_K])
        .max()
        .expect("RECALL_KS is non-empty")
        .min(dataset.meta.corpus_n);

    // --- Query ---
    let corpus_row_by_id: HashMap<&str, u32> = dataset
        .corpus_ids
        .iter()
        .enumerate()
        .map(|(row, id)| (id.as_str(), row as u32))
        .collect();
    if corpus_row_by_id.len() != dataset.meta.corpus_n {
        return Err(RagbenchError::Data(
            "corpus ids are not unique; recall mapping would be ambiguous".into(),
        ));
    }

    let wal_reader = WalReader::new(store.clone());

    let mut reports = Vec::with_capacity(cli.nprobes.len());
    for (phase, &nprobe_arg) in cli.nprobes.iter().enumerate() {
        let nprobe = match nprobe_arg {
            NprobeArg::Count(value) => value,
            NprobeArg::All => actual_clusters,
        };
        let query_limit = match cli.query_limits.as_slice() {
            [] => dataset.meta.query_n,
            [single] => *single,
            limits => limits[phase],
        }
        .min(dataset.meta.query_n.saturating_sub(cli.query_offset));
        eprintln!(
            "phase {}/{}: nprobe={nprobe} queries={query_limit}",
            phase + 1,
            cli.nprobes.len()
        );
        counter.reset();

        let gt_k = dataset.meta.gt_k;
        let mut recall_sums = [0.0f64; RECALL_KS.len()];
        let mut ndcg_sum = 0.0f64;
        let mut ndcg_count = 0usize;
        let mut total_query_secs = 0.0f64;

        for (rel_idx, query_id) in dataset
            .query_ids
            .iter()
            .skip(cli.query_offset)
            .take(query_limit)
            .enumerate()
        {
            let query_idx = rel_idx + cli.query_offset;
            let query = &dataset.queries[query_idx * dims..(query_idx + 1) * dims];
            let query_start = Instant::now();
            // Bounded retry for transient object-store errors (shared MinIO can
            // drop connections mid-body). Retries are logged loudly; persistent
            // failures still abort the run.
            let mut attempt = 0usize;
            let response = loop {
                attempt += 1;
                let result = execute_query(QueryParams {
                    store,
                    wal_reader: &wal_reader,
                    namespace,
                    query,
                    top_k: retrieval_top_k,
                    nprobe,
                    filter: None,
                    consistency: ConsistencyLevel::Eventual,
                    distance_metric: DistanceMetric::Cosine,
                    oversample_factor: config.indexing.oversample_factor,
                    rerank_coalesce_gap_bytes: zeppelin::config::DEFAULT_RERANK_COALESCE_GAP_BYTES,
                    cache: None,
                    manifest_cache: None,
                })
                .await;
                match result {
                    Ok(response) => break response,
                    Err(err) if attempt < QUERY_MAX_ATTEMPTS => {
                        eprintln!(
                            "WARN query {query_id} attempt {attempt}/{QUERY_MAX_ATTEMPTS} failed: \
                         {err}; retrying"
                        );
                        tokio::time::sleep(std::time::Duration::from_millis(500 * attempt as u64))
                            .await;
                    }
                    Err(err) => return Err(err.into()),
                }
            };
            total_query_secs += query_start.elapsed().as_secs_f64();

            if response.scanned_fragments != 0 {
                return Err(RagbenchError::Integrity(format!(
                "query {query_id} scanned {} WAL fragments; expected compacted segment-only reads",
                response.scanned_fragments
            )));
            }
            if response.scanned_segments != 1 {
                return Err(RagbenchError::Integrity(format!(
                    "query {query_id} scanned {} segments; expected exactly one",
                    response.scanned_segments
                )));
            }

            let retrieved_rows: Vec<u32> = response
                .results
                .iter()
                .map(|result| {
                    corpus_row_by_id
                        .get(result.id.as_str())
                        .copied()
                        .ok_or_else(|| {
                            RagbenchError::Integrity(format!(
                                "query {query_id} returned unknown vector id {}",
                                result.id
                            ))
                        })
                })
                .collect::<Result<_>>()?;

            let gt = &dataset.ground_truth[query_idx * gt_k..(query_idx + 1) * gt_k];
            for (slot, &k) in RECALL_KS.iter().enumerate() {
                recall_sums[slot] += recall_at_k(&retrieved_rows, gt, k);
            }

            if let Some(qrels) = dataset.qrels.as_ref() {
                let query_qrels = qrels.get(query_id).ok_or_else(|| {
                    RagbenchError::Data(format!("query {query_id} has no qrels entries"))
                })?;
                let retrieved_ids: Vec<&str> = response
                    .results
                    .iter()
                    .take(NDCG_K)
                    .map(|result| result.id.as_str())
                    .collect();
                ndcg_sum += ndcg_at_k(&retrieved_ids, query_qrels, NDCG_K)?;
                ndcg_count += 1;
            }

            if (rel_idx + 1) % 100 == 0 || rel_idx + 1 == query_limit {
                eprintln!(
                    "queried {}/{query_limit} ({:.1} ms/query so far)",
                    rel_idx + 1,
                    total_query_secs * 1000.0 / (rel_idx + 1) as f64
                );
            }
        }

        let query_n = query_limit as f64;
        let gets_per_query_by_class: HashMap<String, f64> = ALL_CLASSES
            .iter()
            .map(|&class| {
                (
                    class.name().to_string(),
                    counter.gets_for(class) as f64 / query_n,
                )
            })
            .filter(|(_, per_query)| *per_query > 0.0)
            .collect();
        let get_totals_by_class: HashMap<String, ClassStats> = counter
            .class_breakdown()
            .into_iter()
            .filter(|(_, stats)| stats.get_ops > 0)
            .map(|(class, stats)| (class.name().to_string(), stats))
            .collect();
        if counter.gets_for(ArtifactClass::Wal) != 0 {
            return Err(RagbenchError::Integrity(
                "query phase performed WAL GETs; eventual reads must be segment-only here".into(),
            ));
        }

        let ndcg_at_10 = dataset.qrels.as_ref().map(|_| {
            if ndcg_count == 0 {
                return Err(RagbenchError::Data(
                    "qrels present but no query had qrels entries".into(),
                ));
            }
            Ok(ndcg_sum / ndcg_count as f64)
        });
        let ndcg_at_10 = match ndcg_at_10 {
            Some(result) => Some(result?),
            None => None,
        };
        let reference_ndcg10 = dataset.meta.reference_ndcg10;
        let ndcg10_delta_vs_reference = match (ndcg_at_10, reference_ndcg10) {
            (Some(measured), Some(reference)) => Some(measured - reference),
            _ => None,
        };

        let report = Report {
            dataset: cli.dataset.as_str().to_string(),
            corpus_n: dataset.meta.corpus_n,
            query_n: dataset.meta.query_n,
            dims,
            metric: dataset.meta.metric.clone(),
            quantization: "Scalar".to_string(),
            nprobe_requested: nprobe_arg.to_string(),
            nprobe_resolved: nprobe,
            actual_clusters,
            oversample_factor: config.indexing.oversample_factor,
            top_k: cli.top_k,
            retrieval_top_k,
            consistency: "eventual".to_string(),
            ingest_secs,
            compact_secs,
            ingest_plus_compact_secs: ingest_secs + compact_secs,
            query_count: query_limit,
            mean_ms_per_query: total_query_secs * 1000.0 / query_n,
            total_query_secs,
            recall_at_10: recall_sums[0] / query_n,
            recall_at_100: recall_sums[1] / query_n,
            ndcg_at_10,
            reference_ndcg10,
            ndcg10_delta_vs_reference,
            gets_per_query_mean: counter.total_gets() as f64 / query_n,
            get_bytes_per_query_mean: counter.total_get_bytes() as f64 / query_n,
            gets_per_query_by_class,
            get_totals_by_class,
            cleanup_deleted_objects: 0,
        };
        // Persist immediately so a crash/kill mid-run keeps finished phases.
        if let Some(prefix) = cli.out_prefix.as_deref() {
            write_phase_report(prefix, &report)?;
        }
        reports.push(report);
    }

    Ok(reports)
}

/// recall@k = |retrieved_top_k ∩ GT_top_k| / k, with GT truncated to top-k.
fn recall_at_k(retrieved: &[u32], ground_truth: &[u32], k: usize) -> f64 {
    let gt_top_k: std::collections::HashSet<u32> = ground_truth.iter().take(k).copied().collect();
    let hits = retrieved
        .iter()
        .take(k)
        .filter(|row| gt_top_k.contains(row))
        .count();
    hits as f64 / k as f64
}

/// Standard nDCG@k: DCG with gain = relevance score and log2(rank+1)
/// discount (rank is 1-based); IDCG from the query's qrels sorted descending.
fn ndcg_at_k(retrieved_ids: &[&str], qrels: &HashMap<String, u32>, k: usize) -> Result<f64> {
    let dcg: f64 = retrieved_ids
        .iter()
        .take(k)
        .enumerate()
        .map(|(idx, id)| {
            let gain = qrels.get(*id).copied().unwrap_or(0) as f64;
            gain / ((idx + 2) as f64).log2()
        })
        .sum();

    let mut ideal_gains: Vec<u32> = qrels.values().copied().collect();
    ideal_gains.sort_unstable_by(|a, b| b.cmp(a));
    let idcg: f64 = ideal_gains
        .iter()
        .take(k)
        .enumerate()
        .map(|(idx, &gain)| gain as f64 / ((idx + 2) as f64).log2())
        .sum();
    if idcg <= 0.0 {
        return Err(RagbenchError::Data(
            "query qrels have zero ideal DCG; cannot normalize nDCG".into(),
        ));
    }
    Ok(dcg / idcg)
}

async fn verify_compacted_segment(
    store: &ZeppelinStore,
    namespace: &str,
    expected_vectors: usize,
) -> Result<(usize, QuantizationType)> {
    let manifest = Manifest::read(store, namespace)
        .await?
        .ok_or_else(|| RagbenchError::Integrity("manifest missing after compaction".into()))?;
    let active_segment_id = manifest
        .active_segment
        .as_ref()
        .ok_or_else(|| RagbenchError::Integrity("no active segment after compaction".into()))?;
    let segment = manifest
        .segments
        .iter()
        .find(|candidate| candidate.id == *active_segment_id)
        .ok_or_else(|| {
            RagbenchError::Integrity(format!(
                "active segment {active_segment_id} missing from manifest segments"
            ))
        })?;

    if !manifest.uncompacted_fragments().is_empty() {
        return Err(RagbenchError::Integrity(format!(
            "compaction left {} WAL fragments; queries would include a WAL path",
            manifest.uncompacted_fragments().len()
        )));
    }
    if segment.vector_count != expected_vectors {
        return Err(RagbenchError::Integrity(format!(
            "compacted segment has {} vectors, expected {expected_vectors}",
            segment.vector_count
        )));
    }
    if segment.hierarchical {
        return Err(RagbenchError::Integrity(
            "active segment is hierarchical, expected IVF-Flat".into(),
        ));
    }
    if segment.cluster_count == 0 {
        return Err(RagbenchError::Integrity(
            "active segment has zero clusters".into(),
        ));
    }
    Ok((segment.cluster_count, segment.quantization))
}

async fn cleanup_namespace(store: &ZeppelinStore, namespace: &str) -> Result<usize> {
    let prefix = format!("{namespace}/");
    Ok(store.delete_prefix(&prefix).await?)
}

fn print_human_report(report: &Report) {
    println!("ragbench_eval");
    println!(
        "dataset={} corpus_n={} query_n={} dims={} metric={}",
        report.dataset, report.corpus_n, report.query_n, report.dims, report.metric
    );
    println!(
        "config: quantization={} nprobe={} resolved_nprobe={} actual_clusters={} oversample={} top_k={} retrieval_top_k={} consistency={}",
        report.quantization,
        report.nprobe_requested,
        report.nprobe_resolved,
        report.actual_clusters,
        report.oversample_factor,
        report.top_k,
        report.retrieval_top_k,
        report.consistency
    );
    println!(
        "timing: ingest={:.1}s compact={:.1}s total={:.1}s queries={:.2} ms/query",
        report.ingest_secs,
        report.compact_secs,
        report.ingest_plus_compact_secs,
        report.mean_ms_per_query
    );
    println!(
        "recall: @10={:.4} @100={:.4}",
        report.recall_at_10, report.recall_at_100
    );
    if let Some(ndcg) = report.ndcg_at_10 {
        match (report.reference_ndcg10, report.ndcg10_delta_vs_reference) {
            (Some(reference), Some(delta)) => {
                println!("ndcg@10={ndcg:.4} reference={reference:.4} delta={delta:+.4}")
            }
            _ => println!("ndcg@10={ndcg:.4}"),
        }
    }
    println!(
        "gets/query: total={:.2} bytes={:.0}",
        report.gets_per_query_mean, report.get_bytes_per_query_mean
    );
    let mut classes: Vec<_> = report.gets_per_query_by_class.iter().collect();
    classes.sort_by(|a, b| a.0.cmp(b.0));
    for (class, per_query) in classes {
        println!("  {class:<10} {per_query:.2}/query");
    }
    println!(
        "cleanup: deleted {} objects",
        report.cleanup_deleted_objects
    );
}
