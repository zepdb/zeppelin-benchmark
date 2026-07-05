//! Zeppelin system benchmark runner.
//!
//! Drives the Zeppelin HTTP API at scale and measures end-to-end performance.
//!
//! Usage:
//!   cargo run -p httpbench --bin httpbench_eval -- --config configs/httpbench/smoke.toml
//!   cargo run -p httpbench --bin httpbench_eval -- --scenario query_latency
//!   cargo run -p httpbench --bin httpbench_eval -- --help

mod client;
mod datasets;
mod results;
mod scenarios;
mod turbopuffer;

use clap::Parser;
use serde::Deserialize;
use std::collections::HashMap;
use std::path::PathBuf;

#[derive(Parser, Debug)]
#[command(name = "httpbench_eval", about = "HTTP system benchmarks for Zeppelin")]
struct CliArgs {
    /// TOML config file with base settings and optional profiles
    #[arg(long)]
    config: Option<PathBuf>,

    /// Config profile to apply after base settings
    #[arg(long, default_value = "dev")]
    profile: String,

    /// Server URL
    #[arg(long)]
    target: Option<String>,

    /// Benchmark scenario to run
    #[arg(long)]
    scenario: Option<String>,

    /// Number of vectors to ingest
    #[arg(long)]
    vectors: Option<usize>,

    /// Vector dimensions
    #[arg(long)]
    dimensions: Option<usize>,

    /// Concurrent clients
    #[arg(long)]
    concurrency: Option<usize>,

    /// Duration for sustained load tests (seconds)
    #[arg(long)]
    duration: Option<u64>,

    /// Output file for JSON results (default: stdout)
    #[arg(long)]
    output: Option<String>,

    /// Dataset source: "random" or path to SIFT fvecs file
    #[arg(long)]
    dataset: Option<String>,

    /// Batch size for ingestion
    #[arg(long)]
    batch_size: Option<usize>,

    /// turbopuffer API key (enables turbopuffer target)
    #[arg(long)]
    turbopuffer_key: Option<String>,

    /// Number of query probes (nprobe for IVF)
    #[arg(long)]
    nprobe: Option<usize>,

    /// Top-k results to return per query
    #[arg(long)]
    top_k: Option<usize>,
}

#[derive(Debug, Clone)]
struct Args {
    target: String,
    scenario: String,
    vectors: usize,
    dimensions: usize,
    concurrency: usize,
    duration: u64,
    output: Option<String>,
    dataset: String,
    batch_size: usize,
    turbopuffer_key: Option<String>,
    nprobe: Option<usize>,
    top_k: usize,
}

impl Default for Args {
    fn default() -> Self {
        Self {
            target: "http://localhost:8080".to_string(),
            scenario: String::new(),
            vectors: 100_000,
            dimensions: 128,
            concurrency: 16,
            duration: 60,
            output: None,
            dataset: "random".to_string(),
            batch_size: 500,
            turbopuffer_key: None,
            nprobe: None,
            top_k: 10,
        }
    }
}

#[derive(Debug, Default, Deserialize)]
struct HttpBenchConfig {
    #[serde(flatten)]
    base: BenchSettings,
    #[serde(default)]
    profiles: HashMap<String, BenchSettings>,
}

#[derive(Debug, Default, Deserialize)]
struct BenchSettings {
    target: Option<String>,
    scenario: Option<String>,
    vectors: Option<usize>,
    dimensions: Option<usize>,
    concurrency: Option<usize>,
    duration: Option<u64>,
    output: Option<String>,
    dataset: Option<String>,
    batch_size: Option<usize>,
    turbopuffer_key: Option<String>,
    nprobe: Option<usize>,
    top_k: Option<usize>,
}

impl BenchSettings {
    fn apply_to(self, args: &mut Args) {
        if let Some(value) = self.target {
            args.target = value;
        }
        if let Some(value) = self.scenario {
            args.scenario = value;
        }
        if let Some(value) = self.vectors {
            args.vectors = value;
        }
        if let Some(value) = self.dimensions {
            args.dimensions = value;
        }
        if let Some(value) = self.concurrency {
            args.concurrency = value;
        }
        if let Some(value) = self.duration {
            args.duration = value;
        }
        if let Some(value) = self.output {
            args.output = Some(value);
        }
        if let Some(value) = self.dataset {
            args.dataset = value;
        }
        if let Some(value) = self.batch_size {
            args.batch_size = value;
        }
        if let Some(value) = self.turbopuffer_key {
            args.turbopuffer_key = Some(value);
        }
        if let Some(value) = self.nprobe {
            args.nprobe = Some(value);
        }
        if let Some(value) = self.top_k {
            args.top_k = value;
        }
    }
}

impl CliArgs {
    fn resolve(self) -> anyhow::Result<Args> {
        let mut args = Args::default();

        if let Some(path) = &self.config {
            let content = std::fs::read_to_string(path)?;
            let mut config: HttpBenchConfig = toml::from_str(&content)?;
            config.base.apply_to(&mut args);
            if let Some(profile) = config.profiles.remove(&self.profile) {
                profile.apply_to(&mut args);
            } else if self.profile != "dev" {
                anyhow::bail!("profile {:?} not found in {}", self.profile, path.display());
            }
        }

        BenchSettings {
            target: self.target,
            scenario: self.scenario,
            vectors: self.vectors,
            dimensions: self.dimensions,
            concurrency: self.concurrency,
            duration: self.duration,
            output: self.output,
            dataset: self.dataset,
            batch_size: self.batch_size,
            turbopuffer_key: self.turbopuffer_key,
            nprobe: self.nprobe,
            top_k: self.top_k,
        }
        .apply_to(&mut args);

        if args.scenario.is_empty() {
            anyhow::bail!("scenario is required via --scenario or config");
        }
        Ok(args)
    }
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let args = CliArgs::parse().resolve()?;

    let bench_client: Box<dyn client::BenchClient> = if let Some(ref key) = args.turbopuffer_key {
        Box::new(turbopuffer::TurbopufferClient::new(&args.target, key))
    } else {
        Box::new(client::ZeppelinClient::new(&args.target))
    };

    let target_name = if args.turbopuffer_key.is_some() {
        "turbopuffer"
    } else {
        "zeppelin"
    };

    eprintln!(
        "=== Zeppelin Bench: {} against {} ===",
        args.scenario, target_name
    );
    eprintln!(
        "vectors={} dims={} concurrency={} batch_size={}",
        args.vectors, args.dimensions, args.concurrency, args.batch_size
    );

    let result = match args.scenario.as_str() {
        "ingest" => scenarios::ingest::run(&args, bench_client.as_ref()).await?,
        "query_latency" => scenarios::query_latency::run(&args, bench_client.as_ref()).await?,
        "query_throughput" => {
            scenarios::query_throughput::run(&args, bench_client.as_ref()).await?
        }
        "filtered_query" => scenarios::filtered_query::run(&args, bench_client.as_ref()).await?,
        "mixed_workload" => scenarios::mixed_workload::run(&args, bench_client.as_ref()).await?,
        "compaction" => scenarios::compaction::run(&args, bench_client.as_ref()).await?,
        "scale_test" => scenarios::scale_test::run(&args, bench_client.as_ref()).await?,
        "bm25" => scenarios::bm25::run(&args, bench_client.as_ref()).await?,
        "index_comparison" => {
            scenarios::index_comparison::run(&args, bench_client.as_ref()).await?
        }
        other => {
            eprintln!("Unknown scenario: {other}");
            eprintln!("Available: ingest, query_latency, query_throughput, filtered_query,");
            eprintln!("           mixed_workload, compaction, scale_test, bm25, index_comparison");
            std::process::exit(1);
        }
    };

    let json = results::BenchResult::new(target_name, &args.scenario, &args, result);
    let output = serde_json::to_string_pretty(&json)?;

    if let Some(ref path) = args.output {
        std::fs::write(path, &output)?;
        eprintln!("Results written to {path}");
    } else {
        println!("{output}");
    }

    Ok(())
}
