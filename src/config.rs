use anyhow::{Context, Result};
use serde::Deserialize;
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};

#[derive(Debug, Deserialize, Clone)]
pub struct AppConfig {
    pub input: InputConfig,
    pub output: OutputConfig,
    pub random_walk: RandomWalkConfig,
    pub embedding: EmbeddingConfig,
    pub frequency: FrequencyConfig,
    pub selection: SelectionConfig,
    pub logging: LoggingConfig,
}

#[derive(Debug, Deserialize, Clone)]
pub struct InputConfig {
    pub dataset_path: PathBuf,
}

#[derive(Debug, Deserialize, Clone)]
pub struct OutputConfig {
    pub patterns_path: PathBuf,
}

#[derive(Debug, Deserialize, Clone)]
pub struct RandomWalkConfig {
    #[serde(default = "default_damping")]
    pub damping: f64,
    #[serde(default = "default_tolerance")]
    pub tolerance: f64,
    #[serde(default = "default_lambda_iters")]
    pub lambda_iters: usize,
    #[serde(default = "default_epsilon")]
    pub epsilon: f64,
    #[serde(default)]
    pub seed: Option<u64>,
    #[serde(default = "default_pr_cache_fraction")]
    pub pr_cache_fraction: f64,
    #[serde(default = "default_walk_batch")]
    pub walk_batch: usize,
}

#[derive(Debug, Deserialize, Clone)]
pub struct EmbeddingConfig {
    #[serde(default = "default_initial_k")]
    pub initial_k: usize,
    #[serde(default = "default_max_k")]
    pub max_k: usize,
    #[serde(default = "default_gap_threshold")]
    pub gap_threshold: f64,
    #[serde(default = "default_tau")]
    pub tau: f64,
    #[serde(default = "default_nystrom_samples")]
    pub nystrom_samples: usize,
    #[serde(default = "default_batch_size")]
    pub batch_size: usize,
}

#[derive(Debug, Deserialize, Clone)]
pub struct FrequencyConfig {
    #[serde(default = "default_alpha_grid")]
    pub alpha_grid: Vec<f64>,
    #[serde(default = "default_cv_folds")]
    pub cv_folds: usize,
    #[serde(default = "default_sigma_factor")]
    pub sigma_factor: f64,
    #[serde(default = "default_knn_k")]
    pub knn_k: usize,
    #[serde(default = "default_large_cluster_cutoff")]
    pub large_cluster_cutoff: usize,
}

#[derive(Debug, Deserialize, Clone)]
pub struct SelectionConfig {
    #[serde(default = "default_tau_threshold")]
    pub tau: f64,
    #[serde(default = "default_top_k")]
    pub top_k: usize,
}

#[derive(Debug, Deserialize, Clone)]
pub struct LoggingConfig {
    pub log_file: PathBuf,
    #[serde(default = "default_log_level")]
    pub level: String,
}

impl AppConfig {
    pub fn load<P: AsRef<Path>>(path: P) -> Result<Self> {
        let mut file = File::open(&path)
            .with_context(|| format!("Failed to open config file: {}", path.as_ref().display()))?;
        let mut buf = String::new();
        file.read_to_string(&mut buf)
            .with_context(|| format!("Failed to read config file: {}", path.as_ref().display()))?;
        let config: AppConfig =
            serde_yaml::from_str(&buf).with_context(|| "Failed to parse YAML configuration")?;
        Ok(config)
    }
}

fn default_damping() -> f64 {
    0.85
}
fn default_tolerance() -> f64 {
    1e-6
}
fn default_lambda_iters() -> usize {
    10
}
fn default_epsilon() -> f64 {
    0.05
}
fn default_pr_cache_fraction() -> f64 {
    0.1
}
fn default_walk_batch() -> usize {
    1024
}
fn default_initial_k() -> usize {
    20
}
fn default_max_k() -> usize {
    100
}
fn default_gap_threshold() -> f64 {
    0.01
}
fn default_tau() -> f64 {
    1e-3
}
fn default_nystrom_samples() -> usize {
    1000
}
fn default_batch_size() -> usize {
    1000
}
fn default_alpha_grid() -> Vec<f64> {
    vec![0.5, 0.6, 0.7]
}
fn default_cv_folds() -> usize {
    5
}
fn default_sigma_factor() -> f64 {
    1.06
}
fn default_knn_k() -> usize {
    100
}
fn default_large_cluster_cutoff() -> usize {
    10_000
}
fn default_tau_threshold() -> f64 {
    0.01
}
fn default_top_k() -> usize {
    1000
}
fn default_log_level() -> String {
    "info".to_string()
}
