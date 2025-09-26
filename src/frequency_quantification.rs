use crate::config::FrequencyConfig;
use crate::random_walk::RandomWalkResult;
use crate::spectral_embedding::{ClusterInfo, EmbeddingResult};
use anyhow::{anyhow, Result};
use log::info;
use ndarray::ArrayView1;
use std::borrow::Cow;

pub struct FrequencyQuantifier {
    config: FrequencyConfig,
}

pub struct ClusterFrequency {
    pub cluster_id: usize,
    pub frequency: f64,
    pub spectral_density: f64,
    pub walk_probability: f64,
    pub members: Vec<(usize, f64)>,
}

pub struct FrequencyResult {
    pub clusters: Vec<ClusterFrequency>,
    pub alpha: f64,
    pub sigma: f64,
}

impl FrequencyQuantifier {
    pub fn new(config: &FrequencyConfig) -> Self {
        Self {
            config: config.clone(),
        }
    }

    pub fn quantify(
        &self,
        embedding_result: &EmbeddingResult,
        rw_result: &RandomWalkResult,
    ) -> Result<FrequencyResult> {
        if embedding_result.clusters.is_empty() {
            return Err(anyhow!("No clusters available for quantification"));
        }
        let embeddings = &embedding_result.embeddings;
        let sigma = compute_sigma(embeddings, self.config.sigma_factor);
        let rw_probabilities = compute_rw_probabilities(rw_result);

        let mut spectral_densities = Vec::new();
        let mut walk_probs = Vec::new();

        for cluster in &embedding_result.clusters {
            let view = cluster_member_view(cluster, &self.config);
            let density = compute_cluster_density(&view, embeddings, sigma)?;
            let walk_prob = compute_cluster_walk_prob(&view, &rw_probabilities);
            spectral_densities.push(density);
            walk_probs.push(walk_prob);
        }

        let alpha = select_alpha(
            &self.config.alpha_grid,
            &spectral_densities,
            &walk_probs,
            self.config.cv_folds,
        );

        let mut clusters = Vec::new();
        for (cluster, density, walk_prob) in embedding_result
            .clusters
            .iter()
            .zip(spectral_densities.iter())
            .zip(walk_probs.iter())
            .map(|((cluster, density), walk_prob)| (cluster, *density, *walk_prob))
        {
            let freq = alpha * density + (1.0 - alpha) * walk_prob;
            clusters.push(ClusterFrequency {
                cluster_id: cluster.id,
                frequency: freq,
                spectral_density: density,
                walk_probability: walk_prob,
                members: cluster.members.clone(),
            });
        }

        info!(
            "Frequency quantification completed with alpha={:.3}, sigma={:.4}",
            alpha, sigma
        );

        Ok(FrequencyResult {
            clusters,
            alpha,
            sigma,
        })
    }
}

fn cluster_member_view<'a>(
    cluster: &'a ClusterInfo,
    config: &FrequencyConfig,
) -> Cow<'a, Vec<(usize, f64)>> {
    if cluster.members.len() <= config.large_cluster_cutoff {
        Cow::Borrowed(&cluster.members)
    } else {
        let mut trimmed = cluster.members.clone();
        trimmed.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        trimmed.truncate(config.knn_k.min(trimmed.len()));
        Cow::Owned(trimmed)
    }
}

fn compute_sigma(embeddings: &ndarray::Array2<f64>, factor: f64) -> f64 {
    let values: Vec<f64> = embeddings.iter().copied().collect();
    let std = standard_deviation(&values).max(1e-6);
    let n = embeddings.nrows() as f64;
    let base = factor * std;
    base * n.powf(-0.2)
}

fn compute_cluster_density(
    members: &[(usize, f64)],
    embeddings: &ndarray::Array2<f64>,
    sigma: f64,
) -> Result<f64> {
    if members.is_empty() {
        return Ok(0.0);
    }
    let mut mu = vec![0.0f64; embeddings.ncols()];
    let mut weight_sum = 0.0;
    for &(idx, weight) in members {
        let row = embeddings.row(idx);
        accumulate_weighted(&mut mu, &row, weight);
        weight_sum += weight;
    }
    if weight_sum <= 0.0 {
        return Ok(0.0);
    }
    mu.iter_mut().for_each(|v| *v /= weight_sum);

    let sigma_sq = 2.0 * sigma * sigma;
    let mut density = 0.0;
    for &(idx, weight) in members {
        let row = embeddings.row(idx);
        let dist2 = squared_distance(&row, &mu);
        density += weight * (-dist2 / sigma_sq).exp();
    }
    Ok((density / weight_sum).max(0.0))
}

fn compute_cluster_walk_prob(members: &[(usize, f64)], rw_probabilities: &[f64]) -> f64 {
    if members.is_empty() {
        return 0.0;
    }
    let mut total = 0.0;
    let mut weight_sum = 0.0;
    for &(idx, weight) in members {
        total += rw_probabilities.get(idx).copied().unwrap_or(0.0) * weight;
        weight_sum += weight;
    }
    if weight_sum > 0.0 {
        total / weight_sum
    } else {
        0.0
    }
}

fn select_alpha(candidates: &[f64], densities: &[f64], walk_probs: &[f64], folds: usize) -> f64 {
    if densities.is_empty() || walk_probs.is_empty() {
        return candidates.first().copied().unwrap_or(0.6);
    }
    let folds = folds.max(2);
    let pairs: Vec<(f64, f64)> = densities
        .iter()
        .copied()
        .zip(walk_probs.iter().copied())
        .collect();

    let mut best_alpha = candidates.first().copied().unwrap_or(0.6);
    let mut best_score = f64::MIN;

    for &alpha in candidates {
        let mut scores = Vec::new();
        for fold in 0..folds {
            let fold_pairs: Vec<_> = pairs
                .iter()
                .enumerate()
                .filter(|(idx, _)| idx % folds == fold)
                .map(|(_, value)| *value)
                .collect();
            if fold_pairs.len() < 2 {
                continue;
            }
            let freq: Vec<f64> = fold_pairs
                .iter()
                .map(|(d, r)| alpha * d + (1.0 - alpha) * r)
                .collect();
            let dens: Vec<f64> = fold_pairs.iter().map(|(d, _)| *d).collect();
            let walk: Vec<f64> = fold_pairs.iter().map(|(_, r)| *r).collect();
            let corr_dens = spearman(&freq, &dens).abs();
            let corr_walk = spearman(&freq, &walk).abs();
            scores.push((corr_dens + corr_walk) / 2.0);
        }
        if !scores.is_empty() {
            let avg_score = scores.iter().copied().sum::<f64>() / scores.len() as f64;
            if avg_score > best_score {
                best_score = avg_score;
                best_alpha = alpha;
            }
        }
    }

    best_alpha
}

fn compute_rw_probabilities(rw_result: &RandomWalkResult) -> Vec<f64> {
    let total: usize = rw_result.visit_stats.values().sum();
    let denom = total as f64;
    rw_result
        .subgraphs
        .iter()
        .map(|record| {
            let count = rw_result
                .visit_stats
                .get(&record.wl_code)
                .copied()
                .unwrap_or(0);
            if denom > 0.0 {
                count as f64 / denom
            } else {
                0.0
            }
        })
        .collect()
}

fn accumulate_weighted(target: &mut [f64], source: &ArrayView1<f64>, weight: f64) {
    for (t, s) in target.iter_mut().zip(source.iter()) {
        *t += weight * *s;
    }
}

fn squared_distance(row: &ArrayView1<f64>, center: &[f64]) -> f64 {
    row.iter()
        .zip(center.iter())
        .map(|(x, y)| {
            let diff = *x - *y;
            diff * diff
        })
        .sum()
}

fn standard_deviation(values: &[f64]) -> f64 {
    if values.len() < 2 {
        return 1.0;
    }
    let mean: f64 = values.iter().copied().sum::<f64>() / values.len() as f64;
    let var: f64 = values
        .iter()
        .map(|v| {
            let diff = *v - mean;
            diff * diff
        })
        .sum::<f64>()
        / (values.len() as f64 - 1.0);
    var.max(0.0).sqrt()
}

fn spearman(x: &[f64], y: &[f64]) -> f64 {
    if x.len() != y.len() || x.len() < 2 {
        return 0.0;
    }
    let rx = ranks(x);
    let ry = ranks(y);
    pearson(&rx, &ry)
}

fn ranks(values: &[f64]) -> Vec<f64> {
    let mut indexed: Vec<(usize, f64)> = values.iter().copied().enumerate().collect();
    indexed.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
    let mut ranks = vec![0.0; values.len()];
    let mut i = 0;
    while i < indexed.len() {
        let mut j = i + 1;
        while j < indexed.len() && (indexed[j].1 - indexed[i].1).abs() < 1e-12 {
            j += 1;
        }
        let rank = (i + j - 1) as f64 / 2.0 + 1.0;
        for k in i..j {
            ranks[indexed[k].0] = rank;
        }
        i = j;
    }
    ranks
}

fn pearson(x: &[f64], y: &[f64]) -> f64 {
    let n = x.len();
    let mean_x = x.iter().copied().sum::<f64>() / n as f64;
    let mean_y = y.iter().copied().sum::<f64>() / n as f64;
    let mut num = 0.0;
    let mut denom_x = 0.0;
    let mut denom_y = 0.0;
    for i in 0..n {
        let dx = x[i] - mean_x;
        let dy = y[i] - mean_y;
        num += dx * dy;
        denom_x += dx * dx;
        denom_y += dy * dy;
    }
    if denom_x <= 0.0 || denom_y <= 0.0 {
        0.0
    } else {
        num / (denom_x.sqrt() * denom_y.sqrt())
    }
}
