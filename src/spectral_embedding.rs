use crate::config::EmbeddingConfig;
use crate::random_walk::{RandomWalkResult, SubgraphRecord};
use anyhow::{anyhow, Result};
use log::info;
use ndarray::{Array1, Array2, ArrayBase, Data, Ix1};
use nalgebra::{DMatrix, SymmetricEigen};
use rand::SeedableRng;
use rand::seq::IteratorRandom;
use rayon::prelude::*;
use std::collections::{HashMap, HashSet};

pub struct SpectralEmbeddingEngine {
    config: EmbeddingConfig,
}

pub struct ClusterInfo {
    pub id: usize,
    pub centroid: Vec<f64>,
    pub variance: f64,
    pub members: Vec<(usize, f64)>,
}

pub struct EmbeddingResult {
    pub embeddings: Array2<f64>,
    pub eigenvalues: Vec<Vec<f64>>,
    pub k: usize,
    pub clusters: Vec<ClusterInfo>,
}

impl SpectralEmbeddingEngine {
    pub fn new(config: &EmbeddingConfig) -> Self {
        Self {
            config: config.clone(),
        }
    }

    pub fn embed(&self, rw_result: &RandomWalkResult) -> Result<EmbeddingResult> {
        if rw_result.subgraphs.is_empty() {
            return Err(anyhow!("No subgraphs available for embedding"));
        }
        let max_k = self.config.max_k;
        let tau = self.config.tau;
        let eigen_pairs: Vec<Vec<f64>> = rw_result
            .subgraphs
            .par_iter()
            .map(|record| {
                compute_spectral_fingerprint(record, max_k, tau, self.config.nystrom_samples)
            })
            .collect::<Result<Vec<_>>>()?;

        let k = determine_k(
            &eigen_pairs,
            self.config.initial_k,
            self.config.max_k,
            self.config.gap_threshold,
        );
        let embedding_matrix = build_embedding_matrix(&eigen_pairs, k)?;

        info!(
            "Spectral embedding configured with k={}, tau={}, subgraphs={}",
            k,
            tau,
            embedding_matrix.nrows()
        );

        let cluster_count = determine_cluster_count(embedding_matrix.nrows());
        let (clusters, responsibilities) = run_clustering(&embedding_matrix, cluster_count)?;

        let cluster_infos = build_cluster_infos(&responsibilities, &clusters);

        Ok(EmbeddingResult {
            embeddings: embedding_matrix,
            eigenvalues: eigen_pairs,
            k,
            clusters: cluster_infos,
        })
    }
}

fn compute_spectral_fingerprint(
    record: &SubgraphRecord,
    max_k: usize,
    tau: f64,
    nystrom_samples: usize,
) -> Result<Vec<f64>> {
    let graph = &record.graph;
    let n = graph.node_count();
    if n == 0 {
        return Ok(vec![]);
    }
    let mut laplacian = DMatrix::<f64>::zeros(n, n);
    let index_map: HashMap<_, _> = graph
        .node_indices()
        .enumerate()
        .map(|(i, idx)| (idx, i))
        .collect();

    for node in graph.node_indices() {
        let i = index_map[&node];
        let degree = graph.neighbors(node).count() as f64;
        laplacian[(i, i)] = degree + tau;
    }
    for edge in graph.edge_indices() {
        if let Some((u, v)) = graph.edge_endpoints(edge) {
            let i = index_map[&u];
            let j = index_map[&v];
            laplacian[(i, j)] -= 1.0;
            laplacian[(j, i)] -= 1.0;
        }
    }

    let eigen_count = max_k.min(n).max(1);
    if n <= nystrom_samples {
        let eigen = SymmetricEigen::new(laplacian);
        let mut vals: Vec<f64> = eigen.eigenvalues.iter().copied().collect();
        vals.sort_by(|a, b| a.partial_cmp(b).unwrap());
        Ok(vals.into_iter().take(eigen_count).collect())
    } else {
        Ok(nystrom_approximation(&laplacian, eigen_count, nystrom_samples))
    }
}

fn nystrom_approximation(matrix: &DMatrix<f64>, eigen_count: usize, samples: usize) -> Vec<f64> {
    let n = matrix.nrows();
    let sample_count = samples.min(n).max(eigen_count);
    let mut rng = rand::rngs::SmallRng::seed_from_u64(1234);
    let indices: Vec<usize> = (0..n).choose_multiple(&mut rng, sample_count);
    let mut w = DMatrix::<f64>::zeros(sample_count, sample_count);
    for (i_idx, &i) in indices.iter().enumerate() {
        for (j_idx, &j) in indices.iter().enumerate() {
            w[(i_idx, j_idx)] = matrix[(i, j)];
        }
    }
    let eigen = SymmetricEigen::new(w);
    let mut vals: Vec<f64> = eigen.eigenvalues.iter().copied().collect();
    vals.sort_by(|a, b| a.partial_cmp(b).unwrap());
    vals.into_iter().take(eigen_count).collect()
}


fn determine_cluster_count(samples: usize) -> usize {
    let approx = (samples as f64 / 25.0).ceil() as usize;
    approx.clamp(2, samples.max(2))
}

struct ClusterState {
    centroid: Array1<f64>,
    variance: f64,
}

fn run_clustering(
    data: &Array2<f64>,
    cluster_count: usize,
) -> Result<(Vec<ClusterState>, Vec<Vec<f64>>)> {
    let n = data.nrows();
    let dim = data.ncols();
    let mut rng = rand::rngs::SmallRng::seed_from_u64(7777);

    let mut centers: Vec<Array1<f64>> = initial_centers(data, cluster_count, &mut rng);
    let mut assignments = vec![0usize; n];

    for _ in 0..100 {
        let mut changed = false;
        for (i, sample) in data.outer_iter().enumerate() {
            let (cluster_idx, _) = centers
                .iter()
                .enumerate()
                .map(|(idx, center)| (idx, squared_distance(&sample, center)))
                .min_by(|a, b| a.1.partial_cmp(&b.1).unwrap())
                .unwrap();
            if assignments[i] != cluster_idx {
                assignments[i] = cluster_idx;
                changed = true;
            }
        }
        update_centers(data, &assignments, &mut centers);
        if !changed {
            break;
        }
    }

    let (variances, weights) = compute_cluster_statistics(data, &assignments, &centers, dim);
    let states: Vec<ClusterState> = centers
        .into_iter()
        .enumerate()
        .map(|(idx, centroid)| ClusterState {
            centroid,
            variance: variances[idx],
        })
        .collect();

    let responsibilities = compute_responsibilities(data, &states, &weights);

    Ok((states, responsibilities))
}

fn initial_centers(
    data: &Array2<f64>,
    cluster_count: usize,
    rng: &mut rand::rngs::SmallRng,
) -> Vec<Array1<f64>> {
    let mut centers = Vec::with_capacity(cluster_count);
    let mut chosen = HashSet::new();
    for _ in 0..cluster_count {
        if let Some((idx, sample)) = data
            .outer_iter()
            .enumerate()
            .filter(|(idx, _)| !chosen.contains(idx))
            .choose(rng)
        {
            centers.push(sample.to_owned());
            chosen.insert(idx);
        }
    }
    while centers.len() < cluster_count {
        centers.push(Array1::zeros(data.ncols()));
    }
    centers
}

fn update_centers(data: &Array2<f64>, assignments: &[usize], centers: &mut [Array1<f64>]) {
    let cluster_count = centers.len();
    let dim = data.ncols();
    let mut sums = vec![Array1::<f64>::zeros(dim); cluster_count];
    let mut counts = vec![0usize; cluster_count];

    for (idx, sample) in data.outer_iter().enumerate() {
        let cluster = assignments[idx].min(cluster_count - 1);
        sums[cluster] = &sums[cluster] + &sample;
        counts[cluster] += 1;
    }
    for (center, (sum, count)) in centers
        .iter_mut()
        .zip(sums.into_iter().zip(counts.into_iter()))
    {
        if count > 0 {
            *center = sum.mapv(|x| x / count as f64);
        }
    }
}

fn compute_cluster_statistics(
    data: &Array2<f64>,
    assignments: &[usize],
    centers: &[Array1<f64>],
    _dim: usize,
) -> (Vec<f64>, Vec<f64>) {
    let cluster_count = centers.len();
    let mut variances = vec![1.0; cluster_count];
    let mut counts = vec![0usize; cluster_count];
    let mut sums = vec![0.0f64; cluster_count];

    for (idx, sample) in data.outer_iter().enumerate() {
        let cluster = assignments[idx].min(cluster_count - 1);
        let dist2 = squared_distance(&sample, &centers[cluster]);
        sums[cluster] += dist2;
        counts[cluster] += 1;
    }
    for i in 0..cluster_count {
        if counts[i] > 0 {
            variances[i] = (sums[i] / counts[i] as f64).max(1e-6);
        } else {
            variances[i] = 1.0;
        }
    }
    let total = assignments.len().max(1) as f64;
    let weights = counts
        .into_iter()
        .map(|c| (c as f64 / total).max(1e-6))
        .collect();
    (variances, weights)
}

fn compute_responsibilities(
    data: &Array2<f64>,
    states: &[ClusterState],
    weights: &[f64],
) -> Vec<Vec<f64>> {
    let n = data.nrows();
    let cluster_count = states.len();
    let mut result = vec![vec![0.0; cluster_count]; n];

    for (idx, sample) in data.outer_iter().enumerate() {
        let mut unnorm = Vec::with_capacity(cluster_count);
        for (cluster_idx, state) in states.iter().enumerate() {
            let dist2 = squared_distance(&sample, &state.centroid);
            let variance = state.variance.max(1e-6);
            let weight = weights[cluster_idx];
            let value = (-dist2 / (2.0 * variance)).exp() * weight;
            unnorm.push(value);
        }
        let sum: f64 = unnorm.iter().sum();
        if sum > 0.0 {
            for (cluster_idx, value) in unnorm.into_iter().enumerate() {
                result[idx][cluster_idx] = value / sum;
            }
        } else {
            let uniform = 1.0 / cluster_count as f64;
            for cluster_idx in 0..cluster_count {
                result[idx][cluster_idx] = uniform;
            }
        }
    }
    result
}

fn build_cluster_infos(responsibilities: &[Vec<f64>], states: &[ClusterState]) -> Vec<ClusterInfo> {
    let cluster_count = states.len();
    let mut members: Vec<Vec<(usize, f64)>> = vec![Vec::new(); cluster_count];
    for (sample_idx, probs) in responsibilities.iter().enumerate() {
        for (cluster_idx, &p) in probs.iter().enumerate() {
            if p > 1e-6 {
                members[cluster_idx].push((sample_idx, p));
            }
        }
    }
    states
        .iter()
        .enumerate()
        .map(|(idx, state)| ClusterInfo {
            id: idx,
            centroid: state.centroid.to_vec(),
            variance: state.variance,
            members: members[idx].clone(),
        })
        .collect()
}

fn squared_distance<A, B>(a: &ArrayBase<A, Ix1>, b: &ArrayBase<B, Ix1>) -> f64
where
    A: Data<Elem = f64>,
    B: Data<Elem = f64>,
{
    a
        .iter()
        .zip(b.iter())
        .map(|(x, y)| {
            let diff = *x - *y;
            diff * diff
        })
        .sum()
}




fn determine_k(
    eigen_pairs: &[Vec<f64>],
    initial_k: usize,
    max_k: usize,
    gap_threshold: f64,
) -> usize {
    let max_available = eigen_pairs
        .iter()
        .map(|vals| vals.len())
        .min()
        .unwrap_or(initial_k)
        .max(1);
    let limit = max_k.min(max_available).max(1);
    for i in 0..(limit.saturating_sub(1)) {
        let mut gaps = Vec::new();
        for vals in eigen_pairs {
            if vals.len() > i + 1 {
                gaps.push(vals[i + 1] - vals[i]);
            }
        }
        if !gaps.is_empty() {
            let avg_gap = gaps.iter().copied().sum::<f64>() / gaps.len() as f64;
            if avg_gap > gap_threshold {
                return (i + 1).max(1);
            }
        }
    }
    initial_k.min(limit).max(1)
}



fn build_embedding_matrix(eigen_pairs: &[Vec<f64>], k: usize) -> Result<Array2<f64>> {
    let rows = eigen_pairs.len();
    if rows == 0 {
        return Err(anyhow!("No eigenvalues available"));
    }
    let mut data = Array2::<f64>::zeros((rows, k));
    for (row_idx, values) in eigen_pairs.iter().enumerate() {
        for col in 0..k {
            let value = *values.get(col).unwrap_or_else(|| values.last().unwrap());
            data[(row_idx, col)] = value;
        }
    }
    Ok(data)
}



