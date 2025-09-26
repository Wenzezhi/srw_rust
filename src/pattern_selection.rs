use crate::config::SelectionConfig;
use crate::frequency_quantification::{ClusterFrequency, FrequencyResult};
use crate::graph::GraphEngine;
use crate::random_walk::RandomWalkResult;
use crate::spectral_embedding::EmbeddingResult;
use anyhow::Result;
use log::info;
use ndarray::ArrayView1;
use serde::Serialize;
use std::collections::HashMap;

pub struct PatternSelector {
    config: SelectionConfig,
}

#[derive(Serialize)]
pub struct PatternRecord {
    pub cluster_id: usize,
    pub frequency: f64,
    pub spectral_density: f64,
    pub walk_probability: f64,
    pub subgraph_size: usize,
    pub node_indices: Vec<usize>,
    pub node_labels: Vec<String>,
    pub wl_code: String,
}

impl PatternSelector {
    pub fn new(config: &SelectionConfig) -> Self {
        Self {
            config: config.clone(),
        }
    }

    pub fn select(
        &self,
        graph_engine: &GraphEngine,
        freq_result: &FrequencyResult,
        embedding_result: &EmbeddingResult,
        rw_result: &RandomWalkResult,
        m_min: usize,
    ) -> Result<Vec<PatternRecord>> {
        let mut records = Vec::new();
        let centroid_map: HashMap<usize, &[f64]> = embedding_result
            .clusters
            .iter()
            .map(|cluster| (cluster.id, cluster.centroid.as_slice()))
            .collect();

        for cluster_freq in &freq_result.clusters {
            if cluster_freq.frequency <= self.config.tau {
                continue;
            }
            if let Some(record) = self.build_record(
                graph_engine,
                cluster_freq,
                &centroid_map,
                embedding_result,
                rw_result,
                m_min,
            )? {
                records.push(record);
            }
        }

        records.sort_by(|a, b| b.frequency.partial_cmp(&a.frequency).unwrap());
        if records.len() > self.config.top_k {
            records.truncate(self.config.top_k);
        }

        info!(
            "Pattern selection retained {} patterns above tau={:.3}",
            records.len(),
            self.config.tau
        );

        Ok(records)
    }

    fn build_record(
        &self,
        graph_engine: &GraphEngine,
        cluster_freq: &ClusterFrequency,
        centroid_map: &HashMap<usize, &[f64]>,
        embedding_result: &EmbeddingResult,
        rw_result: &RandomWalkResult,
        m_min: usize,
    ) -> Result<Option<PatternRecord>> {
        let centroid = match centroid_map.get(&cluster_freq.cluster_id) {
            Some(centroid) => *centroid,
            None => return Ok(None),
        };
        let representative = select_representative(
            centroid,
            &cluster_freq.members,
            &embedding_result.embeddings,
            rw_result,
            m_min,
        );
        let Some(rep_idx) = representative else {
            return Ok(None);
        };
        let subgraph = &rw_result.subgraphs[rep_idx];
        let node_indices: Vec<usize> = subgraph
            .original_nodes
            .iter()
            .map(|idx| idx.index())
            .collect();
        let node_labels: Vec<String> = subgraph
            .original_nodes
            .iter()
            .map(|idx| graph_engine.graph()[*idx].clone())
            .collect();

        Ok(Some(PatternRecord {
            cluster_id: cluster_freq.cluster_id,
            frequency: cluster_freq.frequency,
            spectral_density: cluster_freq.spectral_density,
            walk_probability: cluster_freq.walk_probability,
            subgraph_size: subgraph.graph.node_count(),
            node_indices,
            node_labels,
            wl_code: subgraph.wl_code.clone(),
        }))
    }
}

fn select_representative(
    centroid: &[f64],
    members: &[(usize, f64)],
    embeddings: &ndarray::Array2<f64>,
    rw_result: &RandomWalkResult,
    m_min: usize,
) -> Option<usize> {
    let mut best_idx = None;
    let mut best_distance = f64::MAX;
    for &(idx, _) in members {
        let subgraph = &rw_result.subgraphs[idx];
        let size = subgraph.graph.node_count();
        if size < m_min {
            continue;
        }
        let row = embeddings.row(idx);
        let distance = squared_distance(&row, centroid);
        if distance < best_distance {
            best_distance = distance;
            best_idx = Some(idx);
        }
    }
    best_idx
}

fn squared_distance(row: &ArrayView1<f64>, centroid: &[f64]) -> f64 {
    row.iter()
        .zip(centroid.iter())
        .map(|(x, y)| {
            let diff = *x - *y;
            diff * diff
        })
        .sum()
}
