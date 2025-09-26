use crate::config::{InputConfig, OutputConfig};
use anyhow::{anyhow, Context, Result};
use log::info;
use petgraph::graph::{Graph, NodeIndex};
use petgraph::Undirected;
use serde::Serialize;
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufRead, BufReader};

pub type SGraph = Graph<String, (), Undirected>;

pub struct GraphEngine {
    graph: SGraph,
    neighbor_cache: HashMap<NodeIndex, Vec<NodeIndex>>,
    m_min: usize,
}

impl GraphEngine {
    pub fn load(config: &InputConfig) -> Result<Self> {
        let file = File::open(&config.dataset_path).with_context(|| {
            format!("Failed to open dataset: {}", config.dataset_path.display())
        })?;
        let reader = BufReader::new(file);

        let mut lines = reader.lines();
        let header = lines
            .next()
            .ok_or_else(|| anyhow!("Missing header line"))??;
        let header_parts: Vec<_> = header.split_whitespace().collect();
        if header_parts.len() != 3 || header_parts[0] != "t" {
            return Err(anyhow!("Invalid header format; expected `t n m`"));
        }
        let node_count: usize = header_parts[1]
            .parse()
            .context("Failed to parse node count")?;
        let edge_count: usize = header_parts[2]
            .parse()
            .context("Failed to parse edge count")?;

        let mut graph = SGraph::with_capacity(node_count, edge_count);
        let mut index_map: Vec<Option<NodeIndex>> = vec![None; node_count];

        for _ in 0..node_count {
            let line = lines
                .next()
                .ok_or_else(|| anyhow!("Unexpected end of file while reading nodes"))??;
            let parts: Vec<_> = line.split_whitespace().collect();
            if parts.len() < 3 || parts[0] != "v" {
                return Err(anyhow!("Invalid node line: {line}"));
            }
            let node_id: usize = parts[1].parse().context("Failed to parse node id")?;
            if node_id >= node_count {
                return Err(anyhow!("Node id {node_id} out of range"));
            }
            let label = parts[2..].join(" ");
            let node_index = graph.add_node(label);
            index_map[node_id] = Some(node_index);
        }

        for _ in 0..edge_count {
            let line = lines
                .next()
                .ok_or_else(|| anyhow!("Unexpected end of file while reading edges"))??;
            let parts: Vec<_> = line.split_whitespace().collect();
            if parts.len() < 3 || parts[0] != "e" {
                return Err(anyhow!("Invalid edge line: {line}"));
            }
            let start_id: usize = parts[1].parse().context("Failed to parse start id")?;
            let end_id: usize = parts[2].parse().context("Failed to parse end id")?;
            let start = index_map[start_id].ok_or_else(|| anyhow!("Unknown node id {start_id}"))?;
            let end = index_map[end_id].ok_or_else(|| anyhow!("Unknown node id {end_id}"))?;
            if start != end {
                graph.update_edge(start, end, ());
            }
        }

        let neighbor_cache = build_neighbor_cache(&graph);
        let avg_degree = average_degree(&graph);
        let m_min = avg_degree.ceil() as usize + 2;

        info!(
            "Loaded graph: nodes={}, edges={}, avg_degree={:.2}, m_min={}",
            graph.node_count(),
            graph.edge_count(),
            avg_degree,
            m_min
        );

        Ok(Self {
            graph,
            neighbor_cache,
            m_min,
        })
    }

    pub fn graph(&self) -> &SGraph {
        &self.graph
    }

    pub fn neighbors(&self, node: NodeIndex) -> &[NodeIndex] {
        self.neighbor_cache
            .get(&node)
            .map(|v| v.as_slice())
            .unwrap_or(&[])
    }

    pub fn node_indices(&self) -> Vec<NodeIndex> {
        self.graph.node_indices().collect()
    }

    pub fn minimum_pattern_size(&self) -> usize {
        self.m_min
    }

    pub fn average_degree(&self) -> f64 {
        average_degree(&self.graph)
    }

    pub fn save_patterns<T>(&self, output: &OutputConfig, patterns: &[T]) -> Result<()>
    where
        T: Serialize,
    {
        let file = File::create(&output.patterns_path).with_context(|| {
            format!(
                "Failed to create pattern file: {}",
                output.patterns_path.display()
            )
        })?;
        serde_json::to_writer_pretty(file, patterns).context("Failed to write patterns to JSON")?;
        Ok(())
    }
}

fn build_neighbor_cache(graph: &SGraph) -> HashMap<NodeIndex, Vec<NodeIndex>> {
    graph
        .node_indices()
        .map(|idx| {
            let mut neighbors: Vec<_> = graph.neighbors(idx).collect();
            neighbors.sort_unstable();
            (idx, neighbors)
        })
        .collect()
}

fn average_degree(graph: &SGraph) -> f64 {
    if graph.node_count() == 0 {
        return 0.0;
    }
    2.0 * graph.edge_count() as f64 / graph.node_count() as f64
}
