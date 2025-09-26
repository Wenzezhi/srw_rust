use crate::config::RandomWalkConfig;
use crate::graph::{GraphEngine, SGraph};
use crate::wl_hash::wl_hash;
use anyhow::Result;
use itertools::Itertools;
use log::info;
use petgraph::graph::NodeIndex;
use rand::prelude::*;
use rand::SeedableRng;
use rayon::prelude::*;
use std::collections::{HashMap, HashSet};

pub struct RandomWalkEngine {
    config: RandomWalkConfig,
}

pub struct SubgraphRecord {
    pub graph: SGraph,
    pub original_nodes: Vec<NodeIndex>,
    pub wl_code: String,
}

pub struct RandomWalkResult {
    pub subgraphs: Vec<SubgraphRecord>,
    pub visit_stats: HashMap<String, usize>,
    pub pagerank: HashMap<NodeIndex, f64>,
    pub walk_length: usize,
    pub walk_count: usize,
}

impl RandomWalkEngine {
    pub fn new(config: &RandomWalkConfig) -> Self {
        Self {
            config: config.clone(),
        }
    }

    pub fn sample(&self, graph_engine: &GraphEngine, m_min: usize) -> Result<RandomWalkResult> {
        let pagerank_scores = compute_pagerank(graph_engine, &self.config)?;
        let lambda2 = estimate_lambda2(graph_engine)?;
        let walk_length = ((10.0 / lambda2).ceil() as usize).max(m_min);
        let node_count = graph_engine.graph().node_count();
        let eps = self.config.epsilon.max(1e-6);
        let walk_count = ((2.0 / (eps * eps)) * (node_count as f64).ln())
            .ceil()
            .max(1.0) as usize;

        info!(
            "Random walk parameters: lambda2={:.4}, walk_length={}, walk_count={}",
            lambda2, walk_length, walk_count
        );

        let start_nodes = choose_start_nodes(
            graph_engine,
            &pagerank_scores,
            self.config.pr_cache_fraction,
        );
        let seed = self.config.seed.unwrap_or(42);

        let subgraphs: Vec<_> = (0..walk_count)
            .into_par_iter()
            .filter_map(|idx| {
                let mut rng = rand::rngs::SmallRng::seed_from_u64(seed ^ (idx as u64 + 1));
                run_walk(
                    graph_engine,
                    &pagerank_scores,
                    &start_nodes,
                    walk_length,
                    m_min,
                    &mut rng,
                )
            })
            .collect();

        let mut visit_stats: HashMap<String, usize> = HashMap::new();
        for record in &subgraphs {
            *visit_stats.entry(record.wl_code.clone()).or_insert(0) += 1;
        }

        info!(
            "Random walk sampling produced {} subgraphs ({} unique hashes)",
            subgraphs.len(),
            visit_stats.len()
        );

        Ok(RandomWalkResult {
            subgraphs,
            visit_stats,
            pagerank: pagerank_scores,
            walk_length,
            walk_count,
        })
    }
}

fn compute_pagerank(
    graph_engine: &GraphEngine,
    config: &RandomWalkConfig,
) -> Result<HashMap<NodeIndex, f64>> {
    let graph = graph_engine.graph();
    let damping = config.damping;
    let tolerance = config.tolerance;
    let n = graph.node_count();
    if n == 0 {
        return Ok(HashMap::new());
    }
    let mut ranks: HashMap<NodeIndex, f64> = graph
        .node_indices()
        .map(|idx| (idx, 1.0 / n as f64))
        .collect();
    let teleport = (1.0 - damping) / n as f64;
    let mut delta = f64::MAX;
    let mut iter = 0;
    while delta > tolerance && iter < 200 {
        iter += 1;
        delta = 0.0;
        let mut next = HashMap::with_capacity(n);
        for node in graph.node_indices() {
            let mut rank_sum = 0.0;
            for neighbor in graph.neighbors(node) {
                let degree = graph_engine.neighbors(neighbor).len() as f64;
                if degree > 0.0 {
                    rank_sum += ranks.get(&neighbor).copied().unwrap_or(0.0) / degree;
                }
            }
            let new_rank = teleport + damping * rank_sum;
            delta = delta.max((new_rank - ranks.get(&node).copied().unwrap_or(0.0)).abs());
            next.insert(node, new_rank);
        }
        ranks = next;
    }
    Ok(ranks)
}
fn estimate_lambda2(graph_engine: &GraphEngine) -> Result<f64> {
    let graph = graph_engine.graph();
    let n = graph.node_count();
    if n == 0 {
        return Ok(1.0);
    }
    if n > 2000 {
        let avg_degree = graph_engine.average_degree().max(1.0);
        return Ok((avg_degree / (avg_degree + 1.0)).max(1e-3));
    }

    use nalgebra::{DMatrix, SymmetricEigen};

    let mut laplacian = DMatrix::<f64>::zeros(n, n);
    let mut index_map: HashMap<NodeIndex, usize> = HashMap::with_capacity(n);
    for (i, node) in graph.node_indices().enumerate() {
        index_map.insert(node, i);
    }
    for node in graph.node_indices() {
        let i = index_map[&node];
        let degree = graph.neighbors(node).count() as f64;
        laplacian[(i, i)] = degree;
    }
    for edge in graph.edge_indices() {
        if let Some((u, v)) = graph.edge_endpoints(edge) {
            let i = index_map[&u];
            let j = index_map[&v];
            laplacian[(i, j)] -= 1.0;
            laplacian[(j, i)] -= 1.0;
        }
    }

    let eigen = SymmetricEigen::new(laplacian);
    let mut values: Vec<f64> = eigen.eigenvalues.iter().copied().collect();
    values.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let lambda2 = values.into_iter().find(|v| *v > 1e-8).unwrap_or(1.0);
    Ok(lambda2.max(1e-3))
}
fn choose_start_nodes(
    graph_engine: &GraphEngine,
    pagerank_scores: &HashMap<NodeIndex, f64>,
    fraction: f64,
) -> Vec<NodeIndex> {
    let mut sorted = pagerank_scores
        .iter()
        .map(|(idx, score)| (*idx, *score))
        .collect_vec();
    sorted.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    let fraction = fraction.clamp(0.01, 1.0);
    let count = ((graph_engine.graph().node_count() as f64) * fraction)
        .ceil()
        .max(1.0) as usize;
    sorted.into_iter().take(count).map(|(idx, _)| idx).collect()
}

fn run_walk(
    graph_engine: &GraphEngine,
    pagerank_scores: &HashMap<NodeIndex, f64>,
    start_nodes: &[NodeIndex],
    walk_length: usize,
    m_min: usize,
    rng: &mut rand::rngs::SmallRng,
) -> Option<SubgraphRecord> {
    if start_nodes.is_empty() {
        return None;
    }
    let start = *start_nodes.choose(rng)?;
    let mut visited: Vec<NodeIndex> = vec![start];
    let mut current = start;

    for _ in 0..walk_length {
        let neighbors = graph_engine.neighbors(current);
        if neighbors.is_empty() {
            break;
        }
        if let Some(next) = select_weighted_neighbor(neighbors, pagerank_scores, rng) {
            visited.push(next);
            current = next;
        } else {
            break;
        }
    }

    let unique_nodes: HashSet<NodeIndex> = visited.into_iter().collect();
    if unique_nodes.len() < m_min {
        return None;
    }
    let mut nodes_vec: Vec<NodeIndex> = unique_nodes.into_iter().collect();
    nodes_vec.sort();

    let graph = induce_subgraph(graph_engine.graph(), &nodes_vec);
    let wl_code = wl_hash(&graph, 2);

    Some(SubgraphRecord {
        graph,
        original_nodes: nodes_vec,
        wl_code,
    })
}

fn select_weighted_neighbor(
    neighbors: &[NodeIndex],
    pagerank_scores: &HashMap<NodeIndex, f64>,
    rng: &mut rand::rngs::SmallRng,
) -> Option<NodeIndex> {
    let mut total = 0.0;
    let mut weights = Vec::with_capacity(neighbors.len());
    for &neighbor in neighbors {
        let w = *pagerank_scores.get(&neighbor).unwrap_or(&1e-6);
        total += w;
        weights.push((neighbor, w));
    }
    if total <= 0.0 {
        return None;
    }
    let mut sample = rng.gen::<f64>() * total;
    for (neighbor, weight) in weights {
        if sample <= weight {
            return Some(neighbor);
        }
        sample -= weight;
    }
    neighbors.last().copied()
}

fn induce_subgraph(graph: &SGraph, nodes: &[NodeIndex]) -> SGraph {
    let mut subgraph = SGraph::with_capacity(nodes.len(), nodes.len() * (nodes.len() - 1) / 2);
    let mut map: HashMap<NodeIndex, NodeIndex> = HashMap::with_capacity(nodes.len());
    for &node in nodes {
        let idx = subgraph.add_node(graph[node].clone());
        map.insert(node, idx);
    }
    for (i, &u) in nodes.iter().enumerate() {
        for &v in &nodes[i + 1..] {
            if graph.contains_edge(u, v) {
                let u_new = map[&u];
                let v_new = map[&v];
                subgraph.update_edge(u_new, v_new, ());
            }
        }
    }
    subgraph
}
