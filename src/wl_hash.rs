use crate::graph::SGraph;
use petgraph::graph::NodeIndex;
use std::collections::hash_map::DefaultHasher;
use std::collections::HashMap;
use std::hash::{Hash, Hasher};

pub fn wl_hash(graph: &SGraph, iterations: usize) -> String {
    if graph.node_count() == 0 {
        return String::new();
    }
    let mut labels: HashMap<NodeIndex, String> = graph
        .node_indices()
        .map(|idx| (idx, graph[idx].clone()))
        .collect();

    for _ in 0..iterations.max(1) {
        let mut next = HashMap::with_capacity(labels.len());
        for node in graph.node_indices() {
            let mut neighbor_labels: Vec<_> = graph
                .neighbors(node)
                .map(|n| labels.get(&n).cloned().unwrap_or_default())
                .collect();
            neighbor_labels.sort();
            let new_label = format!(
                "{}|{}",
                labels.get(&node).cloned().unwrap_or_default(),
                neighbor_labels.join(",")
            );
            next.insert(node, compress_label(&new_label));
        }
        labels = next;
    }

    let mut all_labels: Vec<_> = labels
        .iter()
        .map(|(idx, lbl)| format!("{}:{}", idx.index(), lbl))
        .collect();
    all_labels.sort();
    let mut hasher = DefaultHasher::new();
    all_labels.hash(&mut hasher);
    format!("{:016x}", hasher.finish())
}

fn compress_label(label: &str) -> String {
    let mut hasher = DefaultHasher::new();
    label.hash(&mut hasher);
    format!("{:016x}", hasher.finish())
}
