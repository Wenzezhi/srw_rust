mod config;
mod graph;
mod logger;
mod random_walk;
mod spectral_embedding;
mod frequency_quantification;
mod pattern_selection;
mod wl_hash;

use anyhow::Result;
use config::AppConfig;
use graph::GraphEngine;
use logger::LoggerHandle;
use random_walk::RandomWalkEngine;
use spectral_embedding::SpectralEmbeddingEngine;
use frequency_quantification::FrequencyQuantifier;
use pattern_selection::PatternSelector;

fn main() -> Result<()> {
    // 设置
    let config = AppConfig::load("config/config.yaml")?;
    let _logger = LoggerHandle::init(&config.logging)?;

    log::info!("Starting SRW-FPM pipeline");
    // 构建图
    let graph_engine = GraphEngine::load(&config.input)?;
    let m_min = graph_engine.minimum_pattern_size();
    // 随机游走
    let rw_engine = RandomWalkEngine::new(&config.random_walk);
    let rw_result = rw_engine.sample(&graph_engine, m_min)?;
    // 特征嵌入
    let spectral_engine = SpectralEmbeddingEngine::new(&config.embedding);
    let embedding_result = spectral_engine.embed(&rw_result)?;
    // 频度量化
    let quantifier = FrequencyQuantifier::new(&config.frequency);
    let freq_result = quantifier.quantify(&embedding_result, &rw_result)?;
    // 模式选择
    let selector = PatternSelector::new(&config.selection);
    let patterns = selector.select(
        &graph_engine,
        &freq_result,
        &embedding_result,
        &rw_result,
        m_min,
    )?;

    graph_engine.save_patterns(&config.output, &patterns)?;

    log::info!("Pipeline completed with {} patterns", patterns.len());

    Ok(())
}