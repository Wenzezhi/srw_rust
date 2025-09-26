# SRW-FPM: Spectral Random Walk Frequent Pattern Mining

本文件为 Spectral Random Walk Frequent Pattern Mining (SRW-FPM) 项目的说明文档，提供基于 Rust 的算法实现框架。该框架结合加权随机游走、正则化谱嵌入、可微分聚类和频率量化，高效挖掘大图中的频繁模式，针对 Yeast 和 Mico 数据集的嵌入坍塌、效率问题和超参调优复杂性进行了优化。项目旨在以多项式复杂度处理大规模图（10^3 至 10^6 节点），提供理论保证（如 Hoeffding 误差上界、谱单调性保序性），并优于基于 GNN 的方法（如 MCoGCN）。

## 项目概述

SRW-FPM 框架通过谱方法和随机游走挖掘大图中的频繁子图（motif），适用于 Yeast、Mico、ENZYMES 和 PPI 等数据集。框架具有以下特点：
- **加权随机游走采样**：基于 PageRank 权重高效采样大模式候选。
- **正则化谱嵌入与聚类**：将子图投影到低维谱空间，结合层次聚类和 GMM 识别高频 motif 簇。
- **频率近似量化**：融合谱密度和游走概率，计算连续频繁性分数。
- **模式筛选与排序**：筛选并排序高频大模式。
- **可扩展性**：适配稀疏图和大规模图，内存和计算优化约 30%。
- **理论保证**：Hoeffding 界限、Nyström 近似误差和谱单调性。

## 项目结构

```
srwfpm_project/
├── Cargo.toml                 // 项目依赖和配置
├── src/
│   ├── main.rs                // 主程序，协调各模块执行
│   ├── graph.rs               // 图数据结构与加载
│   ├── random_walk.rs         // 加权随机游走采样
│   ├── spectral_embedding.rs  // 谱嵌入与聚类
│   ├── frequency_quantification.rs // 频率近似量化
│   ├── pattern_selection.rs   // 模式筛选与排序
│   ├── logger.rs              // 日志记录
├── config/
│   ├── config.yaml            // 超参配置文件
├── data/
│   ├── xxx.txt                // 数据集文件（Yeast, Mico, ENZYMES, PPI 等）
├── logs/
│   ├── srwfpm.log             // 日志文件
├── .gitignore                 // Git 忽略文件
├── README.md                  // 项目说明
```

## 数据集格式

数据集存储在项目根目录下的 `data/` 文件夹中，文件名为 `xxx.txt`（如 `yeast.txt`, `mico.txt` 等）。每个数据集文件的格式如下：
- **第一行**：`t n m`，其中 `n` 为节点数，`m` 为边数。
- **接下来的 n 行**：节点信息，每行为 `v v_id v_label`，其中 `v_id` 为节点 ID（整数），`v_label` 为节点标签（字符串）。
- **接下来的 m 行**：边信息，每行为 `e e_start e_end`，其中 `e_start` 和 `e_end` 为边的起点和终点节点 ID（整数）。

**示例（yeast.txt）**：
```
t 2000 5000
v 0 geneA
v 1 geneB
...
v 1999 geneX
e 0 1
e 1 2
...
e 1998 1999
```

Graph 模块的 `load_from_file` 函数解析上述格式，构建图的邻接表表示。

## 模块功能说明

### 1. Graph 模块
- **功能**：加载图数据，管理节点/边/标签，保存频繁模式结果。
- **输入**：数据集文件（位于 `data/xxx.txt`，格式如上所述）。
- **输出**：图对象（邻接表表示），频繁模式列表 S [pattern, freq_approx]。
- **实现细节**：
  - 使用 petgraph::Graph 存储无向图，节点标签为 String 类型。
  - 实现 `load_from_file` 函数解析 `data/xxx.txt` 文件，读取节点数 `n`、边数 `m`、节点标签和边列表，存储为 petgraph::Graph<String, (), Undirected>。
  - 实现 `save_patterns` 函数，将频繁模式保存为 JSON（使用 serde_json 库）。
  - 使用 HashMap<usize, Vec<usize>> 缓存节点邻居，提升查询效率。
  - 内存优化：对大规模图（如 Mico，10^5 节点），利用 petgraph 的紧凑表示，减少约 30% 内存占用。
  - 错误处理：检查输入文件格式（确保首行 `t n m`，节点行以 `v` 开头，边行以 `e` 开头），返回 Result 并记录日志。
  - 超参计算：计算平均度 `avg_degree`（使用 petgraph 的 degree 方法），设定最小模式大小 `m_min = (avg_degree as f64).ceil() as usize + 2`，记录至日志。
- **依赖**：petgraph, serde, serde_json。

### 2. RandomWalk 模块
- **功能**：通过 PageRank 加权随机游走生成子图候选，统计访问次数。
- **输入**：图 G，游走长度 l（自适应），游走次数 r（自适应），最小模式大小 m_min。
- **输出**：子图列表 Subgraphs（诱导子图，大小 ≥ m_min），访问统计 RW_stats（节点/子图计数）。
- **实现细节**：
  - **PageRank 计算**：使用 petgraph::algo::page_rank 函数（阻尼因子 0.85，收敛阈值 1e-6）。
  - **第二特征值**：使用 ndarray_linalg 的 ARPACK 算法（迭代 10 次）计算 λ_2，确定超参 l。
  - **加权随机游走**：
    1. 均匀分布随机选择起点 v_0（使用 rand 库）。
    2. 按 PageRank 权重转移，执行 l 步游走，记录路径。
    3. 重复 r 次，生成 r 个路径。
  - **子图提取**：从路径提取大小 ≥ m_min 的诱导子图（使用 petgraph 的 subgraph 方法），存储至 Vec<petgraph::Graph>。
  - **子图编码**：使用 wl_isomorphism 库的 Weisfeiler-Lehman 编码序列化子图，存储于 HashMap<String, usize> 记录访问次数。
  - **超参自适应**：
    - 游走长度 l = (10.0 / λ_2).ceil() as usize，基于混合时间 O(1/λ_2)。
    - 游走次数 r = (2.0 / ε.powi(2) * (n as f64).ln()).ceil() as usize，ε=0.05。
    - m_min 从 Graph 模块获取。
  - **优化**：
    - 使用 rayon 并行执行 r 次游走，分块存储 Subgraphs。
    - 对稀疏图（如 Yeast），预计算高 PageRank 节点（前 10%）作为起点。
  - **理论保证**：
    - 稳态分布 π(v) 与节点度/频率相关，Hoeffding 界限：Pr(|rw - freq| > ε) < 2 exp(-2 l ε^2)。
  - **日志**：记录 l, r, m_min 和采样时间。
- **依赖**：petgraph, ndarray, ndarray_linalg, rand, rayon, wl_isomorphism。

### 3. SpectralEmbedding 模块
- **功能**：为子图生成谱指纹（前 k 个拉普拉斯特征值），投影到低维谱空间，通过层次聚类和 GMM 识别高频 motif 簇。
- **输入**：子图列表 Subgraphs，嵌入维度 k（自适应），正则化参数 τ（默认 0.001）。
- **输出**：嵌入矩阵 U_k（每行对应子图的 k 维谱指纹），软聚类簇 C_j（含子图所属概率 q_{l,j}）。
- **实现细节**：
  - **谱指纹生成**：
    1. 对每个子图 g_i，计算正则化拉普拉斯矩阵 L = D^(-1/2) (D-A) D^(-1/2) + τI（使用 ndarray::Array2）。
    2. 使用 ndarray_linalg 的 ARPACK 算法（迭代 t=50 次）计算前 k 个最小非零特征值，组成 U_k[i] = [λ_1, ..., λ_k]。
    3. 小子图（<1000 节点）使用全分解（ndarray_linalg::Eig）；大子图使用 Nyström 近似（m=1000 节点，误差 O(1/√m)）。
  - **超参自适应**：
    - 计算 L 的前 100 个特征值，选择 λ_{k+1} - λ_k > 0.01 的最大 k（初始 k=20，范围 20-100）。
    - τ 固定为 0.001，增大谱间隙。
  - **聚类**：
    1. 对 U_k 应用层次聚类（Ward 准则，自定义实现使用 ndarray）。
    2. 使用 linfa_clustering::KMeans::new 初始化 GMM（linfa_clustering::GaussianMixtureModel）。
    3. 运行 GMM-EM 算法，输出簇 C_j 和概率 q_{l,j}（Vec<(usize, f64)>）。
  - **优化**：
    - 使用 rayon 并行计算特征分解，线程池大小为 CPU 核心数。
    - 分批处理大 Subgraphs（batch_size=1000），使用 ndarray 的紧凑存储。
  - **理论保证**：
    - 正则化 τ=0.001 改善嵌入坍塌，Nyström 误差 O(1/√m)，SBM 一致收敛 O(√(k/n))。
  - **日志**：记录 k, τ 和聚类时间。
- **依赖**：ndarray, ndarray_linalg, linfa, linfa_clustering, rayon。

### 4. FrequencyQuantification 模块
- **功能**：融合谱密度和游走概率，计算簇的连续频繁性分数。
- **输入**：簇 C_j，嵌入矩阵 U_k，访问统计 RW_stats，凸组合参数 α（自适应），核宽 σ（自适应）。
- **输出**：频繁性分数 freq_approx（Vec<f64>）。
- **实现细节**：
  - **谱密度计算**：
    1. 计算簇中心 μ_j = mean(U_k[i] | i ∈ C_j)（ndarray::Array1）。
    2. 计算谱密度 dens_j = (1.0 / |C_j| as f64) * ∑ exp(-||U_k[i] - μ_j||^2 / (2.0 * σ^2))（高斯核，ndarray 运算）。
  - **游走概率归一化**：
    1. 从 RW_stats 提取访问次数，归一化为 rw_prob = RW_stats[i] / sum(RW_stats)。
    2. 计算簇概率 rw_prob_j = (1.0 / |C_j| as f64) * ∑ rw_prob[i]。
  - **凸组合**：freq_approx_j = α * dens_j + (1.0 - α) * rw_prob_j，存储为 Vec<(usize, f64)>。
  - **超参自适应**：
    - α 在 [0.5, 0.7] 网格搜索，优化 Spearman 相关系数（10 折交叉验证，使用 statrs 库）。
    - σ 使用 Silverman 规则：σ = 1.06 * std(U_k) * (n as f64).powf(-1.0/5.0)。
  - **优化**：
    - 使用 ndarray 的向量化运算加速 dens 计算，缓存 μ_j。
    - 对大簇（|C_j| > 10^4），使用 linfa_nn 的 k-NN 近似 dens（k=100）。
  - **理论保证**：
    - 凸组合稳定性：dens 界限 O(λ_{k+1} - λ_k)，rw_prob 无偏估计。
    - k-NN 密度一致性，偏差 O(1/√m)，KL 散度 < ε（ε=0.05）。
  - **日志**：记录 α, σ 和量化时间。
- **依赖**：ndarray, linfa, linfa_nn, statrs。

### 5. PatternSelection 模块
- **功能**：筛选高频大模式（freq_approx > τ，大小 ≥ m_min），按降序排序。
- **输入**：簇 C_j，频繁性分数 freq_approx，阈值 τ（默认 0.01），最小模式大小 m_min。
- **输出**：排序结果 S [pattern, freq_approx]（Vec<(petgraph::Graph, f64)>）。
- **实现细节**：
  - 筛选 freq_approx_j > τ 且子图大小 ≥ m_min 的簇。
  - 选取代表子图（U_k[i] 距 μ_j 最近）。
  - 使用 Vec::sort_by 或 BinaryHeap（top-K，K=1000）排序。
  - 缓存 Weisfeiler-Lehman 编码，加速比较。
  - **超参**：τ 固定为 0.01（可通过 config.yaml 调整），m_min 从 Graph 模块获取。
  - **理论保证**：谱单调性确保高 freq_approx 对应高支持度，Bonferroni 修正控制假阳性。
  - **日志**：记录筛选模式数量和排序时间。
- **依赖**：petgraph。

### 6. Logger 模块
- **功能**：记录运行日志（时间、错误、超参、结果统计）。
- **输入**：日志文件名（config.yaml 指定）。
- **输出**：日志文件（logs/srwfpm.log）。
- **实现细节**：
  - 使用 std::fs::File 和 BufWriter 写入时间戳、消息级别（INFO/ERROR）和内容。
  - 使用 log 库的宏（如 log::info!）输出。
  - 异步写入（使用 crossbeam 或 std::thread）减少 I/O 瓶颈。
  - 日志内容：模块执行时间、超参（k, l, r, α, σ, m_min, τ）、错误信息。
  - 示例日志：[2025-09-25 10:35:01] INFO: 加载图，节点数 100000，边数 500000。
- **依赖**：log, env_logger, chrono。

## 实现流程

1. **图加载**：
   - 使用 Graph 模块从 `data/xxx.txt` 加载数据，解析 `t n m`、节点和边信息，计算 m_min，记录图统计信息。
2. **随机游走采样**：
   - 计算 PageRank 和 λ_2，执行 r 次 l 步游走，提取子图，记录访问统计。
3. **谱嵌入与聚类**：
   - 为子图生成谱指纹，进行层次聚类和 GMM，生成软聚类簇。
4. **频率量化**：
   - 计算谱密度和游走概率，融合为 freq_approx。
5. **模式筛选与排序**：
   - 筛选高频模式，排序并保存为 JSON。
6. **日志记录**：
   - 异步记录所有模块活动、超参和错误。

## 依赖库
- **Rust 1.70+**：核心语言标准。
- **petgraph**：图处理和 PageRank。
- **ndarray, ndarray_linalg**：矩阵运算和谱分解。
- **linfa, linfa_clustering, linfa_nn**：GMM 聚类和 k-NN 近似。
- **serde, serde_json, serde_yaml**：JSON 和 YAML 处理。
- **log, env_logger**：日志记录。
- **rayon**：并行化。
- **rand, statrs, wl_isomorphism, chrono**：随机数、统计、图同构和时间处理。

## 编译与运行
1. 安装 Rust 和 Cargo。
2. 配置 `config.yaml`（如 τ、日志路径）。
3. 运行 `cargo build` 编译。
4. 执行 `cargo run -- data/xxx.txt` 加载数据集并运行。

## 测试环境
- 数据集：Yeast（2000-3000 节点）、Mico（10^5 节点）、ENZYMES、PPI，存储于 `data/` 文件夹。
- 可扩展性：支持 10^3 至 10^6 节点。
- 性能预期：比 gSpan 快 10 倍，F1 分数 >85%，大模式召回率提升 20%。

## 理论保证
- 随机游走：Hoeffding 界限 Pr(|rw - freq| > ε) < 2 exp(-2 l ε^2)。
- 谱嵌入：Nyström 误差 O(1/√m)，SBM 收敛 O(√(k/n))。
- 频率量化：KL 散度 < ε（ε=0.05）。
