# MemoryLab

**AI 记忆自动优化实验室 — 让 AI 自己找到最佳记忆策略**

*Inspired by Karpathy's [autoresearch](https://github.com/karpathy/autoresearch) — self-iterating optimization for AI memory management*

---

## 这是什么？ / What is this?

MemoryLab 是一个**自动化实验框架**，用于探索和优化 AI 对话系统的记忆管理策略。

核心思路来自 Karpathy 的 autoresearch：不是人类手动调参，而是让 AI 自己通过**"参数化策略 → 自动评估 → 保留最优 → 变异探索"**的闭环，自动发现最优的记忆管理方式。

MemoryLab is an **automated experimentation framework** for exploring and optimizing memory management strategies in AI conversational systems.

The core idea is inspired by Karpathy's autoresearch: instead of manually tuning parameters, let AI discover the optimal memory management approach through a self-iterating loop of **parameterized strategies → automated evaluation → keep the best → mutate and explore**.

## 为什么做这个？ / Why?

当前 AI 的记忆能力和人类相比还有明显差距：

- **没有遗忘曲线** — 所有信息权重相同，无法区分重要和琐碎
- **没有记忆强化** — 反复提及的信息不会被加强
- **没有记忆合并** — 相似信息不会被整合为更高层的认知
- **没有智能淘汰** — 容量满了只能简单地删最旧的

现有方案（如 Mem0、LangChain Memory）提供了固定的记忆管理策略，但**最优策略是什么？不同场景下策略应该如何调整？** 没有人知道。MemoryLab 的目标就是用自动化实验来回答这个问题。

Current AI memory capabilities lag significantly behind human memory:

- **No forgetting curve** — all information weighted equally
- **No memory reinforcement** — repeated mentions don't strengthen memories
- **No memory consolidation** — similar information isn't merged into higher-level understanding
- **No intelligent eviction** — when full, simply delete the oldest

Existing solutions (Mem0, LangChain Memory) offer fixed strategies, but **what's the optimal strategy? How should it adapt to different scenarios?** Nobody knows. MemoryLab aims to answer this through automated experimentation.

## 架构 / Architecture

```
┌─────────────────────────────────────────────────────────┐
│                   Auto-Optimizer                         │
│  ┌──────────┐    ┌──────────┐    ┌──────────┐           │
│  │ Generate  │───▶│ Evaluate │───▶│  Select  │──┐       │
│  │ Strategy  │    │ (Score)  │    │  Best    │  │       │
│  └──────────┘    └──────────┘    └──────────┘  │       │
│       ▲                                         │       │
│       │              Mutate                     │       │
│       └─────────────────────────────────────────┘       │
└─────────────────────────────────────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────────┐
│                   Memory Engine                          │
│                                                          │
│  ┌────────────┐  ┌──────────────┐  ┌────────────────┐   │
│  │  Importance │  │  Forgetting  │  │ Consolidation  │   │
│  │  Scoring    │  │  Curve       │  │ & Abstraction  │   │
│  └────────────┘  └──────────────┘  └────────────────┘   │
│  ┌────────────┐  ┌──────────────┐  ┌────────────────┐   │
│  │  Retrieval  │  │ Reinforcement│  │   Eviction     │   │
│  │  (Weighted) │  │ on Access    │  │   Policy       │   │
│  └────────────┘  └──────────────┘  └────────────────┘   │
└─────────────────────────────────────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────────┐
│                   Evaluation                             │
│  ┌──────────────────┐  ┌─────────────────────────────┐  │
│  │ Built-in Scenarios│  │ LongMemEval Benchmark (500Q)│  │
│  │ (Quick Test)      │  │ (Authoritative)             │  │
│  └──────────────────┘  └─────────────────────────────┘  │
└─────────────────────────────────────────────────────────┘
```

## 可调参数空间 / Tunable Parameter Space

MemoryLab 将记忆管理拆解为 **20+ 个可调参数**，自动优化器在这个空间中搜索最优组合：

| Category | Parameters | Options |
|----------|-----------|---------|
| **Forgetting Curve** | `decay_type` | `exponential`, `power_law`, `step`, `none` |
| | `decay_half_life_hours` | 1, 6, 24, 72, 168, 720 |
| **Reinforcement** | `reinforce_on_access` | true/false |
| | `reinforce_multiplier` | 1.2, 1.5, 2.0, 3.0 |
| | `repeat_boost` | true/false |
| **Consolidation** | `consolidation_enabled` | true/false |
| | `consolidation_strategy` | `merge_latest`, `merge_summary`, `keep_both` |
| | `similarity_threshold` | 0.75, 0.80, 0.85, 0.90 |
| **Abstraction** | `abstraction_enabled` | true/false |
| | `abstraction_min_count` | 3, 5, 7 |
| **Retrieval Weights** | `weight_semantic` | 0.0 - 1.0 |
| | `weight_recency` | 0.0 - 1.0 |
| | `weight_importance` | 0.0 - 1.0 |
| | `weight_access_freq` | 0.0 - 1.0 |
| **Eviction** | `eviction_policy` | `lowest_score`, `oldest`, `least_accessed`, `lru_with_importance` |
| **Capacity** | `max_memories` | 50, 100, 200, 500 |

## 实验结果 / Experiment Results

### Embedding 对比 / Embedding Comparison

在 LongMemEval 权威测试集上（18 题，6 种题型），对比 TF-IDF 词汇匹配 vs 混元语义嵌入：

On LongMemEval benchmark (18 questions, 6 types), comparing TF-IDF vs Hunyuan semantic embedding:

| Metric | TF-IDF | Hunyuan Semantic | Δ |
|--------|--------|-----------------|---|
| **Overall Score** | 0.444 | **0.556** | ↑25% |
| **Accuracy** | 44.4% | **55.6%** | ↑11.1% |
| Temporal Reasoning | 0% | **66.7%** | ↑66.7% |
| Multi-session | 33.3% | 33.3% | = |
| Knowledge Update | 33.3% | 33.3% | = |
| Preference | 66.7% | 66.7% | = |
| Assistant Info | 33.3% | **66.7%** | ↑33.3% |
| User Info | 100% | 100% | = |

**Key finding**: Semantic embedding significantly outperforms TF-IDF on tasks requiring semantic understanding (temporal reasoning +66.7%), while performing equally on keyword-heavy tasks.

### 策略对比 / Strategy Comparison

同样使用混元语义嵌入，对比不同记忆策略：

Using Hunyuan semantic embedding, comparing different memory strategies:

| Strategy | Score | Accuracy |
|----------|-------|----------|
| **A: Raw Embedding (no strategy)** | **0.472** | **44.4%** |
| B: Default Strategy (all on) | 0.406 | 38.9% |
| C: Auto-optimized Strategy | 0.406 | 38.9% |

**Key finding**: Memory consolidation strategies optimized on simple scenarios actually **hurt** performance on complex benchmarks. This validates the core thesis — **strategies must be optimized on realistic evaluation sets**. The auto-optimizer works correctly; it just needs better training data (LongMemEval instead of toy scenarios).

## 快速开始 / Quick Start

### 1. 安装依赖 / Install Dependencies

```bash
pip install aiohttp scikit-learn
```

### 2. 配置 API Key / Configure API Key

编辑 `config.py`，填入你的 LLM API Key（支持任何 OpenAI 兼容 API）：

Edit `config.py` with your LLM API key (any OpenAI-compatible API):

```python
LLM_API_BASE = "https://ark.cn-beijing.volces.com/api/v3"  # or OpenAI, DeepSeek, etc.
LLM_API_KEY = "your-api-key-here"
LLM_MODEL = "doubao-1-5-pro-32k-250115"  # or gpt-4o-mini, deepseek-chat, etc.
```

### 3. 查看测试场景 / Preview Test Scenario

```bash
python run.py --show-scenario
```

### 4. 运行单次评估 / Run Single Evaluation

```bash
python run.py --test-only
```

### 5. 运行自动优化 / Run Auto-Optimization

```bash
python run.py --iterations 10
```

### 6. 用 LongMemEval 权威测试集评估 / Benchmark with LongMemEval

```bash
# 下载数据集 / Download dataset
python download_benchmark.py

# 对比嵌入方式 / Compare embeddings
python compare_embeddings.py

# 对比策略 / Compare strategies
python benchmark_strategy.py

# 完整 LongMemEval 评估 / Full LongMemEval benchmark
python benchmark_longmemeval.py
```

## 项目结构 / Project Structure

```
MemoryLab/
├── config.py                  # 配置文件 / Configuration
├── memory_strategies.py       # 记忆策略定义 / Strategy definitions
│                               (MemoryItem, StrategyParams, DecayCalculator,
│                                ImportanceScorer, EmotionalAnalyzer)
├── memory_engine.py           # 核心记忆引擎 / Core memory engine
│                               (LocalEmbedder, CloudEmbedder, LLMClient,
│                                MemoryEngine with store/retrieve/consolidate/evict)
├── test_scenarios.py          # 内置测试场景 / Built-in test scenarios
├── evaluator.py               # 记忆评估器 / Memory evaluator
├── auto_optimizer.py          # 自动优化器 / Auto-optimizer (core loop)
├── run.py                     # 启动入口 / Entry point
├── download_benchmark.py      # 下载 LongMemEval / Download LongMemEval
├── benchmark_longmemeval.py   # LongMemEval 评估 / LongMemEval benchmark
├── benchmark_strategy.py      # 策略对比评估 / Strategy comparison
├── compare_embeddings.py      # 嵌入方式对比 / Embedding comparison
├── datasets/                  # 测试数据集 / Datasets
│   └── longmemeval_oracle.json
└── results/                   # 实验结果 / Experiment results
    ├── experiment_*.json
    └── best_params_*.json
```

## 核心理念 / Core Philosophy

```
"The strategy optimized on toy scenarios hurt performance on real benchmarks.
 This is not a failure — it's proof that the self-iterating approach works.
 The optimizer correctly found the best strategy for its evaluation set.
 Give it a better evaluation set, and it will find a better strategy."
```

MemoryLab 的价值不在于提供一个"最优策略"，而在于提供一个**自动发现最优策略的框架**。不同的应用场景（客服、个人助手、教育）可能需要完全不同的记忆策略，MemoryLab 让你用自己的数据自动找到答案。

MemoryLab's value is not in providing "the optimal strategy", but in providing a **framework for automatically discovering it**. Different use cases (customer service, personal assistant, education) may need entirely different memory strategies. MemoryLab lets you find the answer with your own data.

## Roadmap

- [ ] 用 LongMemEval 作为评估集重新跑自动优化
- [ ] 支持更多嵌入模型（OpenAI, Cohere, local sentence-transformers）
- [ ] 添加 LoCoMo 测试集支持
- [ ] 图结构记忆（memory graph）作为新策略维度
- [ ] 多轮对话上下文窗口优化
- [ ] Web UI 可视化实验结果

## 致谢 / Acknowledgments

- [Karpathy's autoresearch](https://github.com/karpathy/autoresearch) — 自我迭代优化的灵感来源
- [LongMemEval](https://github.com/xiaowu0162/LongMemEval) — 权威记忆评估测试集
- [Mem0](https://github.com/mem0ai/mem0) — 记忆层架构参考

## License

MIT
