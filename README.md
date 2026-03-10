# MemoryLab

**AI Memory Auto-Optimizer — Let AI discover the optimal memory management strategy through self-iterating experimentation.**

*Inspired by Karpathy's [autoresearch](https://github.com/karpathy/autoresearch)*

[中文文档](#中文文档)

---

## What is this?

MemoryLab is an automated experimentation framework for exploring and optimizing memory management strategies in AI conversational systems.

Instead of manually tuning parameters, MemoryLab lets AI discover the optimal memory management approach through a self-iterating loop: **parameterized strategies → automated evaluation → keep the best → mutate and explore**.

## Why?

Current AI memory has clear gaps compared to human memory:

- **No forgetting curve** — all information weighted equally
- **No reinforcement** — repeated mentions don't strengthen memories
- **No consolidation** — similar information isn't merged into higher-level understanding
- **No intelligent eviction** — when full, simply delete the oldest

Existing solutions (Mem0, LangChain Memory) offer fixed strategies, but what's the optimal strategy? How should it adapt to different scenarios? MemoryLab aims to answer this through automated experimentation.

## Architecture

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

## Tunable Parameter Space

MemoryLab decomposes memory management into **20+ tunable parameters**. The auto-optimizer searches for the best combination:

| Category | Parameters | Options |
|----------|-----------|---------|
| **Forgetting Curve** | `decay_type` | `exponential`, `power_law`, `step`, `none` |
| | `decay_half_life_hours` | 1, 6, 24, 72, 168, 720 |
| **Reinforcement** | `reinforce_on_access` | true / false |
| | `reinforce_multiplier` | 1.2, 1.5, 2.0, 3.0 |
| | `repeat_boost` | true / false |
| **Consolidation** | `consolidation_enabled` | true / false |
| | `consolidation_strategy` | `merge_latest`, `merge_summary`, `keep_both` |
| | `similarity_threshold` | 0.75, 0.80, 0.85, 0.90 |
| **Abstraction** | `abstraction_enabled` | true / false |
| | `abstraction_min_count` | 3, 5, 7 |
| **Retrieval Weights** | `weight_semantic` | 0.0 – 1.0 |
| | `weight_recency` | 0.0 – 1.0 |
| | `weight_importance` | 0.0 – 1.0 |
| | `weight_access_freq` | 0.0 – 1.0 |
| **Eviction** | `eviction_policy` | `lowest_score`, `oldest`, `least_accessed`, `lru_with_importance` |
| **Capacity** | `max_memories` | 50, 100, 200, 500 |

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure API Key

Edit `config.py` or set environment variables. Any OpenAI-compatible API works:

```bash
export LLM_API_BASE="https://api.openai.com/v1"
export LLM_API_KEY="sk-..."
export LLM_MODEL="gpt-4o-mini"
```

### 3. Preview Test Scenario

```bash
python run.py --show-scenario
```

### 4. Run Single Evaluation

```bash
python run.py --test-only
```

### 5. Run Auto-Optimization

```bash
python run.py --iterations 10
```

### 6. Benchmark with LongMemEval

```bash
python download_benchmark.py        # Download dataset
python benchmark_longmemeval.py     # Compare embeddings
python benchmark_strategy.py        # Compare strategies
```

## Project Structure

```
MemoryLab/
├── config.py                  # Configuration
├── memory_strategies.py       # Strategy definitions (MemoryItem, StrategyParams,
│                                DecayCalculator, ImportanceScorer, EmotionalAnalyzer)
├── memory_engine.py           # Core engine (LocalEmbedder, CloudEmbedder, LLMClient,
│                                MemoryEngine with store/retrieve/consolidate/evict)
├── test_scenarios.py          # Built-in test scenario generator
├── evaluator.py               # Memory evaluator (scoring)
├── auto_optimizer.py          # Auto-optimizer (core self-iterating loop)
├── run.py                     # CLI entry point
├── download_benchmark.py      # Download LongMemEval dataset
├── benchmark_longmemeval.py   # LongMemEval embedding comparison
├── benchmark_strategy.py      # Strategy comparison benchmark
├── compare_embeddings.py      # Quick embedding comparison (built-in scenarios)
├── datasets/                  # Downloaded datasets (gitignored)
└── results/                   # Experiment results
```

## Core Philosophy

> The strategy optimized on toy scenarios hurt performance on real benchmarks.
> This is not a failure — it's proof that the self-iterating approach works.
> The optimizer correctly found the best strategy *for its evaluation set*.
> Give it a better evaluation set, and it will find a better strategy.

MemoryLab's value is not in providing "the optimal strategy", but in providing a **framework for automatically discovering it**. Different use cases (customer service, personal assistant, education) may need entirely different memory strategies — MemoryLab lets you find the answer with your own data.

## Roadmap

- [ ] Run full auto-optimization with LongMemEval as the evaluation set
- [ ] Support more embedding providers (OpenAI, Cohere, local sentence-transformers)
- [ ] Add LoCoMo benchmark support
- [ ] Memory graph as a new strategy dimension
- [ ] Multi-turn context window optimization
- [ ] Web UI for experiment visualization

## Acknowledgments

- [Karpathy's autoresearch](https://github.com/karpathy/autoresearch) — inspiration for self-iterating optimization
- [LongMemEval](https://github.com/xiaowu0162/LongMemEval) — authoritative memory evaluation benchmark
- [Mem0](https://github.com/mem0ai/mem0) — memory layer architecture reference

## License

MIT

---

# 中文文档

**AI 记忆自动优化实验室 — 让 AI 自己找到最佳记忆策略**

*灵感来源：Karpathy 的 [autoresearch](https://github.com/karpathy/autoresearch) — 自我迭代优化*

## 这是什么？

MemoryLab 是一个自动化实验框架，用于探索和优化 AI 对话系统的记忆管理策略。

核心思路：不是人类手动调参，而是让 AI 通过**"参数化策略 → 自动评估 → 保留最优 → 变异探索"**的闭环，自动发现最优的记忆管理方式。

## 为什么做这个？

当前 AI 的记忆能力和人类相比还有明显差距：

- **没有遗忘曲线** — 所有信息权重相同，无法区分重要和琐碎
- **没有记忆强化** — 反复提及的信息不会被加强
- **没有记忆合并** — 相似信息不会被整合为更高层的认知
- **没有智能淘汰** — 容量满了只能简单地删最旧的

现有方案（Mem0、LangChain Memory）提供了固定策略，但**最优策略是什么？不同场景下策略应该如何调整？** MemoryLab 的目标就是用自动化实验来回答这个问题。

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 配置 API Key

编辑 `config.py` 或设置环境变量，支持任何 OpenAI 兼容 API：

```bash
export LLM_API_BASE="https://api.openai.com/v1"
export LLM_API_KEY="sk-..."
export LLM_MODEL="gpt-4o-mini"
```

### 3. 查看测试场景

```bash
python run.py --show-scenario
```

### 4. 运行单次评估

```bash
python run.py --test-only
```

### 5. 运行自动优化

```bash
python run.py --iterations 10
```

### 6. 使用 LongMemEval 权威测试集

```bash
python download_benchmark.py        # 下载数据集
python benchmark_longmemeval.py     # 对比嵌入方式
python benchmark_strategy.py        # 对比记忆策略
```

## 核心理念

> 在简单场景上优化出的策略，放到权威测试集上反而变差了。
> 这不是失败 — 这恰恰证明了自我迭代方法是有效的。
> 优化器正确地找到了「对当前评估集」最优的策略。
> 给它更好的评估集，它就能找到更好的策略。

MemoryLab 的价值不在于提供一个"最优策略"，而在于提供一个**自动发现最优策略的框架**。不同的应用场景（客服、个人助手、教育）可能需要完全不同的记忆策略，MemoryLab 让你用自己的数据自动找到答案。

## 致谢

- [Karpathy's autoresearch](https://github.com/karpathy/autoresearch) — 自我迭代优化的灵感来源
- [LongMemEval](https://github.com/xiaowu0162/LongMemEval) — 权威记忆评估测试集
- [Mem0](https://github.com/mem0ai/mem0) — 记忆层架构参考
