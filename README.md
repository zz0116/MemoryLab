# MemoryLab

**AI Memory Auto-Optimizer — Let AI discover the optimal memory management strategy through self-iterating experimentation.**

*Inspired by Karpathy's [autoresearch](https://github.com/karpathy/autoresearch)*

**English** | [中文](README_CN.md)

---

## What is this?

MemoryLab is an automated experimentation framework for exploring and optimizing memory management strategies in AI conversational systems.

Instead of manually tuning parameters, MemoryLab lets AI discover the optimal memory management approach through a self-iterating loop: **parameterized strategies → automated evaluation → keep the best → mutate and explore**.

## Why?

Current AI memory has clear gaps compared to human memory:

- **No forgetting curve** — all information weighted equally, can't distinguish important from trivial
- **No reinforcement** — repeated mentions don't strengthen memories
- **No consolidation** — similar information isn't merged into higher-level understanding
- **No intelligent eviction** — when full, simply delete the oldest

Existing solutions (Mem0, LangChain Memory) offer fixed strategies, but what's the optimal strategy? How should it adapt to different scenarios? Nobody knows. MemoryLab aims to answer this through automated experimentation.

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
└── results/                   # Experiment results (gitignored)
```

## Core Philosophy

> The strategy optimized on toy scenarios hurt performance on real benchmarks.
> This is not a failure — it's proof that the self-iterating approach works.
> The optimizer correctly found the best strategy *for its evaluation set*.
> Give it a better evaluation set, and it will find a better strategy.

MemoryLab's value is not in providing "the optimal strategy", but in providing a **framework for automatically discovering it**. Different use cases (customer service, personal assistant, education) may need entirely different memory strategies — MemoryLab lets you find the answer with your own data.

## Ideas & Future Directions

This project opens up many interesting directions worth exploring:

**Memory Architecture**
- **Memory Graph**: Replace flat memory storage with a graph structure where memories are nodes and relationships are edges. This enables "activation spreading" — retrieving one memory automatically activates related ones, similar to how human associative memory works.
- **Hierarchical Memory**: Implement a working memory / long-term memory split. Recent conversations stay in fast-access working memory; older ones get consolidated into compressed long-term storage. The boundary and compression strategy become new tunable parameters.
- **Episodic vs Semantic Memory**: Separate "what happened" (episodic: "user had a meeting on March 5th") from "what is generally true" (semantic: "user prefers morning meetings"). Different retrieval strategies for each type.

**Optimization Methods**
- **Genetic Algorithms**: Instead of single-point mutation, maintain a population of strategy parameter sets. Crossover the best performers. This explores the parameter space more efficiently than the current hill-climbing approach.
- **Bayesian Optimization**: Use Gaussian processes to model the score landscape and intelligently pick the next parameter set to evaluate, reducing the number of expensive LLM-based evaluations needed.
- **Meta-Learning**: Train a small model to predict which strategy parameters work best for a given conversation pattern, enabling real-time strategy adaptation.

**Evaluation**
- **User Simulation**: Generate diverse synthetic user personas (a forgetful student, a detail-oriented PM, a casual chatter) and test whether the optimal strategy differs per persona type.
- **Adversarial Testing**: Deliberately inject contradictory information, test with very long time gaps, or flood with noise to stress-test memory robustness.
- **Real Conversation Data**: Partner with chatbot platforms to evaluate on anonymized real conversation logs instead of synthetic benchmarks.

**Applications**
- **Per-User Adaptive Memory**: In production, run a lightweight version of the optimizer per user, letting the memory strategy adapt to each individual's communication patterns over time.
- **Domain-Specific Memory Profiles**: Pre-optimize strategy profiles for common domains (medical Q&A, coding assistant, language tutor) and publish them as shareable presets.
- **Memory-Aware Prompting**: Use the memory engine's confidence scores to dynamically adjust how much context gets injected into the LLM prompt — less confident memories get hedging language ("you might have mentioned...").

## Roadmap

- [ ] Run full auto-optimization with LongMemEval as the evaluation set
- [ ] Support more embedding providers (OpenAI, Cohere, local sentence-transformers)
- [ ] Add LoCoMo benchmark support
- [ ] Memory graph as a new strategy dimension
- [ ] Multi-turn context window optimization
- [ ] Web UI for experiment visualization
- [ ] Genetic algorithm optimizer variant
- [ ] Per-user adaptive memory in production settings

## Acknowledgments

- [Karpathy's autoresearch](https://github.com/karpathy/autoresearch) — inspiration for self-iterating optimization
- [LongMemEval](https://github.com/xiaowu0162/LongMemEval) — authoritative memory evaluation benchmark
- [Mem0](https://github.com/mem0ai/mem0) — memory layer architecture reference

## License

MIT
