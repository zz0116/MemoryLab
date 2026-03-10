"""
验证记忆优化策略的价值
同样使用混元语义嵌入，对比：
  A) 裸嵌入（所有策略关闭）
  B) 默认策略（合并+抽象+衰减+强化 全开）
  C) 第一轮自动优化出的最优策略
用 LongMemEval 权威测试集评估
"""
import asyncio
import json
import os
import sys
import time
import random

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import LLM_API_BASE, LLM_API_KEY, LLM_MODEL
from memory_engine import LLMClient, MemoryEngine
from memory_strategies import StrategyParams


async def run_with_strategy(name: str, params: StrategyParams, questions: list):
    """用指定策略跑 LongMemEval"""
    llm = LLMClient(LLM_API_BASE, LLM_API_KEY, LLM_MODEL, embedding_mode="cloud")

    total_correct = 0
    total_questions = 0
    type_scores = {}

    for qi, q in enumerate(questions):
        engine = MemoryEngine(params, llm)
        qtype = q["question_type"]
        question = q["question"]
        expected = q["answer"]
        conversations = q.get("conversations", [])

        # 存储记忆
        base_time = time.time()
        for ci, conv in enumerate(conversations):
            if conv["role"] == "user" and len(conv["content"]) > 20:
                sim_time = base_time + ci * 300
                await engine.add_memory(conv["content"], simulated_time=sim_time)

        # 检索
        test_time = base_time + len(conversations) * 300 + 3600
        retrieved = await engine.retrieve(question, simulated_time=test_time)

        # 回答
        if retrieved:
            context = "\n".join([f"- {mem.content[:200]}" for mem, _ in retrieved[:5]])
            try:
                answer = await llm.chat(
                    messages=[{"role": "user", "content":
                        f"Based ONLY on these conversation memories, answer concisely.\n\n"
                        f"Memories:\n{context}\n\nQ: {question}\nA:"}],
                    temperature=0.1, max_tokens=100)
            except Exception as e:
                answer = f"Error: {e}"
        else:
            answer = "I don't know."

        # 评分
        try:
            score_resp = await llm.chat(
                messages=[{"role": "user", "content":
                    f"Does the actual answer contain the key info from expected? "
                    f"Score 0.0-1.0.\n"
                    f"Q: {question}\nExpected: {expected}\nActual: {answer}\n"
                    f"Score (number only):"}],
                temperature=0.1, max_tokens=10)
            score = max(0.0, min(1.0, float(score_resp.strip())))
        except Exception:
            score = 0.0

        total_questions += 1
        if score >= 0.7:
            total_correct += 1

        if qtype not in type_scores:
            type_scores[qtype] = {"scores": [], "correct": 0, "total": 0}
        type_scores[qtype]["scores"].append(score)
        type_scores[qtype]["total"] += 1
        if score >= 0.7:
            type_scores[qtype]["correct"] += 1

        mark = "✓" if score >= 0.7 else "✗"
        stats = engine.get_stats()
        print(f"  {mark} [{qi+1:2d}] [{qtype:25s}] score={score:.1f} "
              f"mem={stats['total']} consol={stats.get('consolidations',0)} "
              f"abstract={stats.get('abstractions',0)}")

    await llm.close()

    accuracy = total_correct / total_questions if total_questions else 0
    avg_score = sum(
        sum(ts["scores"]) / len(ts["scores"])
        for ts in type_scores.values()
    ) / len(type_scores) if type_scores else 0

    return {
        "name": name,
        "accuracy": accuracy,
        "avg_score": avg_score,
        "correct": total_correct,
        "total": total_questions,
        "type_scores": {
            k: {"avg": sum(v["scores"])/len(v["scores"]),
                "acc": v["correct"]/v["total"],
                "n": v["total"]}
            for k, v in type_scores.items()
        },
    }


async def main():
    # 加载数据
    dataset_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "datasets", "longmemeval_memorylab.json")
    with open(dataset_path, "r", encoding="utf-8") as f:
        all_questions = json.load(f)

    # 分层抽样18题
    by_type = {}
    for q in all_questions:
        qt = q["question_type"]
        if qt not in by_type:
            by_type[qt] = []
        by_type[qt].append(q)

    random.seed(42)
    selected = []
    for qt, qs in by_type.items():
        selected.extend(random.sample(qs, min(3, len(qs))))
    selected = selected[:18]

    print(f"LongMemEval: {len(selected)} questions, {len(by_type)} types")

    # ── Strategy A: 裸嵌入（所有策略关闭）──
    strategy_a = StrategyParams(
        consolidation_enabled=False,
        abstraction_enabled=False,
        decay_type="none",
        reinforce_on_access=False,
        repeat_boost=False,
        retrieval_top_k=5,
        importance_scorer="keyword",
        weight_semantic=1.0,  # 纯语义
        weight_recency=0.0,
        weight_importance=0.0,
        weight_access_freq=0.0,
    )

    # ── Strategy B: 默认策略（全开）──
    strategy_b = StrategyParams()  # 默认值

    # ── Strategy C: 第一轮优化出的最优策略 ──
    best_params_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "results", "best_params_20260309_215556.json")
    if os.path.exists(best_params_path):
        with open(best_params_path, "r") as f:
            best_dict = json.load(f)
        strategy_c = StrategyParams.from_dict(best_dict)
    else:
        # 手动填入之前跑出的最优参数
        strategy_c = StrategyParams(
            decay_type="power_law",
            decay_half_life_hours=72,
            reinforce_on_access=True,
            reinforce_multiplier=2.0,
            repeat_boost=True,
            consolidation_enabled=True,
            consolidation_similarity_threshold=0.85,
            consolidation_strategy="merge_summary",
            abstraction_enabled=True,
            abstraction_min_count=3,
            max_memories=200,
            eviction_policy="lru_with_importance",
            retrieval_top_k=5,
            weight_semantic=0.4,
            weight_recency=0.2,
            weight_importance=0.25,
            weight_access_freq=0.15,
            importance_scorer="keyword",
            emotional_weight=0.15,
        )

    strategies = [
        ("A: 裸嵌入 (no strategy)", strategy_a),
        ("B: 默认策略 (all on)", strategy_b),
        ("C: 优化后策略 (best)", strategy_c),
    ]

    results = []
    for name, params in strategies:
        print(f"\n{'='*60}")
        print(f"  {name}")
        print(f"  consol={params.consolidation_enabled} abstract={params.abstraction_enabled} "
              f"decay={params.decay_type} reinforce={params.reinforce_on_access}")
        print(f"  weights: sem={params.weight_semantic:.2f} rec={params.weight_recency:.2f} "
              f"imp={params.weight_importance:.2f} freq={params.weight_access_freq:.2f}")
        print(f"{'='*60}")
        r = await run_with_strategy(name, params, selected)
        results.append(r)

    # ── 最终对比 ──
    print(f"\n\n{'='*70}")
    print(f"  STRATEGY COMPARISON (LongMemEval, n={len(selected)})")
    print(f"{'='*70}")
    print(f"\n  {'Strategy':35s}  {'Score':>8s}  {'Accuracy':>10s}  {'Correct':>8s}")
    print(f"  {'-'*65}")
    for r in results:
        print(f"  {r['name']:35s}  {r['avg_score']:>8.3f}  {r['accuracy']:>9.1%}  "
              f"{r['correct']:>4d}/{r['total']}")

    # 按题型对比
    all_types = sorted(set(t for r in results for t in r["type_scores"]))
    print(f"\n  By question type:")
    print(f"  {'Type':28s}", end="")
    for r in results:
        label = r["name"].split(":")[0]
        print(f"  {label:>12s}", end="")
    print()
    print(f"  {'-'*70}")
    for qt in all_types:
        print(f"  {qt:28s}", end="")
        for r in results:
            ts = r["type_scores"].get(qt, {})
            acc = ts.get("acc", 0)
            print(f"  {acc:>11.0%}", end="")
        print()

    print(f"\n{'='*70}")

    # 保存
    save_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "results", "strategy_comparison.json")
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"  Saved: {save_path}")


if __name__ == "__main__":
    asyncio.run(main())
