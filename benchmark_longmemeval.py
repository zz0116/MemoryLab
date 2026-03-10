"""
用 LongMemEval 权威测试集对比 TF-IDF vs 混元语义嵌入
从500题中抽取20题（覆盖所有题型），跑完约3-5分钟
"""
import asyncio
import json
import os
import sys
import time
import random

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import LLM_API_BASE, LLM_API_KEY, LLM_MODEL
from memory_engine import LLMClient, MemoryEngine, cosine_similarity
from memory_strategies import StrategyParams


async def run_benchmark(embedding_mode: str, questions: list, verbose: bool = True):
    """
    用 LongMemEval 数据跑记忆评估
    流程：
    1. 遍历每个问题的对话历史，提取 user 消息作为记忆
    2. 用记忆引擎存储
    3. 用问题检索，基于检索结果回答
    4. 用 LLM 评分
    """
    llm = LLMClient(LLM_API_BASE, LLM_API_KEY, LLM_MODEL, embedding_mode=embedding_mode)
    params = StrategyParams(
        consolidation_enabled=False,
        abstraction_enabled=False,
        decay_type="none",
        retrieval_top_k=5,
        importance_scorer="keyword",
    )

    results = {}
    total_correct = 0
    total_questions = 0
    type_scores = {}

    for qi, q in enumerate(questions):
        engine = MemoryEngine(params, llm)
        qtype = q["question_type"]
        question = q["question"]
        expected = q["answer"]
        conversations = q.get("conversations", [])

        # 1. 存储对话中的 user 消息作为记忆
        base_time = time.time()
        for ci, conv in enumerate(conversations):
            if conv["role"] == "user":
                content = conv["content"]
                # 只存有实质内容的消息（跳过太短的）
                if len(content) > 20:
                    sim_time = base_time + ci * 300  # 每条间隔5分钟
                    await engine.add_memory(content, simulated_time=sim_time)

        # 2. 检索
        test_time = base_time + len(conversations) * 300 + 3600
        retrieved = await engine.retrieve(question, simulated_time=test_time)

        # 3. 用 LLM 回答
        if retrieved:
            context = "\n".join([f"- {mem.content[:200]}" for mem, _ in retrieved[:5]])
            try:
                answer = await llm.chat(
                    messages=[{"role": "user", "content":
                        f"Based ONLY on these conversation memories, answer the question concisely.\n\n"
                        f"Memories:\n{context}\n\n"
                        f"Q: {question}\nA:"}],
                    temperature=0.1, max_tokens=100)
            except Exception as e:
                answer = f"Error: {e}"
        else:
            answer = "I don't know."

        # 4. 评分
        try:
            score_resp = await llm.chat(
                messages=[{"role": "user", "content":
                    f"Does the actual answer contain the key information from the expected answer? "
                    f"Score 0.0 (wrong) to 1.0 (correct).\n\n"
                    f"Question: {question}\n"
                    f"Expected answer: {expected}\n"
                    f"Actual answer: {answer}\n\n"
                    f"Score (number only):"}],
                temperature=0.1, max_tokens=10)
            score = float(score_resp.strip())
            score = max(0.0, min(1.0, score))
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

        if verbose:
            mark = "✓" if score >= 0.7 else "✗"
            print(f"  {mark} [{qi+1:2d}/{len(questions)}] [{qtype:25s}] score={score:.1f}")
            if score < 0.7:
                print(f"      Q: {question[:80]}")
                print(f"      Expected: {expected[:80]}")
                print(f"      Got: {answer[:80]}")

    await llm.close()

    # 汇总
    overall_score = sum(
        sum(ts["scores"]) / len(ts["scores"])
        for ts in type_scores.values()
    ) / len(type_scores) if type_scores else 0

    return {
        "overall_score": overall_score,
        "accuracy": total_correct / total_questions if total_questions else 0,
        "correct": total_correct,
        "total": total_questions,
        "type_scores": {
            k: {
                "avg_score": sum(v["scores"]) / len(v["scores"]),
                "accuracy": v["correct"] / v["total"],
                "correct": v["correct"],
                "total": v["total"],
            }
            for k, v in type_scores.items()
        },
    }


async def main():
    # 加载数据集
    dataset_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "datasets", "longmemeval_memorylab.json"
    )
    if not os.path.exists(dataset_path):
        print(f"Dataset not found: {dataset_path}")
        print("Run download_benchmark.py first!")
        sys.exit(1)

    with open(dataset_path, "r", encoding="utf-8") as f:
        all_questions = json.load(f)

    # 按题型分层抽样20题
    by_type = {}
    for q in all_questions:
        qt = q["question_type"]
        if qt not in by_type:
            by_type[qt] = []
        by_type[qt].append(q)

    random.seed(42)
    selected = []
    per_type = max(2, 20 // len(by_type))
    for qt, qs in by_type.items():
        selected.extend(random.sample(qs, min(per_type, len(qs))))
    selected = selected[:20]

    print(f"Selected {len(selected)} questions from LongMemEval:")
    for qt in by_type:
        count = sum(1 for q in selected if q["question_type"] == qt)
        print(f"  {qt}: {count}")

    # ── Test 1: TF-IDF ──
    print(f"\n{'='*60}")
    print(f"  [Test 1] TF-IDF Embedding")
    print(f"{'='*60}")
    t1_start = time.time()
    r1 = await run_benchmark("local", selected, verbose=True)
    t1_time = time.time() - t1_start

    # ── Test 2: Hunyuan ──
    print(f"\n{'='*60}")
    print(f"  [Test 2] Hunyuan Semantic Embedding")
    print(f"{'='*60}")
    t2_start = time.time()
    r2 = await run_benchmark("cloud", selected, verbose=True)
    t2_time = time.time() - t2_start

    # ── 对比 ──
    print(f"\n\n{'='*70}")
    print(f"  LongMemEval Benchmark Results (n={len(selected)})")
    print(f"{'='*70}")
    print(f"\n  {'':30s}  {'TF-IDF':>10s}  {'Hunyuan':>10s}  {'Diff':>10s}")
    print(f"  {'-'*62}")
    print(f"  {'Overall Score':30s}  {r1['overall_score']:>10.3f}  {r2['overall_score']:>10.3f}  "
          f"{'↑' if r2['overall_score'] > r1['overall_score'] else '↓'}"
          f"{abs(r2['overall_score'] - r1['overall_score']):.3f}")
    print(f"  {'Accuracy':30s}  {r1['accuracy']:>9.1%}  {r2['accuracy']:>9.1%}  "
          f"{'↑' if r2['accuracy'] > r1['accuracy'] else '↓'}"
          f"{abs(r2['accuracy'] - r1['accuracy']):.1%}")
    print(f"  {'Time (seconds)':30s}  {t1_time:>10.1f}  {t2_time:>10.1f}")

    print(f"\n  By question type:")
    all_types = set(list(r1["type_scores"].keys()) + list(r2["type_scores"].keys()))
    for qt in sorted(all_types):
        s1 = r1["type_scores"].get(qt, {}).get("avg_score", 0)
        s2 = r2["type_scores"].get(qt, {}).get("avg_score", 0)
        a1 = r1["type_scores"].get(qt, {}).get("accuracy", 0)
        a2 = r2["type_scores"].get(qt, {}).get("accuracy", 0)
        arrow = "↑" if s2 > s1 else ("↓" if s2 < s1 else "=")
        print(f"    {qt:28s}  {s1:.3f}({a1:.0%})  {s2:.3f}({a2:.0%})  {arrow}{abs(s2-s1):.3f}")

    print(f"{'='*70}")

    # 保存结果
    result_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "results", "longmemeval_comparison.json"
    )
    with open(result_path, "w", encoding="utf-8") as f:
        json.dump({"tfidf": r1, "hunyuan": r2, "num_questions": len(selected)},
                  f, indent=2, ensure_ascii=False)
    print(f"\n  Results saved: {result_path}")


if __name__ == "__main__":
    asyncio.run(main())
