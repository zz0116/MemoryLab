"""快速对比：TF-IDF vs 混元语义嵌入，输出到文件"""
import asyncio, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import LLM_API_BASE, LLM_API_KEY, LLM_MODEL
from memory_engine import LLMClient
from memory_strategies import StrategyParams
from evaluator import MemoryEvaluator
from test_scenarios import ScenarioGenerator

async def main():
    scenario = ScenarioGenerator.generate_scenario(num_conversations=30, num_recall_questions=12)

    params = StrategyParams(
        consolidation_enabled=False,
        abstraction_enabled=False,
        decay_type="none",
        retrieval_top_k=5,
        importance_scorer="keyword",
    )

    # Test 1: TF-IDF
    print("[Test 1] TF-IDF...")
    llm1 = LLMClient(LLM_API_BASE, LLM_API_KEY, LLM_MODEL, embedding_mode="local")
    e1 = MemoryEvaluator(llm1)
    s1 = await e1.evaluate(params, scenario, verbose=False)
    await llm1.close()
    print(f"  TF-IDF total={s1['total']:.3f} recall={s1['exact_recall']:.3f} "
          f"update={s1['update_accuracy']:.3f} infer={s1['inference']:.3f} noise={s1['noise_filtering']:.3f}")

    # Test 2: Hunyuan
    print("[Test 2] Hunyuan Embedding...")
    llm2 = LLMClient(LLM_API_BASE, LLM_API_KEY, LLM_MODEL, embedding_mode="cloud")
    e2 = MemoryEvaluator(llm2)
    s2 = await e2.evaluate(params, scenario, verbose=False)
    await llm2.close()
    print(f"  Hunyuan total={s2['total']:.3f} recall={s2['exact_recall']:.3f} "
          f"update={s2['update_accuracy']:.3f} infer={s2['inference']:.3f} noise={s2['noise_filtering']:.3f}")

    # 对比
    print("\n" + "=" * 60)
    print(f"{'指标':<22s}  {'TF-IDF':>8s}  {'Hunyuan':>8s}  {'差值':>8s}")
    print("-" * 60)
    for key in ["exact_recall", "update_accuracy", "inference", "noise_filtering", "total"]:
        t, c = s1.get(key, 0), s2.get(key, 0)
        diff = c - t
        arrow = "↑" if diff > 0 else ("↓" if diff < 0 else "=")
        print(f"  {key:<20s}  {t:>7.3f}   {c:>7.3f}   {arrow}{abs(diff):.3f}")
    print("=" * 60)

asyncio.run(main())
