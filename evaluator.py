"""
记忆评估器 - 自动评估记忆策略效果
优化版：直接用场景预设记忆，减少LLM调用
"""
import asyncio
import time
from typing import Dict, List
from memory_engine import MemoryEngine, LLMClient
from memory_strategies import StrategyParams
from test_scenarios import ScenarioGenerator


class MemoryEvaluator:

    def __init__(self, llm_client: LLMClient):
        self.llm = llm_client
        self.api_call_count = 0

    async def evaluate(self, params: StrategyParams,
                       scenario: Dict = None,
                       verbose: bool = False) -> Dict:
        if scenario is None:
            scenario = ScenarioGenerator.generate_scenario()

        engine = MemoryEngine(params, self.llm)
        self.api_call_count = 0
        conversations = scenario["conversations"]
        recall_tests = scenario["recall_tests"]

        if verbose:
            print(f"\n{'='*60}")
            print(f"  decay={params.decay_type}(h={params.decay_half_life_hours}) "
                  f"consol={params.consolidation_enabled}({params.consolidation_strategy}) "
                  f"abstract={params.abstraction_enabled} top_k={params.retrieval_top_k} "
                  f"evict={params.eviction_policy}")
            print(f"{'='*60}")

        # 模拟对话：直接用场景预设的 expected_memories（不调LLM提取）
        for i, turn in enumerate(conversations):
            if turn.expected_memories:
                for mem in turn.expected_memories:
                    await engine.add_memory(mem, simulated_time=turn.simulated_time)
            if verbose and (i + 1) % 10 == 0:
                print(f"  Turn {i+1}/{len(conversations)}: {engine.get_stats()['total']} memories")

        # 回忆测试
        if verbose:
            print(f"  Running {len(recall_tests)} recall tests...")

        test_time = conversations[-1].simulated_time + 3600
        results = {"exact_recall": [], "update_accuracy": [], "inference": [], "noise_ratio": []}

        for test in recall_tests:
            question = test["question"]
            expected = test["answer"]
            ttype = test["type"]

            retrieved = await engine.retrieve(question, simulated_time=test_time)

            if retrieved:
                context = "\n".join([f"- {mem.content}" for mem, _ in retrieved])
                try:
                    self.api_call_count += 1
                    answer = await self.llm.chat(
                        messages=[{"role": "user", "content":
                            f"Based ONLY on these memories, answer concisely. "
                            f"If unknown, say 'I don't know'.\n\n"
                            f"Memories:\n{context}\n\nQ: {question}\nA:"}],
                        temperature=0.1, max_tokens=80)
                except Exception as e:
                    answer = f"Error: {e}"
                    if verbose:
                        print(f"    LLM Error: {e}")
            else:
                answer = "I don't know."

            # 评分：关键词匹配（快速）
            score = self._quick_score(expected, answer)
            # 不确定时用LLM精评
            if 0.3 < score < 0.7:
                score = await self._llm_score(question, expected, answer)

            if ttype == "update":
                results["update_accuracy"].append(score)
            elif ttype == "inference":
                results["inference"].append(score)
            else:
                results["exact_recall"].append(score)

            # 噪音（纯关键词）
            if retrieved:
                q_words = set(question.lower().split())
                rel = sum(1 for mem, _ in retrieved
                          if len(q_words & set(mem.content.lower().split())) >= 1)
                results["noise_ratio"].append(1.0 - rel / len(retrieved))

            if verbose:
                mark = "✓" if score >= 0.7 else "✗"
                print(f"  {mark} [{ttype:10s}] {question}")
                if score < 0.7:
                    print(f"      Expected: {expected}")
                    print(f"      Got: {answer[:120]}")

        def avg(lst): return sum(lst) / len(lst) if lst else 0.0

        scores = {
            "exact_recall": avg(results["exact_recall"]),
            "update_accuracy": avg(results["update_accuracy"]),
            "inference": avg(results["inference"]),
            "noise_filtering": 1.0 - avg(results["noise_ratio"]),
        }
        weights = {"exact_recall": 0.35, "update_accuracy": 0.25,
                   "inference": 0.20, "noise_filtering": 0.20}
        scores["total"] = sum(scores[k] * weights[k] for k in weights)
        scores["metadata"] = {
            "memory_count": engine.get_stats()["total"],
            "api_calls": self.api_call_count,
            "params": params.to_dict(),
        }

        if verbose:
            print(f"\n  TOTAL={scores['total']:.3f} | recall={scores['exact_recall']:.3f} "
                  f"update={scores['update_accuracy']:.3f} infer={scores['inference']:.3f} "
                  f"noise={scores['noise_filtering']:.3f}")

        return scores

    def _quick_score(self, expected: str, actual: str) -> float:
        """关键词匹配快速评分"""
        exp_words = set(expected.lower().split())
        act_lower = actual.lower()
        stop = {"the", "a", "an", "is", "are", "was", "were", "user", "user's",
                "has", "in", "at", "to", "of", "and", "for"}
        key_words = exp_words - stop
        if not key_words:
            return 0.5
        matches = sum(1 for w in key_words if w in act_lower)
        return matches / len(key_words)

    async def _llm_score(self, question: str, expected: str, actual: str) -> float:
        self.api_call_count += 1
        try:
            resp = await self.llm.chat(
                messages=[{"role": "user", "content":
                    f"Score 0.0-1.0 how well actual matches expected.\n"
                    f"Q: {question}\nExpected: {expected}\nActual: {actual}\n"
                    f"Score (number only):"}],
                temperature=0.1, max_tokens=10)
            return max(0.0, min(1.0, float(resp.strip())))
        except Exception:
            return 0.0
