"""
自动优化器 - MemoryLab 的核心
灵感来源：Karpathy 的 autoresearch
循环：生成策略参数 → 运行评估 → 保留最优 → 变异/探索 → 重复
"""
import asyncio
import json
import random
import copy
import time
import os
from typing import Dict, List, Optional
from datetime import datetime
from memory_strategies import StrategyParams
from memory_engine import LLMClient
from evaluator import MemoryEvaluator
from test_scenarios import ScenarioGenerator
from config import (
    LLM_API_BASE, LLM_API_KEY, LLM_MODEL,
    STRATEGY_PARAM_SPACE, EVAL_CONFIG, RESULTS_DIR,
)


class AutoOptimizer:
    """
    自动记忆策略优化器
    
    工作流程：
    1. 初始化一组基线策略参数
    2. 运行评估，得到基线分数
    3. 循环：
       a. 从当前最优参数出发，变异出新参数
       b. 运行评估
       c. 如果新分数 > 最优分数，保留新参数
       d. 记录所有实验结果
    4. 输出最优策略参数和实验报告
    """

    def __init__(self, llm_client: LLMClient = None):
        self.llm = llm_client or LLMClient(LLM_API_BASE, LLM_API_KEY, LLM_MODEL)
        self.evaluator = MemoryEvaluator(self.llm)
        self.best_params: Optional[StrategyParams] = None
        self.best_score: float = 0.0
        self.history: List[Dict] = []
        self.iteration: int = 0

    async def run(self, max_iterations: int = None, verbose: bool = True):
        """运行自动优化循环"""
        max_iter = max_iterations or EVAL_CONFIG["max_iterations"]
        patience = EVAL_CONFIG["patience"]
        threshold = EVAL_CONFIG["improvement_threshold"]
        no_improve_count = 0

        # 生成固定的测试场景（所有迭代用同一个场景，保证公平比较）
        scenario = ScenarioGenerator.generate_scenario(
            num_conversations=EVAL_CONFIG["num_conversations"],
            recall_interval=EVAL_CONFIG["recall_test_interval"],
            num_recall_questions=EVAL_CONFIG["num_recall_questions"],
        )

        print("=" * 70)
        print("  MemoryLab - AI Memory Auto-Optimizer")
        print("  Inspired by Karpathy's autoresearch")
        print("=" * 70)
        print(f"  Test scenario: {scenario['metadata']['total_turns']} conversations, "
              f"{scenario['metadata']['total_recall_questions']} recall tests")
        print(f"  Max iterations: {max_iter}")
        print(f"  Patience: {patience} (stop after {patience} rounds without improvement)")
        print("=" * 70)

        # ── Phase 1: 基线评估 ──
        print("\n[Phase 1] Evaluating baseline strategy...")
        baseline_params = StrategyParams()  # 默认参数
        baseline_scores = await self.evaluator.evaluate(
            baseline_params, scenario, verbose=verbose
        )
        self.best_params = baseline_params
        self.best_score = baseline_scores["total"]
        self._record(0, baseline_params, baseline_scores, "baseline")

        print(f"\n  Baseline score: {self.best_score:.4f}")

        # ── Phase 2: 探索性搜索（先广泛探索几种典型策略）──
        print("\n[Phase 2] Exploring preset strategy archetypes...")
        archetypes = self._generate_archetypes()

        for i, (name, params) in enumerate(archetypes):
            print(f"\n  Testing archetype [{i+1}/{len(archetypes)}]: {name}")
            scores = await self.evaluator.evaluate(params, scenario, verbose=False)
            self._record(self.iteration + 1, params, scores, f"archetype:{name}")
            self.iteration += 1

            if scores["total"] > self.best_score + threshold:
                print(f"  ★ New best! {scores['total']:.4f} (was {self.best_score:.4f})")
                self.best_score = scores["total"]
                self.best_params = params
                no_improve_count = 0
            else:
                print(f"    Score: {scores['total']:.4f} (best: {self.best_score:.4f})")

        # ── Phase 3: 精细优化（从最优参数出发，小步变异）──
        print(f"\n[Phase 3] Fine-tuning from best params (score={self.best_score:.4f})...")

        for i in range(max_iter):
            self.iteration += 1

            # 变异策略
            if no_improve_count >= 3:
                # 连续没提升，做大幅变异
                mutated = self._mutate(self.best_params, mutation_rate=0.5)
                mutation_type = "large_mutation"
            else:
                mutated = self._mutate(self.best_params, mutation_rate=0.2)
                mutation_type = "small_mutation"

            print(f"\n  Iteration {self.iteration} ({mutation_type})...")
            scores = await self.evaluator.evaluate(mutated, scenario, verbose=False)
            self._record(self.iteration, mutated, scores, mutation_type)

            if scores["total"] > self.best_score + threshold:
                improvement = scores["total"] - self.best_score
                print(f"  ★ Improved! {scores['total']:.4f} (+{improvement:.4f})")
                self.best_score = scores["total"]
                self.best_params = mutated
                no_improve_count = 0
            else:
                no_improve_count += 1
                print(f"    Score: {scores['total']:.4f} (best: {self.best_score:.4f}, "
                      f"no improve: {no_improve_count}/{patience})")

            if no_improve_count >= patience:
                print(f"\n  Early stopping: no improvement for {patience} iterations.")
                break

        # ── 输出结果 ──
        self._save_results()
        self._print_final_report()

    def _generate_archetypes(self) -> List[tuple]:
        """生成几种典型的记忆策略原型"""
        return [
            ("aggressive_forgetting", StrategyParams(
                decay_type="exponential",
                decay_half_life_hours=6,
                consolidation_enabled=True,
                consolidation_strategy="merge_summary",
                max_memories=50,
                eviction_policy="lowest_score",
                retrieval_top_k=3,
            )),
            ("elephant_memory", StrategyParams(
                decay_type="none",
                consolidation_enabled=False,
                abstraction_enabled=False,
                max_memories=500,
                eviction_policy="oldest",
                retrieval_top_k=8,
            )),
            ("human_like", StrategyParams(
                decay_type="power_law",
                decay_half_life_hours=72,
                reinforce_on_access=True,
                reinforce_multiplier=2.0,
                repeat_boost=True,
                consolidation_enabled=True,
                consolidation_strategy="merge_summary",
                consolidation_similarity_threshold=0.85,
                abstraction_enabled=True,
                abstraction_min_count=3,
                max_memories=200,
                eviction_policy="lru_with_importance",
                retrieval_top_k=5,
                weight_semantic=0.4,
                weight_recency=0.2,
                weight_importance=0.25,
                weight_access_freq=0.15,
                importance_scorer="hybrid",
                emotional_weight=0.15,
            )),
            ("semantic_focused", StrategyParams(
                decay_type="exponential",
                decay_half_life_hours=168,
                weight_semantic=0.6,
                weight_recency=0.1,
                weight_importance=0.2,
                weight_access_freq=0.1,
                retrieval_top_k=5,
                consolidation_enabled=True,
                consolidation_strategy="merge_summary",
                consolidation_similarity_threshold=0.80,
            )),
            ("importance_first", StrategyParams(
                decay_type="step",
                decay_half_life_hours=24,
                weight_semantic=0.3,
                weight_recency=0.1,
                weight_importance=0.5,
                weight_access_freq=0.1,
                importance_scorer="hybrid",
                emotional_weight=0.2,
                eviction_policy="lowest_score",
                max_memories=100,
            )),
        ]

    def _mutate(self, params: StrategyParams, mutation_rate: float = 0.2) -> StrategyParams:
        """从当前参数变异出新参数"""
        new_params = copy.deepcopy(params)
        param_dict = new_params.to_dict()
        space = STRATEGY_PARAM_SPACE

        for key in param_dict:
            if random.random() > mutation_rate:
                continue  # 这个参数不变异

            if key in space:
                options = space[key]
                if isinstance(options, list):
                    param_dict[key] = random.choice(options)
                elif isinstance(options, dict):
                    # 权重参数，从子选项中选
                    for sub_key, sub_options in options.items():
                        if hasattr(new_params, f"weight_{sub_key.split('_')[-1]}"):
                            # 映射到实际参数名
                            pass
            elif key.startswith("weight_"):
                # 权重参数：小幅随机调整
                current = param_dict[key]
                delta = random.uniform(-0.1, 0.1)
                param_dict[key] = max(0.05, min(0.7, current + delta))

        # 确保权重归一化
        weight_keys = [k for k in param_dict if k.startswith("weight_")]
        if weight_keys:
            total = sum(param_dict[k] for k in weight_keys)
            if total > 0:
                for k in weight_keys:
                    param_dict[k] = param_dict[k] / total

        return StrategyParams.from_dict(param_dict)

    def _record(self, iteration: int, params: StrategyParams,
                scores: Dict, strategy_type: str):
        """记录实验结果"""
        self.history.append({
            "iteration": iteration,
            "strategy_type": strategy_type,
            "total_score": scores["total"],
            "exact_recall": scores["exact_recall"],
            "update_accuracy": scores["update_accuracy"],
            "inference": scores["inference"],
            "noise_filtering": scores["noise_filtering"],
            "params": params.to_dict(),
            "metadata": scores.get("metadata", {}),
            "timestamp": datetime.now().isoformat(),
        })

    def _save_results(self):
        """保存实验结果到文件"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # 保存完整历史
        history_path = os.path.join(RESULTS_DIR, f"experiment_{timestamp}.json")
        with open(history_path, "w", encoding="utf-8") as f:
            json.dump({
                "best_score": self.best_score,
                "best_params": self.best_params.to_dict(),
                "total_iterations": self.iteration,
                "history": self.history,
            }, f, indent=2, ensure_ascii=False)

        # 保存最优参数（方便直接加载使用）
        best_path = os.path.join(RESULTS_DIR, f"best_params_{timestamp}.json")
        with open(best_path, "w", encoding="utf-8") as f:
            json.dump(self.best_params.to_dict(), f, indent=2)

        print(f"\n  Results saved to:")
        print(f"    {history_path}")
        print(f"    {best_path}")

    def _print_final_report(self):
        """打印最终报告"""
        print("\n" + "=" * 70)
        print("  FINAL REPORT")
        print("=" * 70)

        print(f"\n  Best total score: {self.best_score:.4f}")
        print(f"  Total iterations: {self.iteration}")

        print(f"\n  Best strategy parameters:")
        best = self.best_params.to_dict()
        for key, value in best.items():
            print(f"    {key}: {value}")

        # 找出各维度最好的策略
        print(f"\n  Score progression:")
        for record in self.history:
            marker = " ★" if record["total_score"] == self.best_score else ""
            print(f"    [{record['iteration']:3d}] {record['strategy_type']:20s} "
                  f"total={record['total_score']:.4f} "
                  f"recall={record['exact_recall']:.3f} "
                  f"update={record['update_accuracy']:.3f} "
                  f"infer={record['inference']:.3f} "
                  f"noise={record['noise_filtering']:.3f}{marker}")

        print("\n" + "=" * 70)


async def main():
    """入口函数"""
    import sys

    # 检查 API Key
    api_key = LLM_API_KEY
    if api_key == "your-api-key-here":
        print("ERROR: Please set your API key!")
        print("  Option 1: Set environment variable LLM_API_KEY")
        print("  Option 2: Edit config.py and set LLM_API_KEY")
        sys.exit(1)

    print(f"Using LLM: {LLM_MODEL} @ {LLM_API_BASE}")

    llm = LLMClient(LLM_API_BASE, api_key, LLM_MODEL)
    optimizer = AutoOptimizer(llm)

    # 默认运行较少轮次（快速验证）
    max_iter = int(sys.argv[1]) if len(sys.argv) > 1 else 10

    await optimizer.run(max_iterations=max_iter, verbose=True)


if __name__ == "__main__":
    asyncio.run(main())
