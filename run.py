"""
MemoryLab 启动入口
用法：
  python run.py                    # 默认运行10轮优化
  python run.py --iterations 30    # 运行30轮优化
  python run.py --test-only        # 只运行测试场景验证
  python run.py --show-scenario    # 查看测试场景内容
"""
import asyncio
import argparse
import sys
import os

# 确保可以导入同目录模块
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import LLM_API_BASE, LLM_API_KEY, LLM_MODEL
from memory_engine import LLMClient
from memory_strategies import StrategyParams
from evaluator import MemoryEvaluator
from test_scenarios import ScenarioGenerator
from auto_optimizer import AutoOptimizer


async def run_optimizer(iterations: int, verbose: bool):
    """运行自动优化"""
    llm = LLMClient(LLM_API_BASE, LLM_API_KEY, LLM_MODEL)
    optimizer = AutoOptimizer(llm)
    await optimizer.run(max_iterations=iterations, verbose=verbose)


async def run_test_only(verbose: bool):
    """只运行一次评估（用默认参数）"""
    llm = LLMClient(LLM_API_BASE, LLM_API_KEY, LLM_MODEL)
    evaluator = MemoryEvaluator(llm)
    params = StrategyParams()
    scenario = ScenarioGenerator.generate_scenario(num_conversations=15, num_recall_questions=8)
    scores = await evaluator.evaluate(params, scenario, verbose=verbose)
    print(f"\nFinal score: {scores['total']:.4f}")
    return scores


def show_scenario():
    """展示测试场景内容"""
    scenario = ScenarioGenerator.generate_scenario()
    print(f"Test Scenario Overview:")
    print(f"  Total conversations: {len(scenario['conversations'])}")
    print(f"  Total recall questions: {len(scenario['recall_tests'])}")
    print(f"  Time span: {scenario['metadata']['time_span_hours']:.1f} hours")

    print(f"\nConversations:")
    for i, turn in enumerate(scenario['conversations']):
        has_memory = "📌" if turn.expected_memories else "💬"
        print(f"  [{i+1:2d}] {has_memory} {turn.user_message[:80]}")

    print(f"\nRecall Questions:")
    for i, q in enumerate(scenario['recall_tests']):
        print(f"  [{i+1:2d}] [{q['type']:10s}] {q['question']}")
        print(f"       Answer: {q['answer']}")


def main():
    parser = argparse.ArgumentParser(description="MemoryLab - AI Memory Auto-Optimizer")
    parser.add_argument("--iterations", type=int, default=10, help="Max optimization iterations")
    parser.add_argument("--test-only", action="store_true", help="Run single evaluation only")
    parser.add_argument("--show-scenario", action="store_true", help="Show test scenario")
    parser.add_argument("--quiet", action="store_true", help="Less verbose output")
    args = parser.parse_args()

    if args.show_scenario:
        show_scenario()
        return

    # 检查 API Key
    if LLM_API_KEY == "your-api-key-here":
        print("=" * 50)
        print("  请先配置 API Key!")
        print("=" * 50)
        print()
        print("方式一：设置环境变量")
        print("  Windows:  set LLM_API_KEY=your-key-here")
        print("  Mac/Linux: export LLM_API_KEY=your-key-here")
        print()
        print("方式二：编辑 config.py 文件")
        print(f"  文件位置: {os.path.join(os.path.dirname(__file__), 'config.py')}")
        print()
        print("支持任何 OpenAI 兼容的 API（OpenAI, StepFun, DeepSeek 等）")
        sys.exit(1)

    verbose = not args.quiet

    if args.test_only:
        asyncio.run(run_test_only(verbose))
    else:
        asyncio.run(run_optimizer(args.iterations, verbose))


if __name__ == "__main__":
    main()
