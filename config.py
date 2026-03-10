"""
MemoryLab 配置文件
"""
import os

# ── LLM API 配置 ──
# 支持任何 OpenAI 兼容的 API（豆包/StepFun/OpenAI/DeepSeek 等）
LLM_API_BASE = os.environ.get("LLM_API_BASE", "https://api.openai.com/v1")
LLM_API_KEY = os.environ.get("LLM_API_KEY", "your-api-key-here")
LLM_MODEL = os.environ.get("LLM_MODEL", "gpt-4o-mini")

# ── 嵌入模型配置 ──
# 使用本地轻量嵌入（sentence-transformers），无需额外 API
EMBEDDING_MODE = "local"  # "local" 或 "api"
EMBEDDING_API_BASE = os.environ.get("EMBEDDING_API_BASE", LLM_API_BASE)
EMBEDDING_API_KEY = os.environ.get("EMBEDDING_API_KEY", LLM_API_KEY)
EMBEDDING_MODEL = os.environ.get("EMBEDDING_MODEL", "")
EMBEDDING_DIM = 384  # all-MiniLM-L6-v2 的维度

# ── 记忆策略参数空间（自动优化会在这些范围内搜索最优值）──
STRATEGY_PARAM_SPACE = {
    # 时间衰减相关
    "decay_type": ["exponential", "power_law", "step", "none"],  # 遗忘曲线类型
    "decay_half_life_hours": [1, 6, 24, 72, 168, 720],  # 半衰期（小时）

    # 记忆强化相关
    "reinforce_on_access": [True, False],  # 被检索到时是否强化
    "reinforce_multiplier": [1.2, 1.5, 2.0, 3.0],  # 强化倍数
    "repeat_boost": [True, False],  # 重复提及是否加分

    # 记忆合并/蒸馏相关
    "consolidation_enabled": [True, False],  # 是否启用记忆合并
    "consolidation_similarity_threshold": [0.75, 0.80, 0.85, 0.90],  # 相似度超过多少时合并
    "consolidation_strategy": ["merge_latest", "merge_summary", "keep_both"],  # 合并方式
    "abstraction_enabled": [True, False],  # 是否将多条记忆抽象为规律
    "abstraction_min_count": [3, 5, 7],  # 至少多少条相似记忆才触发抽象

    # 检索相关
    "retrieval_top_k": [3, 5, 8, 12],  # 每次检索返回多少条
    "retrieval_score_weights": {  # 综合评分权重组合
        "semantic_similarity": [0.3, 0.4, 0.5, 0.6],
        "recency": [0.1, 0.2, 0.3],
        "importance": [0.1, 0.2, 0.3],
        "access_frequency": [0.05, 0.1, 0.15],
    },

    # 重要性评估相关
    "importance_scorer": ["llm", "keyword", "hybrid"],  # 重要性评估方式
    "emotional_weight": [0.0, 0.1, 0.2],  # 情感强度对重要性的影响

    # 容量管理
    "max_memories": [50, 100, 200, 500],  # 最大记忆条数
    "eviction_policy": ["lowest_score", "oldest", "least_accessed", "lru_with_importance"],  # 淘汰策略
}

# ── 评估配置 ──
EVAL_CONFIG = {
    "num_conversations": 30,  # 每轮评估模拟多少轮对话
    "recall_test_interval": 5,  # 每隔几轮对话插入一次回忆测试
    "num_recall_questions": 10,  # 每次回忆测试问多少个问题
    "max_iterations": 50,  # 最大迭代轮数
    "improvement_threshold": 0.01,  # 低于此提升幅度则停止
    "patience": 5,  # 连续多少轮没有提升则停止
}

# ── 输出配置 ──
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)
