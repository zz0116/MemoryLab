"""
核心记忆引擎 - 管理记忆的存储、检索、合并、淘汰
所有行为都由 StrategyParams 控制，可以被自动优化器调整
"""
import uuid
import time
import json
import asyncio
import math
from typing import List, Dict, Tuple, Optional
from memory_strategies import (
    MemoryItem, StrategyParams, DecayCalculator,
    ImportanceScorer, EmotionalAnalyzer
)


class LocalEmbedder:
    """
    超轻量嵌入：TF-IDF + SVD 降维
    无需 torch/sentence-transformers，纯 scikit-learn 实现
    """
    _instance = None

    @classmethod
    def get_instance(cls):
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def __init__(self):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.vectorizer = TfidfVectorizer(
            max_features=2000, ngram_range=(1, 2),
            sublinear_tf=True, strip_accents='unicode',
        )
        self._fitted = False
        self._corpus = []
        print("  Embedding: using lightweight TF-IDF (no torch needed)")

    def embed(self, texts: List[str]) -> List[List[float]]:
        import numpy as np
        self._corpus.extend(texts)
        self.vectorizer.fit(self._corpus)
        self._fitted = True
        vectors = self.vectorizer.transform(texts).toarray()
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        vectors = vectors / norms
        return [v.tolist() for v in vectors]

    def embed_query(self, text: str) -> List[float]:
        import numpy as np
        if not self._fitted:
            return self.embed([text])[0]
        vector = self.vectorizer.transform([text]).toarray()[0]
        norm = np.linalg.norm(vector)
        if norm > 0:
            vector = vector / norm
        return vector.tolist()


class CloudEmbedder:
    """
    云端语义嵌入（支持任何 OpenAI 兼容的 embedding API）
    默认使用腾讯云混元，可通过环境变量配置其他服务
    """
    def __init__(self, api_base: str = None, api_key: str = None,
                 model: str = None):
        import os
        self.api_base = (api_base or os.environ.get(
            "EMBEDDING_API_BASE", "https://api.hunyuan.cloud.tencent.com/v1")).rstrip("/")
        self.api_key = api_key or os.environ.get(
            "EMBEDDING_API_KEY", "your-embedding-api-key-here")
        self.model = model or os.environ.get(
            "EMBEDDING_MODEL", "hunyuan-embedding")
        self._session = None
        print(f"  Embedding: using cloud semantic model ({self.model})")

    async def _get_session(self):
        if self._session is None or self._session.closed:
            import aiohttp
            from aiohttp import TCPConnector
            from aiohttp.resolver import ThreadedResolver
            connector = TCPConnector(resolver=ThreadedResolver(), limit=5)
            timeout = aiohttp.ClientTimeout(total=30)
            self._session = aiohttp.ClientSession(connector=connector, timeout=timeout)
        return self._session

    async def embed(self, texts: List[str]) -> List[List[float]]:
        session = await self._get_session()
        url = f"{self.api_base}/embeddings"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model,
            "input": texts,
            "encoding_format": "float",
        }
        async with session.post(url, headers=headers, json=payload) as resp:
            data = await resp.json()
            if "data" not in data:
                raise Exception(f"Embedding API error: {data}")
            return [item["embedding"] for item in data["data"]]

    async def close(self):
        if self._session and not self._session.closed:
            await self._session.close()


class LLMClient:
    """OpenAI 兼容的 LLM 客户端"""

    def __init__(self, api_base: str, api_key: str, model: str,
                 embedding_mode: str = "cloud"):
        self.api_base = api_base.rstrip("/")
        self.api_key = api_key
        self.model = model
        self._embedder = None
        self._embedding_mode = embedding_mode
        self._session = None

    async def chat(self, messages: list, temperature: float = 0.7,
                   max_tokens: int = 512) -> str:
        if self._session is None or self._session.closed:
            import aiohttp
            from aiohttp import TCPConnector
            from aiohttp.resolver import ThreadedResolver
            connector = TCPConnector(resolver=ThreadedResolver(), limit=5)
            timeout = aiohttp.ClientTimeout(total=60)
            self._session = aiohttp.ClientSession(connector=connector, timeout=timeout)
        url = f"{self.api_base}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        async with self._session.post(url, headers=headers, json=payload) as resp:
            data = await resp.json()
            if "choices" not in data:
                raise Exception(f"API error: {data}")
            return data["choices"][0]["message"]["content"]

    async def close(self):
        if self._session and not self._session.closed:
            await self._session.close()
        if self._embedder and hasattr(self._embedder, 'close'):
            await self._embedder.close()

    async def embed(self, texts: List[str], is_query: bool = False, **kwargs) -> List[List[float]]:
        """嵌入接口 - 根据配置选择本地TF-IDF或云端语义嵌入"""
        if self._embedder is None:
            if self._embedding_mode == "cloud":
                self._embedder = CloudEmbedder()
            else:
                self._embedder = LocalEmbedder.get_instance()

        if self._embedding_mode == "cloud":
            return await self._embedder.embed(texts)
        else:
            if is_query and len(texts) == 1:
                return [self._embedder.embed_query(texts[0])]
            return self._embedder.embed(texts)


def cosine_similarity(a: List[float], b: List[float]) -> float:
    """计算余弦相似度"""
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


class MemoryEngine:
    """
    核心记忆引擎
    所有记忆管理行为都由 StrategyParams 参数控制
    """

    def __init__(self, params: StrategyParams, llm_client: LLMClient):
        self.params = params
        self.llm = llm_client
        self.memories: Dict[str, MemoryItem] = {}
        self.operation_log: List[Dict] = []  # 记录所有操作，用于分析

    def _log(self, action: str, details: dict):
        self.operation_log.append({
            "time": time.time(),
            "action": action,
            **details,
        })

    async def add_memory(self, content: str, source_type: str = "conversation",
                         simulated_time: float = None) -> MemoryItem:
        """添加一条新记忆"""
        now = simulated_time or time.time()

        # 1. 计算重要性
        if self.params.importance_scorer == "llm":
            importance = await ImportanceScorer.score_by_llm(content, self.llm)
        elif self.params.importance_scorer == "keyword":
            importance = await ImportanceScorer.score_by_keyword(content)
        else:
            importance = await ImportanceScorer.score_hybrid(content, self.llm)

        # 2. 计算情感强度
        emotional = EmotionalAnalyzer.analyze(content)
        importance = min(1.0, importance + emotional * self.params.emotional_weight)

        # 3. 生成嵌入向量
        try:
            embeddings = await self.llm.embed([content])
            embedding = embeddings[0]
        except Exception:
            embedding = None

        # 4. 创建记忆条目
        memory = MemoryItem(
            id=str(uuid.uuid4())[:8],
            content=content,
            created_at=now,
            last_accessed_at=now,
            importance=importance,
            emotional_intensity=emotional,
            embedding=embedding,
            source_type=source_type,
        )

        # 5. 检查是否需要合并（与已有记忆太相似）
        if self.params.consolidation_enabled and embedding:
            merged = await self._try_consolidate(memory)
            if merged:
                self._log("consolidate", {"new": content, "merged_with": merged.content})
                return merged

        # 6. 检查是否需要抽象（多条相似记忆 → 一条规律）
        if self.params.abstraction_enabled and embedding:
            abstracted = await self._try_abstract(memory)
            if abstracted:
                self._log("abstract", {"from_count": len(abstracted.source_memory_ids),
                                       "result": abstracted.content})

        # 7. 容量管理
        if len(self.memories) >= self.params.max_memories:
            self._evict()

        # 8. 重复提及检测
        if self.params.repeat_boost:
            await self._check_repeat_boost(memory)

        self.memories[memory.id] = memory
        self._log("add", {"id": memory.id, "content": content, "importance": importance})
        return memory

    async def retrieve(self, query: str, simulated_time: float = None,
                       top_k: int = None) -> List[Tuple[MemoryItem, float]]:
        """检索最相关的记忆"""
        if not self.memories:
            return []

        now = simulated_time or time.time()
        k = top_k or self.params.retrieval_top_k

        # 1. 计算查询的嵌入向量
        try:
            query_embedding = (await self.llm.embed([query], is_query=True))[0]
        except Exception:
            # 如果嵌入失败，退化为简单文本匹配
            return self._fallback_retrieve(query, k)

        # 2. 对每条记忆计算综合得分
        scored_memories = []
        for mem in self.memories.values():
            # 语义相似度
            if mem.embedding:
                semantic_score = cosine_similarity(query_embedding, mem.embedding)
            else:
                semantic_score = 0.0

            # 时间衰减（新近性）
            hours_elapsed = (now - mem.last_accessed_at) / 3600
            decay = DecayCalculator.calculate(
                self.params.decay_type,
                hours_elapsed,
                self.params.decay_half_life_hours,
                mem.reinforcement_count,
            )
            mem.decay_score = decay

            # 访问频率归一化
            max_access = max((m.access_count for m in self.memories.values()), default=1)
            freq_score = mem.access_count / max(max_access, 1)

            # 综合评分
            total_score = (
                self.params.weight_semantic * semantic_score
                + self.params.weight_recency * decay
                + self.params.weight_importance * mem.importance
                + self.params.weight_access_freq * freq_score
            )

            scored_memories.append((mem, total_score))

        # 3. 排序并返回 top-k
        scored_memories.sort(key=lambda x: x[1], reverse=True)
        results = scored_memories[:k]

        # 4. 强化被检索到的记忆
        if self.params.reinforce_on_access:
            for mem, _ in results:
                mem.access_count += 1
                mem.last_accessed_at = now
                mem.reinforcement_count += 1
                self._log("reinforce", {"id": mem.id, "count": mem.reinforcement_count})

        return results

    async def _try_consolidate(self, new_memory: MemoryItem) -> Optional[MemoryItem]:
        """尝试将新记忆与已有相似记忆合并"""
        if not new_memory.embedding:
            return None

        best_match = None
        best_sim = 0.0

        for existing in self.memories.values():
            if existing.embedding:
                sim = cosine_similarity(new_memory.embedding, existing.embedding)
                if sim > best_sim:
                    best_sim = sim
                    best_match = existing

        if best_match and best_sim >= self.params.consolidation_similarity_threshold:
            if self.params.consolidation_strategy == "merge_latest":
                # 直接用新内容替换旧内容，保留元数据
                best_match.content = new_memory.content
                best_match.embedding = new_memory.embedding
                best_match.last_accessed_at = new_memory.created_at
                best_match.reinforcement_count += 1
                return best_match

            elif self.params.consolidation_strategy == "merge_summary":
                # 用 LLM 合并两条记忆
                try:
                    merged_content = await self.llm.chat(
                        messages=[{"role": "user", "content":
                            f"Merge these two pieces of information about a user into one concise statement. "
                            f"Keep all important details, resolve any conflicts by preferring the newer info.\n\n"
                            f"Older: {best_match.content}\n"
                            f"Newer: {new_memory.content}\n\n"
                            f"Merged (one concise sentence):"}],
                        temperature=0.3,
                        max_tokens=100,
                    )
                    best_match.content = merged_content.strip()
                    best_match.embedding = (await self.llm.embed([best_match.content]))[0]
                    best_match.last_accessed_at = new_memory.created_at
                    best_match.importance = max(best_match.importance, new_memory.importance)
                    best_match.reinforcement_count += 1
                    return best_match
                except Exception:
                    return None

            elif self.params.consolidation_strategy == "keep_both":
                return None

        return None

    async def _try_abstract(self, new_memory: MemoryItem) -> Optional[MemoryItem]:
        """检查是否有足够多的相似记忆可以抽象为一条规律"""
        if not new_memory.embedding:
            return None

        similar_memories = []
        for existing in self.memories.values():
            if existing.embedding and not existing.is_abstraction:
                sim = cosine_similarity(new_memory.embedding, existing.embedding)
                if sim >= 0.7:  # 宽松一些的阈值
                    similar_memories.append(existing)

        if len(similar_memories) >= self.params.abstraction_min_count:
            # 用 LLM 从多条记忆中提取规律
            memory_texts = "\n".join([f"- {m.content}" for m in similar_memories[:8]])
            try:
                pattern = await self.llm.chat(
                    messages=[{"role": "user", "content":
                        f"These are multiple observations about a user. "
                        f"Extract ONE general pattern or rule that summarizes them.\n\n"
                        f"{memory_texts}\n\n"
                        f"General pattern (one concise sentence):"}],
                    temperature=0.3,
                    max_tokens=80,
                )
                abstract_memory = MemoryItem(
                    id=str(uuid.uuid4())[:8],
                    content=pattern.strip(),
                    created_at=new_memory.created_at,
                    last_accessed_at=new_memory.created_at,
                    importance=0.8,  # 抽象规律通常比较重要
                    embedding=(await self.llm.embed([pattern.strip()]))[0],
                    source_type="abstraction",
                    is_abstraction=True,
                    source_memory_ids=[m.id for m in similar_memories],
                )
                self.memories[abstract_memory.id] = abstract_memory
                return abstract_memory
            except Exception:
                return None

        return None

    async def _check_repeat_boost(self, new_memory: MemoryItem):
        """检测重复提及，给相关记忆加分"""
        if not new_memory.embedding:
            return
        for existing in self.memories.values():
            if existing.embedding:
                sim = cosine_similarity(new_memory.embedding, existing.embedding)
                if 0.6 <= sim < self.params.consolidation_similarity_threshold:
                    existing.importance = min(1.0, existing.importance * 1.1)
                    existing.reinforcement_count += 1

    def _evict(self):
        """根据淘汰策略移除记忆"""
        if not self.memories:
            return

        policy = self.params.eviction_policy

        if policy == "oldest":
            victim_id = min(self.memories, key=lambda k: self.memories[k].created_at)
        elif policy == "least_accessed":
            victim_id = min(self.memories, key=lambda k: self.memories[k].access_count)
        elif policy == "lru_with_importance":
            # LRU 但保护高重要性记忆
            victim_id = min(self.memories, key=lambda k:
                self.memories[k].last_accessed_at + self.memories[k].importance * 3600 * 24)
        else:  # lowest_score
            victim_id = min(self.memories, key=lambda k:
                self.memories[k].decay_score * self.memories[k].importance)

        victim = self.memories.pop(victim_id)
        self._log("evict", {"id": victim_id, "content": victim.content, "policy": policy})

    def _fallback_retrieve(self, query: str, top_k: int) -> List[Tuple[MemoryItem, float]]:
        """嵌入失败时的退化检索"""
        query_lower = query.lower()
        scored = []
        for mem in self.memories.values():
            overlap = sum(1 for word in query_lower.split() if word in mem.content.lower())
            scored.append((mem, overlap / max(len(query_lower.split()), 1)))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]

    def get_stats(self) -> Dict:
        """获取当前记忆系统的统计信息"""
        if not self.memories:
            return {"total": 0}
        memories = list(self.memories.values())
        return {
            "total": len(memories),
            "avg_importance": sum(m.importance for m in memories) / len(memories),
            "avg_access_count": sum(m.access_count for m in memories) / len(memories),
            "abstractions": sum(1 for m in memories if m.is_abstraction),
            "consolidations": sum(1 for log in self.operation_log if log["action"] == "consolidate"),
            "evictions": sum(1 for log in self.operation_log if log["action"] == "evict"),
        }

    def reset(self):
        """重置引擎（用于新一轮评估）"""
        self.memories.clear()
        self.operation_log.clear()
