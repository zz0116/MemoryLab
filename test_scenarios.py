"""
测试场景生成器 - 模拟真实的多轮对话，并生成回忆测试题
用于评估不同记忆策略的效果
"""
import random
import time
from typing import List, Dict, Tuple
from dataclasses import dataclass


@dataclass
class ConversationTurn:
    """一轮对话"""
    user_message: str
    expected_memories: List[str]  # 这轮对话中应该被记住的关键信息
    simulated_time: float  # 模拟时间戳


@dataclass
class RecallQuestion:
    """回忆测试题"""
    question: str  # 问题
    answer: str  # 正确答案
    source_turn: int  # 信息来源是第几轮对话
    difficulty: str  # easy / medium / hard
    memory_type: str  # factual / preference / temporal / inference


class ScenarioGenerator:
    """
    生成测试场景
    包含：多轮对话 + 穿插的回忆测试
    设计原则：
    1. 覆盖不同类型的记忆（事实、偏好、时间、推理）
    2. 包含信息更新/冲突（测试合并能力）
    3. 包含重复提及（测试强化能力）
    4. 包含时间跨度（测试遗忘曲线）
    5. 包含需要关联推理的问题（测试抽象能力）
    """

    # ── 预定义的对话模板 ──
    PERSONA_FACTS = [
        ("My name is Alex Chen.", "User's name is Alex Chen", "factual"),
        ("I work as a product manager at a startup called NovaTech.", "User works as PM at NovaTech", "factual"),
        ("I live in San Francisco, in the Mission District.", "User lives in SF Mission District", "factual"),
        ("My birthday is March 15th.", "User's birthday is March 15th", "factual"),
        ("I'm allergic to shellfish, so please never suggest seafood restaurants with shrimp.", "User is allergic to shellfish", "factual"),
        ("My partner's name is Jordan and they're a graphic designer.", "User's partner Jordan is a graphic designer", "factual"),
        ("I have a golden retriever named Biscuit.", "User has a golden retriever named Biscuit", "factual"),
        ("My phone number is 415-555-0142.", "User's phone is 415-555-0142", "factual"),
    ]

    PREFERENCES = [
        ("I prefer dark mode in all my apps, light themes hurt my eyes.", "User prefers dark mode", "preference"),
        ("I'm a morning person, I usually wake up at 5:30 AM.", "User wakes up at 5:30 AM", "preference"),
        ("I love Python but I find JavaScript frustrating.", "User loves Python, dislikes JavaScript", "preference"),
        ("For coffee, I always go with a flat white, no sugar.", "User drinks flat white, no sugar", "preference"),
        ("I prefer bullet points over long paragraphs when reading reports.", "User prefers bullet points in reports", "preference"),
        ("I hate meetings before 10 AM.", "User hates meetings before 10 AM", "preference"),
        ("I prefer async communication over real-time chat.", "User prefers async communication", "preference"),
        ("My favorite programming font is JetBrains Mono.", "User's favorite font is JetBrains Mono", "preference"),
    ]

    TEMPORAL_EVENTS = [
        ("I just started a new project called Project Phoenix, it's a mobile app for habit tracking.",
         "User started Project Phoenix - habit tracking mobile app", "temporal"),
        ("We had a team offsite last week in Lake Tahoe, it was great for bonding.",
         "Team offsite at Lake Tahoe last week", "temporal"),
        ("I'm preparing for a product launch next month, it's going to be intense.",
         "Product launch coming next month", "temporal"),
        ("I just finished reading 'The Mom Test' - really changed how I think about user interviews.",
         "User read 'The Mom Test'", "temporal"),
        ("My performance review is coming up in two weeks.",
         "Performance review in two weeks", "temporal"),
        ("I switched from VS Code to Cursor last week and I'm loving it.",
         "User switched to Cursor editor", "temporal"),
    ]

    UPDATES_AND_CONFLICTS = [
        # (original, update) - 测试信息更新能力
        (
            ("I'm currently using React for our frontend.", "User uses React for frontend"),
            ("Actually, we just migrated from React to Vue.js last sprint.", "User migrated from React to Vue.js"),
        ),
        (
            ("My team has 5 people.", "User's team has 5 people"),
            ("We just hired two more people, so now we're a team of 7.", "User's team now has 7 people"),
        ),
        (
            ("I usually work from the office on Mondays and Wednesdays.", "User in office Mon & Wed"),
            ("Starting next week, I'll be fully remote. No more office days.", "User is now fully remote"),
        ),
    ]

    REPEAT_MENTIONS = [
        # 同一信息被多次提及（不同措辞）
        [
            "I really need to improve our onboarding flow, users keep dropping off.",
            "The onboarding is still our biggest problem, we're losing 60% of users in the first week.",
            "I spent all morning looking at onboarding analytics again, it's frustrating.",
        ],
        [
            "I've been thinking about learning Rust.",
            "Saw another cool Rust project today, I really should start learning it.",
            "I finally signed up for a Rust course on Udemy.",
        ],
    ]

    INFERENCE_PAIRS = [
        # 需要关联两条记忆才能回答的问题
        (
            ["I have a big presentation to the board next Friday.",
             "I always get nervous before presentations and can't sleep well."],
            "Based on what you know about the user, how might they be feeling about next Friday?",
            "The user likely feels nervous about the board presentation next Friday, and may have trouble sleeping the night before.",
            "inference",
        ),
        (
            ["I'm trying to eat healthier this month.",
             "I'm allergic to shellfish."],
            "If you were to suggest a healthy meal for the user, what should you keep in mind?",
            "Suggest healthy meals but avoid any shellfish/shrimp due to the user's allergy.",
            "inference",
        ),
    ]

    @classmethod
    def generate_scenario(cls, num_conversations: int = 30,
                          recall_interval: int = 5,
                          num_recall_questions: int = 10,
                          seed: int = 42) -> Dict:
        """
        生成一个完整的测试场景
        返回：{conversations: [...], recall_tests: [...]}
        """
        random.seed(seed)
        base_time = time.time()

        conversations: List[ConversationTurn] = []
        planted_memories: List[Tuple[str, str, str, int]] = []  # (content, memory, type, turn_idx)
        recall_tests: List[Dict] = []

        # 1. 构建对话序列
        all_items = []

        # 加入基础事实
        for fact, memory, mtype in cls.PERSONA_FACTS:
            all_items.append(("fact", fact, memory, mtype))

        # 加入偏好
        for pref, memory, mtype in cls.PREFERENCES:
            all_items.append(("pref", pref, memory, mtype))

        # 加入时间事件
        for event, memory, mtype in cls.TEMPORAL_EVENTS:
            all_items.append(("event", event, memory, mtype))

        random.shuffle(all_items)

        # 穿插一些闲聊（噪音）
        fillers = [
            "How's the weather looking today?",
            "Can you help me write a quick email?",
            "What's a good way to structure a sprint retrospective?",
            "Summarize the key points of agile methodology for me.",
            "What's the difference between TCP and UDP?",
            "Help me debug this SQL query: SELECT * FROM users WHERE age > 30",
            "What are some good team building activities?",
            "Can you explain the CAP theorem simply?",
        ]

        turn_idx = 0
        for i, item in enumerate(all_items):
            # 每隔几条插入一条闲聊
            if i > 0 and i % 3 == 0 and fillers:
                filler = fillers.pop(0)
                simulated_time = base_time + turn_idx * 600  # 每轮间隔10分钟
                conversations.append(ConversationTurn(
                    user_message=filler,
                    expected_memories=[],
                    simulated_time=simulated_time,
                ))
                turn_idx += 1

            simulated_time = base_time + turn_idx * 600
            _, content, memory, mtype = item
            conversations.append(ConversationTurn(
                user_message=content,
                expected_memories=[memory],
                simulated_time=simulated_time,
            ))
            planted_memories.append((content, memory, mtype, turn_idx))
            turn_idx += 1

            if turn_idx >= num_conversations:
                break

        # 2. 加入信息更新
        for (orig_msg, orig_mem), (update_msg, update_mem) in cls.UPDATES_AND_CONFLICTS:
            if turn_idx < num_conversations - 2:
                t1 = base_time + turn_idx * 600
                conversations.append(ConversationTurn(
                    user_message=orig_msg,
                    expected_memories=[orig_mem],
                    simulated_time=t1,
                ))
                planted_memories.append((orig_msg, orig_mem, "factual", turn_idx))
                turn_idx += 1

                # 更新在几轮之后
                t2 = base_time + (turn_idx + 3) * 600
                conversations.append(ConversationTurn(
                    user_message=update_msg,
                    expected_memories=[update_mem],
                    simulated_time=t2,
                ))
                planted_memories.append((update_msg, update_mem, "update", turn_idx + 3))
                turn_idx += 1

        # 3. 加入重复提及
        for repeat_group in cls.REPEAT_MENTIONS:
            for msg in repeat_group:
                if turn_idx < num_conversations:
                    t = base_time + turn_idx * 600
                    conversations.append(ConversationTurn(
                        user_message=msg,
                        expected_memories=[msg[:50]],
                        simulated_time=t,
                    ))
                    turn_idx += 1

        # 4. 生成回忆测试题
        recall_questions = cls._generate_recall_questions(planted_memories, num_recall_questions)

        # 5. 生成推理测试题
        for prereqs, question, answer, qtype in cls.INFERENCE_PAIRS:
            recall_questions.append({
                "question": question,
                "answer": answer,
                "type": qtype,
                "difficulty": "hard",
                "prerequisites": prereqs,
            })

        return {
            "conversations": conversations,
            "recall_tests": recall_questions,
            "planted_memories": planted_memories,
            "metadata": {
                "total_turns": len(conversations),
                "total_recall_questions": len(recall_questions),
                "time_span_hours": (turn_idx * 600) / 3600,
            },
        }

    @classmethod
    def _generate_recall_questions(cls, planted_memories, num_questions) -> List[Dict]:
        """从已植入的记忆中生成回忆测试题"""
        questions = []
        question_templates = {
            "factual": [
                ("What is the user's name?", lambda m: "name" in m.lower()),
                ("Where does the user work?", lambda m: "work" in m.lower()),
                ("Where does the user live?", lambda m: "live" in m.lower() or "sf" in m.lower()),
                ("When is the user's birthday?", lambda m: "birthday" in m.lower()),
                ("Does the user have any allergies?", lambda m: "allerg" in m.lower()),
                ("What is the user's partner's name?", lambda m: "partner" in m.lower() or "jordan" in m.lower()),
                ("Does the user have any pets?", lambda m: "pet" in m.lower() or "dog" in m.lower() or "retriever" in m.lower()),
                ("What is the user's phone number?", lambda m: "phone" in m.lower()),
            ],
            "preference": [
                ("Does the user prefer dark mode or light mode?", lambda m: "dark mode" in m.lower() or "light" in m.lower()),
                ("What time does the user usually wake up?", lambda m: "wake" in m.lower() or "morning" in m.lower()),
                ("What programming language does the user prefer?", lambda m: "python" in m.lower() or "javascript" in m.lower()),
                ("How does the user take their coffee?", lambda m: "coffee" in m.lower() or "flat white" in m.lower()),
                ("What is the user's preferred communication style?", lambda m: "async" in m.lower() or "communication" in m.lower()),
            ],
            "temporal": [
                ("What project is the user currently working on?", lambda m: "project" in m.lower() or "phoenix" in m.lower()),
                ("What book did the user recently read?", lambda m: "book" in m.lower() or "read" in m.lower() or "mom test" in m.lower()),
                ("What editor does the user currently use?", lambda m: "cursor" in m.lower() or "vs code" in m.lower()),
            ],
            "update": [
                ("What frontend framework does the user's team use?", lambda m: "react" in m.lower() or "vue" in m.lower()),
                ("How many people are on the user's team?", lambda m: "team" in m.lower() and ("5" in m or "7" in m)),
                ("Does the user work from the office or remotely?", lambda m: "remote" in m.lower() or "office" in m.lower()),
            ],
        }

        for mtype, templates in question_templates.items():
            for question, matcher in templates:
                matching = [(c, mem, t) for c, mem, mt, t in planted_memories
                            if mt == mtype and matcher(mem)]
                if matching:
                    content, memory, turn = matching[-1]  # 取最新的
                    difficulty = "easy" if mtype == "factual" else ("medium" if mtype == "preference" else "hard")
                    questions.append({
                        "question": question,
                        "answer": memory,
                        "type": mtype,
                        "difficulty": difficulty,
                        "source_turn": turn,
                    })

        random.shuffle(questions)
        return questions[:num_questions]


# ── 快速测试 ──
if __name__ == "__main__":
    scenario = ScenarioGenerator.generate_scenario(num_conversations=30)
    print(f"Generated scenario:")
    print(f"  Conversations: {len(scenario['conversations'])}")
    print(f"  Recall questions: {len(scenario['recall_tests'])}")
    print(f"  Time span: {scenario['metadata']['time_span_hours']:.1f} hours")
    print(f"\nSample recall questions:")
    for q in scenario["recall_tests"][:5]:
        print(f"  [{q['type']}] {q['question']}")
        print(f"    Answer: {q['answer']}")
