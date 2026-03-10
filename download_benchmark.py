"""
下载 LongMemEval 数据集（oracle版本，最小体积）
并转换为 MemoryLab 可用的格式
"""
import json
import os
import sys

def download_dataset():
    """从 HuggingFace 下载 LongMemEval 数据集"""
    from huggingface_hub import hf_hub_download

    print("Downloading LongMemEval dataset from HuggingFace...")
    # 下载 oracle 版本（只包含证据会话，体积小）
    filepath = hf_hub_download(
        repo_id="xiaowu0162/longmemeval-cleaned",
        filename="longmemeval_oracle.json",
        repo_type="dataset",
        local_dir=os.path.join(os.path.dirname(os.path.abspath(__file__)), "datasets"),
    )
    print(f"Downloaded to: {filepath}")
    return filepath


def inspect_dataset(filepath):
    """查看数据集结构"""
    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)

    print(f"\nDataset size: {len(data)} questions")

    # 统计题型
    types = {}
    for item in data:
        qt = item.get("question_type", "unknown")
        types[qt] = types.get(qt, 0) + 1

    print(f"\nQuestion types:")
    for qt, count in sorted(types.items()):
        print(f"  {qt}: {count}")

    # 展示前3个样例
    print(f"\n{'='*60}")
    print("Sample entries:")
    print(f"{'='*60}")
    for i, item in enumerate(data[:3]):
        print(f"\n--- Example {i+1} ---")
        print(f"  question_id: {item.get('question_id')}")
        print(f"  question_type: {item.get('question_type')}")
        print(f"  question: {item.get('question')}")
        print(f"  answer: {item.get('answer')}")
        print(f"  question_date: {item.get('question_date')}")
        sessions = item.get("haystack_sessions", [])
        print(f"  num_sessions: {len(sessions)}")
        if sessions:
            first_session = sessions[0]
            print(f"  first_session turns: {len(first_session)}")
            for turn in first_session[:2]:
                role = turn.get("role", "?")
                content = turn.get("content", "")[:100]
                print(f"    [{role}]: {content}...")

    # 展示字段列表
    print(f"\n\nAll fields in first entry:")
    for key in data[0].keys():
        val = data[0][key]
        if isinstance(val, list):
            print(f"  {key}: list[{len(val)}]")
        elif isinstance(val, str):
            print(f"  {key}: str ({len(val)} chars)")
        else:
            print(f"  {key}: {type(val).__name__}")


def convert_to_memorylab(filepath, output_path, max_questions=50):
    """
    将 LongMemEval 转换为 MemoryLab 格式
    每个 LongMemEval 问题 → 一个 MemoryLab 测试场景
    """
    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)

    scenarios = []
    for item in data[:max_questions]:
        # 提取对话历史
        conversations = []
        sessions = item.get("haystack_sessions", [])
        dates = item.get("haystack_dates", [])

        for sid, session in enumerate(sessions):
            date = dates[sid] if sid < len(dates) else ""
            for turn in session:
                if turn.get("role") == "user":
                    content = turn.get("content", "")
                    has_answer = turn.get("has_answer", False)
                    conversations.append({
                        "role": "user",
                        "content": content,
                        "session_id": sid,
                        "date": date,
                        "is_evidence": has_answer,
                    })
                elif turn.get("role") == "assistant":
                    content = turn.get("content", "")
                    has_answer = turn.get("has_answer", False)
                    conversations.append({
                        "role": "assistant",
                        "content": content,
                        "session_id": sid,
                        "date": date,
                        "is_evidence": has_answer,
                    })

        scenario = {
            "question_id": item.get("question_id"),
            "question_type": item.get("question_type"),
            "question": item.get("question"),
            "answer": item.get("answer"),
            "question_date": item.get("question_date"),
            "conversations": conversations,
            "num_sessions": len(sessions),
            "evidence_session_ids": item.get("answer_session_ids", []),
        }
        scenarios.append(scenario)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(scenarios, f, indent=2, ensure_ascii=False)

    print(f"\nConverted {len(scenarios)} questions to MemoryLab format")
    print(f"Saved to: {output_path}")

    # 统计
    types = {}
    for s in scenarios:
        qt = s["question_type"]
        types[qt] = types.get(qt, 0) + 1
    print(f"\nQuestion type distribution:")
    for qt, count in sorted(types.items()):
        print(f"  {qt}: {count}")


if __name__ == "__main__":
    dataset_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "datasets")
    oracle_path = os.path.join(dataset_dir, "longmemeval_oracle.json")

    if not os.path.exists(oracle_path):
        oracle_path = download_dataset()

    inspect_dataset(oracle_path)

    output_path = os.path.join(dataset_dir, "longmemeval_memorylab.json")
    convert_to_memorylab(oracle_path, output_path, max_questions=500)
