"""Step 1: 基本的なテキスト生成 (Hello World)

Ollama の `chat()` API を使って、ローカル LLM に質問を投げかけ、
応答テキストと生成速度（tokens/sec）を表示する最小限のサンプルです。
"""

from config import DEFAULT_MODEL, ollama_session


def main() -> None:
    print(f"使用モデル: {DEFAULT_MODEL}\n")

    messages = [
        {
            "role": "system",
            "content": "あなたは親切で簡潔に答えるプログラミング学習アシスタントです。日本語で回答してください。",
        },
        {
            "role": "user",
            "content": "ローカルLLM（Local LLM）を自分のPCで動かすメリットを3つ教えてください。",
        },
    ]

    with ollama_session(DEFAULT_MODEL) as client:
        response = client.chat(
            model=DEFAULT_MODEL,
            messages=messages,
            # temperature は回答のランダム性を制御します（0.0 に近いほど決定的、1.0 に近いほど創造的）
            options={"temperature": 0.7},
        )

    print("=== モデルの回答 ===")
    print(response.message.content)

    # 推論パフォーマンスの統計情報を表示（eval_duration はナノ秒単位）
    eval_count = getattr(response, "eval_count", None)
    eval_duration = getattr(response, "eval_duration", None)
    if eval_count and eval_duration:
        seconds = eval_duration / 1_000_000_000
        tokens_per_sec = eval_count / seconds
        print(f"\n=== パフォーマンス ===")
        print(f"生成トークン数: {eval_count} tokens / 処理時間: {seconds:.2f} s ({tokens_per_sec:.1f} tokens/s)")


if __name__ == "__main__":
    main()
