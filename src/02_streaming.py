"""Step 2: ストリーミング出力 (Streaming)

`stream=True` を指定することで、回答の生成完了を待たずに
トークン（文字の断片）が生成されるそばからリアルタイムに表示します。
"""

from config import DEFAULT_MODEL, ollama_session


def main() -> None:
    print(f"使用モデル: {DEFAULT_MODEL}")
    print("質問: Python で非同期処理（async/await）を使う理由を初心者向けに説明してください。\n")
    print("=== ストリーミング回答 ===")

    with ollama_session(DEFAULT_MODEL) as client:
        stream = client.chat(
            model=DEFAULT_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": "初心者にも分かりやすく、日本語で簡潔に説明してください。",
                },
                {
                    "role": "user",
                    "content": "Python で非同期処理（async/await）を使う理由を初心者向けに説明してください。",
                },
            ],
            stream=True,
        )

        # チャンクが届くたびに改行なし・即座にフラッシュして出力する
        for chunk in stream:
            content = chunk.message.content
            if content:
                print(content, end="", flush=True)

    print("\n\n=== 完了 ===")


if __name__ == "__main__":
    main()
