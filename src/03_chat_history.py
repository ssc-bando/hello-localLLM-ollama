"""Step 3: 会話履歴を保持する対話チャット (Multi-turn Chat)

LLM 自体はステートレス（過去の会話を覚えていない）なため、
これまでの `user` と `assistant` の発言をリスト (`messages`) に蓄積して
毎回送信することで、文脈を引き継いだ対話を実現します。
"""

from config import DEFAULT_MODEL, ollama_session

SYSTEM_PROMPT = {
    "role": "system",
    "content": "あなたは優秀な技術メンターです。ユーザーの質問に日本語で丁寧に答えてください。",
}


def main() -> None:
    print(f"対話チャットを開始します（モデル: {DEFAULT_MODEL}）")
    print("コマンド: `/reset` で履歴をリセット、`exit` または `quit` で終了します。\n")

    # 会話履歴を保持するリスト
    messages: list[dict[str, str]] = [SYSTEM_PROMPT]

    with ollama_session(DEFAULT_MODEL) as client:
        while True:
            try:
                user_input = input("あなた> ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\n終了します。")
                break

            if not user_input:
                continue
            if user_input.lower() in {"exit", "quit"}:
                print("終了します。")
                break
            if user_input == "/reset":
                messages = [SYSTEM_PROMPT]
                print("[会話履歴をリセットしました]\n")
                continue

            # 1. ユーザーの発言を履歴に追加
            messages.append({"role": "user", "content": user_input})

            # 2. 履歴全体をモデルに送信してストリーミングで応答を受け取る
            print("AI> ", end="", flush=True)
            assistant_reply_parts: list[str] = []
            stream = client.chat(
                model=DEFAULT_MODEL,
                messages=messages,
                stream=True,
            )
            for chunk in stream:
                content = chunk.message.content
                if content:
                    print(content, end="", flush=True)
                    assistant_reply_parts.append(content)
            print("\n")

            # 3. モデルの応答も履歴に追加（次のターンで文脈として使われる）
            messages.append({"role": "assistant", "content": "".join(assistant_reply_parts)})


if __name__ == "__main__":
    main()
