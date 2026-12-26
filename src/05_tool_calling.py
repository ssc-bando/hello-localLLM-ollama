"""Step 5: ツール呼び出し (Tool / Function Calling)

LLM 自身は「現在時刻」や「正確な計算」などを直接実行できません。
Python 関数をツールとしてモデルに渡しておくと、モデルが「どの関数をどの引数で
呼ぶべきか」を判断して返し、アプリ側で実行した結果をモデルに戻して最終回答を得られます。
"""

import json
from datetime import datetime
from typing import Any, Callable

from config import DEFAULT_MODEL, ollama_session


def get_current_time() -> str:
    """現在の日時（YYYY-MM-DD HH:MM:SS 形式）を返します。"""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def calculate_bmi(weight_kg: float, height_cm: float) -> dict[str, Any]:
    """体重(kg)と身長(cm)から BMI と判定を返します。

    Args:
        weight_kg: 体重 (kg)
        height_cm: 身長 (cm)
    """
    height_m = height_cm / 100.0
    if height_m <= 0:
        return {"error": "身長は 0 より大きい値を指定してください。"}
    bmi = round(weight_kg / (height_m**2), 2)
    if bmi < 18.5:
        category = "低体重 (痩せ型)"
    elif bmi < 25.0:
        category = "普通体重"
    else:
        category = "肥満"
    return {"bmi": bmi, "category": category}


TOOL_REGISTRY: dict[str, Callable[..., Any]] = {
    "get_current_time": get_current_time,
    "calculate_bmi": calculate_bmi,
}


def main() -> None:
    print(f"使用モデル: {DEFAULT_MODEL}\n")

    user_prompt = "今の時刻を教えて。あと、身長172cm・体重65kgの人のBMIも計算して。"
    print(f"質問: {user_prompt}\n")

    messages: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": "必要に応じて提供されたツールを使い、結果を日本語で分かりやすく回答してください。",
        },
        {"role": "user", "content": user_prompt},
    ]

    tools = list(TOOL_REGISTRY.values())

    with ollama_session(DEFAULT_MODEL) as client:
        # 1回目の呼び出し: モデルがツールを使うかどうか判断する
        response = client.chat(
            model=DEFAULT_MODEL,
            messages=messages,
            tools=tools,
        )
        messages.append(response.message)

        # ツール呼び出しが要求された場合はローカルの Python 関数を実行する
        if response.message.tool_calls:
            print("=== モデルが要求したツール実行 ===")
            for tool_call in response.message.tool_calls:
                func_name = tool_call.function.name
                func_args = tool_call.function.arguments
                print(f"- 関数: {func_name} / 引数: {dict(func_args)}")

                func = TOOL_REGISTRY.get(func_name)
                if func is None:
                    result: Any = {"error": f"未知のツール: {func_name}"}
                else:
                    result = func(**func_args)

                result_str = json.dumps(result, ensure_ascii=False) if not isinstance(result, str) else result
                print(f"  -> 実行結果: {result_str}")

                # 実行結果を role="tool" として会話履歴に追加
                messages.append({"role": "tool", "content": result_str})

            # 2回目の呼び出し: ツール実行結果をもとに最終回答を生成
            final_response = client.chat(
                model=DEFAULT_MODEL,
                messages=messages,
                tools=tools,
            )
            print("\n=== 最終回答 ===")
            print(final_response.message.content)
        else:
            # ツールを使わずに直接回答した場合
            print("=== モデルの回答（ツール未使用） ===")
            print(response.message.content)


if __name__ == "__main__":
    main()
