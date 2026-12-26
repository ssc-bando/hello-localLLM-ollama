"""Step 4: 構造化出力 (Structured Outputs)

Pydantic で定義した JSON Schema を Ollama の `format` 引数に渡すことで、
LLM の出力をプログラムで扱いやすい厳密な JSON 形式に強制できます。
"""

from typing import Literal

from pydantic import BaseModel, Field

from config import DEFAULT_MODEL, ollama_session


class ReviewAnalysis(BaseModel):
    """レビュー文章の解析結果を表すスキーマ。"""

    title: str = Field(description="レビュー内容を要約した短いタイトル")
    summary: str = Field(description="1〜2文での要約")
    sentiment: Literal["positive", "neutral", "negative"] = Field(
        description="全体の感情評価"
    )
    rating_estimate: int = Field(
        ge=1, le=5, description="文章から推測される5段階評価（1〜5）"
    )
    keywords: list[str] = Field(description="特徴を表す重要なキーワード（最大5個）")


SAMPLE_REVIEW = """
先日購入したワイヤレスキーボードですが、打鍵感がとても心地よく、長時間のコーディングでも
指が疲れにくいです。Bluetooth の接続も安定していて、Windows と Mac の切り替えが
ボタン一つでできるのが最高でした。ただ、少し本体が重いので毎日の持ち運びには
向いていないかもしれません。自宅のデスク用としては大満足です。
""".strip()


def main() -> None:
    print(f"使用モデル: {DEFAULT_MODEL}\n")
    print("=== 入力テキスト ===")
    print(SAMPLE_REVIEW)
    print()

    with ollama_session(DEFAULT_MODEL) as client:
        response = client.chat(
            model=DEFAULT_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": "与えられたレビュー文章を分析し、指定された JSON スキーマに従って日本語で出力してください。",
                },
                {
                    "role": "user",
                    "content": SAMPLE_REVIEW,
                },
            ],
            # Pydantic モデルから生成した JSON Schema を指定
            format=ReviewAnalysis.model_json_schema(),
            # 構造化出力では temperature=0 にすると安定した JSON が得られやすい
            options={"temperature": 0.0},
        )

    raw_json = response.message.content
    print("=== 生の JSON 出力 ===")
    print(raw_json)

    # Pydantic でバリデーションして Python オブジェクトに変換
    parsed = ReviewAnalysis.model_validate_json(raw_json)
    print("\n=== パース結果 (Python オブジェクト) ===")
    print(f"タイトル  : {parsed.title}")
    print(f"感情評価  : {parsed.sentiment} (推定スコア: {parsed.rating_estimate}/5)")
    print(f"要約      : {parsed.summary}")
    print(f"キーワード: {', '.join(parsed.keywords)}")


if __name__ == "__main__":
    main()
