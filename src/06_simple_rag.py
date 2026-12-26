"""Step 6: 最小構成の RAG (Retrieval-Augmented Generation)

外部のベクトルデータベースを使わず、Ollama の埋め込み API (`embed`) と
純粋な Python のコサイン類似度計算だけで RAG の仕組みを体験します。
1. ナレッジベース（文書群）をベクトル化
2. 質問文をベクトル化し、類似度の高い文書を上位 k 件検索
3. 検索した文書をコンテキストとして LLM に渡し、根拠に基づいた回答を生成
"""

import math

from config import DEFAULT_EMBED_MODEL, DEFAULT_MODEL, ollama_session

# サンプルの社内ドキュメント（モデルが事前学習で知らない架空の情報）
DOCUMENTS: list[str] = [
    "【有給休暇制度】株式会社ミライテックでは、入社初日から年間15日の有給休暇が付与されます。半日単位・1時間単位での取得も可能です。",
    "【リモートワーク規定】エンジニア職は原則フルリモート勤務が可能です。週1回のオンライン全体定例（毎週水曜10:00）への参加が推奨されています。",
    "【学習支援制度】技術書の購入やオンライン講座の受講費用として、年間最大12万円まで会社が全額補助します。申請は社内ポータルから行います。",
    "【オフィス設備】東京オフィス（渋谷区）にはフリーアドレス席と防音集中ブースが12室あり、事前予約なしで利用できます。コーヒーと緑茶は無料です。",
    "【開発環境】入社時に希望するスペックのノートPC（MacBook Pro または Windows ワークステーション）が貸与されます。ローカルLLM検証用のGPUサーバーも共有利用可能です。",
]


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """2つのベクトルのコサイン類似度（-1.0 〜 1.0）を計算する。"""
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def main() -> None:
    print(f"生成モデル  : {DEFAULT_MODEL}")
    print(f"埋め込みモデル: {DEFAULT_EMBED_MODEL}\n")

    query = "技術書を買いたい場合、会社から補助は出ますか？また、金額の上限はいくらですか？"
    print(f"質問: {query}\n")

    # 1. ドキュメントと質問文をベクトル化 (Embedding)
    with ollama_session(DEFAULT_EMBED_MODEL) as client:
        doc_embed_res = client.embed(model=DEFAULT_EMBED_MODEL, input=DOCUMENTS)
        doc_vectors: list[list[float]] = doc_embed_res.embeddings

        query_embed_res = client.embed(model=DEFAULT_EMBED_MODEL, input=query)
        query_vector: list[float] = query_embed_res.embeddings[0]

    # 2. コサイン類似度を計算して上位 2 件を取得 (Retrieval)
    scored_docs = [
        (cosine_similarity(query_vector, vec), doc)
        for vec, doc in zip(doc_vectors, DOCUMENTS)
    ]
    scored_docs.sort(key=lambda x: x[0], reverse=True)
    top_k = scored_docs[:2]

    print("=== 検索された関連ドキュメント (上位2件) ===")
    for rank, (score, doc) in enumerate(top_k, start=1):
        print(f"{rank}. [類似度: {score:.4f}] {doc}")
    print()

    # 3. 検索結果をプロンプトに組み込んで回答を生成 (Generation)
    context_text = "\n".join(f"- {doc}" for _, doc in top_k)
    rag_prompt = (
        "以下の【参考情報】のみに基づいて、ユーザーの質問に日本語で正確に回答してください。\n"
        "参考情報に書かれていないことは「情報が見つかりませんでした」と答えてください。\n\n"
        f"【参考情報】\n{context_text}\n\n"
        f"【質問】\n{query}"
    )

    with ollama_session(DEFAULT_MODEL) as client:
        response = client.chat(
            model=DEFAULT_MODEL,
            messages=[{"role": "user", "content": rag_prompt}],
            options={"temperature": 0.2},
        )

    print("=== RAG による回答 ===")
    print(response.message.content)


if __name__ == "__main__":
    main()
