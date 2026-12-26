"""共通設定と Ollama クライアントのヘルパーモジュール。"""

import os
import sys
from contextlib import contextmanager
from typing import Iterator

import ollama

# 環境変数でモデルやホストを切り替えられるようにする
DEFAULT_MODEL: str = os.getenv("OLLAMA_MODEL", "qwen2.5:3b")
DEFAULT_EMBED_MODEL: str = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")
OLLAMA_HOST: str = os.getenv("OLLAMA_HOST", "http://localhost:11434")


def get_client() -> ollama.Client:
    """設定されたホストに接続する Ollama クライアントを返す。"""
    return ollama.Client(host=OLLAMA_HOST)


def handle_ollama_error(err: Exception, model_name: str = DEFAULT_MODEL) -> None:
    """Ollama 実行時のよくあるエラーに対して、分かりやすい日本語の対処法を表示する。"""
    if isinstance(err, ollama.ResponseError):
        if err.status_code == 404:
            print(
                f"\n[エラー] モデル '{model_name}' が見つかりません。\n"
                f"次のコマンドでモデルをダウンロードしてください:\n"
                f"  ollama pull {model_name}\n",
                file=sys.stderr,
            )
            return
        print(f"\n[エラー] Ollama API エラー (status={err.status_code}): {err.error}\n", file=sys.stderr)
        return

    # ConnectionError や httpx.ConnectError など、サーバー未起動時のエラー
    err_name = type(err).__name__
    if "Connect" in err_name or isinstance(err, ConnectionError):
        print(
            f"\n[エラー] Ollama サーバー ({OLLAMA_HOST}) に接続できません。\n"
            "以下を確認してください:\n"
            "  1. Ollama がインストールされているか (ollama --version)\n"
            "  2. Ollama アプリが起動しているか（タスクトレイのアイコン、または `ollama serve`）\n",
            file=sys.stderr,
        )
        return

    print(f"\n[エラー] 予期しないエラーが発生しました ({err_name}): {err}\n", file=sys.stderr)


@contextmanager
def ollama_session(model_name: str = DEFAULT_MODEL) -> Iterator[ollama.Client]:
    """Ollama クライアントを提供し、接続エラーやモデル未取得エラーを捕捉して終了するコンテキストマネージャ。"""
    client = get_client()
    try:
        yield client
    except Exception as err:
        handle_ollama_error(err, model_name=model_name)
        sys.exit(1)
