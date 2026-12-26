# Hello Ollama — Python で学ぶ Local LLM 入門

Ollama と Python を使って、ローカル環境で大規模言語モデル（Local LLM）を動かす基礎から応用（ストリーミング・対話・構造化出力・ツール呼び出し・RAG）までをステップバイステップで学ぶサンプル集です。

---

## 1. Ollama のインストール（Windows）

まだ Ollama をインストールしていない場合は、以下のいずれかの方法でインストールしてください。

- **公式サイトのインストーラー（推奨）**: https://ollama.com/download/windows から `OllamaSetup.exe` をダウンロードして実行
- **winget を使う場合**:
  ```powershell
  winget install Ollama.Ollama
  ```

インストール後、新しいターミナル（PowerShell）を開いてバージョン確認ができれば準備完了です。

```powershell
ollama --version
ollama list
```

> **ヒント**: Windows ではインストール後に Ollama が常駐アプリ（タスクトレイ）として自動起動します。もし接続エラーが出る場合は、スタートメニューから Ollama を起動するか、別ターミナルで `ollama serve` を実行してください。

---

## 2. モデルのダウンロード（`ollama pull`）

本リポジトリでは、日本語性能・軽量さ・構造化出力やツール呼び出し対応のバランスが良い **`qwen2.5:3b`** をデフォルトにしています。Step 6 (RAG) では埋め込みモデル **`nomic-embed-text`** も使用します。

```powershell
# チャット・生成用モデル（約 1.9 GB）
ollama pull qwen2.5:3b

# Step 6 (RAG) 用の埋め込みモデル（約 274 MB）
ollama pull nomic-embed-text
```

### PC スペック（RAM / VRAM）に応じたモデル選びの目安

| PC のメモリ / GPU VRAM | おすすめモデル例 | 特徴 |
|---|---|---|
| **8 GB RAM（CPU中心 / 軽め）** | `qwen2.5:1.5b` / `qwen2.5:3b` / `llama3.2:3b` | 軽量・高速。まずはここから始めるのが安心 |
| **16 GB RAM（または VRAM 6〜8 GB）** | `qwen2.5:7b` / `gemma2:9b` / `llama3.1:8b` | 日本語・推論精度が大きく向上 |
| **32 GB+ RAM（または VRAM 12 GB+）** | `qwen2.5:14b` / `qwen2.5-coder:14b` | より高度なコーディング・長文処理向け |

使用するモデルは環境変数 `OLLAMA_MODEL` でいつでも切り替えられます（後述）。

---

## 3. Python 環境のセットアップ

このプロジェクトは Python 3.11 以上を想定しています。仮想環境（`.venv`）を作成して依存パッケージをインストールしてください。

```powershell
# 1. 仮想環境の作成
python -m venv .venv

# 2. 仮想環境の有効化 (PowerShell)
.venv\Scripts\Activate.ps1

# 3. 依存パッケージのインストール
pip install -r requirements.txt
```

> **PowerShell でスクリプト実行エラーが出る場合**:
> `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser` を一度実行してから再度 `Activate.ps1` を試してください。

---

## 4. 学習カリキュラム（Step 1 〜 Step 6）

番号順にスクリプトを実行して、Local LLM の仕組みを順番に体験してください。

| Step | ファイル | 学べること | 実行コマンド |
|---|---|---|---|
| **1** | [src/01_hello_generate.py](src/01_hello_generate.py) | 基本的なテキスト生成、`system`/`user` ロール、`temperature`、推論速度 (tokens/s) の確認 | `python src/01_hello_generate.py` |
| **2** | [src/02_streaming.py](src/02_streaming.py) | `stream=True` によるリアルタイムなストリーミング表示 | `python src/02_streaming.py` |
| **3** | [src/03_chat_history.py](src/03_chat_history.py) | `messages` リストに履歴を蓄積して文脈を保つ対話ループ | `python src/03_chat_history.py` |
| **4** | [src/04_structured_output.py](src/04_structured_output.py) | Pydantic + JSON Schema (`format=...`) を使った厳密な JSON 出力 | `python src/04_structured_output.py` |
| **5** | [src/05_tool_calling.py](src/05_tool_calling.py) | Tool / Function Calling（LLM に Python 関数を呼び出させるループ） | `python src/05_tool_calling.py` |
| **6** | [src/06_simple_rag.py](src/06_simple_rag.py) | `embed()` とコサイン類似度だけで作る最小構成の RAG | `python src/06_simple_rag.py` |

共通設定（デフォルトモデルやエラー時の案内）は [src/config.py](src/config.py) にまとめてあります。

---

## 5. モデルや接続先を切り替える

コードを書き換えずに、環境変数で別のモデルを試すことができます。

```powershell
# 例: 7B モデルで Step 1 を実行する
$env:OLLAMA_MODEL = "qwen2.5:7b"
python src/01_hello_generate.py

# 別のホスト / ポートの Ollama サーバーを使う場合
$env:OLLAMA_HOST = "http://localhost:11434"
```

---

## 6. 次のステップ：ファインチューニング（`finetune/`）

Step 1〜6 を終えたら、モデルのカスタマイズや NVIDIA GPU を使った QLoRA ファインチューニングに挑戦できます。

- **詳細ガイド**: [finetune/README.md](finetune/README.md)
  - **Part A**: `Modelfile` を使った学習不要のカスタマイズ
  - **Part B**: QLoRA による学習 → 学習前後の比較 → アダプターのマージ → Ollama への登録

