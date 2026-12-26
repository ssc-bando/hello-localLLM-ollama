# ファインチューニング・ハンズオン（Windows + NVIDIA GPU）

このディレクトリでは、Ollama を使ったモデルのカスタマイズを **2つの段階** で体験できます。

- **Part A（学習なし・5分）**: `Modelfile` でシステムプロンプトやパラメータを組み込んだ独自モデルを作成する
- **Part B（本格 QLoRA 学習）**: NVIDIA GPU を使って実際にモデルの重み（LoRA アダプター）を学習し、学習前後の比較・マージ・Ollama への取り込みを行う

---

## 前提条件の確認

PowerShell で NVIDIA GPU が認識されているか確認してください。

```powershell
nvidia-smi
```

---

## Part A: `Modelfile` によるお手軽カスタマイズ（学習不要）

まずは重みを学習せずに、既存の `qwen2.5:3b` へ「株式会社ミライテックの社内メンター」という人格と3セクション出力形式（`【結論】【手順】【注意点】`）を組み込んだモデルを作成します。

```powershell
# 1. Modelfile からカスタムモデルを作成
ollama create my-mentor -f finetune/Modelfile.prompt_custom

# 2. 登録されたか確認
ollama list

# 3. 既存のサンプルスクリプトでそのまま動かしてみる
$env:OLLAMA_MODEL = "my-mentor"
python src/01_hello_generate.py
```

---

## Part B: QLoRA ファインチューニング実践（NVIDIA GPU）

[data/train.jsonl](data/train.jsonl)（株式会社ミライテックの社内ITヘルプデスク用データ 20件）を使って、モデルに社内知識と回答フォーマットを実際に学習させます。

### 1. 学習用 Python パッケージのインストール

仮想環境（`.venv`）を有効化した状態で、**先に CUDA 対応版の PyTorch** をインストールし、そのあと学習用ライブラリをインストールします。

```powershell
.venv\Scripts\Activate.ps1

# 1. CUDA 12.4 対応版 PyTorch のインストール（公式サイトで環境に合わせたコマンドも確認可）
pip install torch --index-url https://download.pytorch.org/whl/cu124

# 2. 学習用ライブラリ (transformers / peft / trl / bitsandbytes 等) のインストール
pip install -r finetune/requirements-finetune.txt
```

> **VRAM の目安**: デフォルトの `Qwen/Qwen2.5-1.5B-Instruct` は **VRAM 8GB** 程度の GPU でも動作します。VRAM が 12GB〜16GB 以上ある場合は `$env:BASE_MODEL = "Qwen/Qwen2.5-3B-Instruct"` に切り替えて試せます。

### 2. QLoRA 学習の実行

```powershell
python finetune/01_train_qlora.py
```

- 初回実行時は Hugging Face からベースモデルが自動ダウンロードされます。
- 学習が完了すると、`finetune/output/lora_adapter/` に LoRA アダプターが保存されます。

### 3. 学習前後の回答を比較する

```powershell
python finetune/02_compare_before_after.py
```

同じ社内ITの質問に対して、**Base モデル（学習前）** と **QLoRA 適用後（学習後）** の出力が並べて表示され、社内固有のルールや `【結論】【手順】【注意点】` 形式が定着したことを確認できます。

### 4. LoRA アダプターのマージ

Ollama で動かすために、ベースモデルと LoRA アダプターを1つのモデルに結合します。

```powershell
python finetune/03_merge_adapter.py
```

実行後、`finetune/output/merged_model/` にマージ済みモデルが出力されます。

### 5. GGUF 変換と Ollama への登録

Ollama は Hugging Face 形式（`.safetensors`）をそのままでは読めないため、**GGUF 形式** に変換して登録します。

```powershell
# 例: llama.cpp を別フォルダにクローンして変換スクリプトを使う場合
git clone https://github.com/ggerganov/llama.cpp.git
pip install -r llama.cpp/requirements/requirements-convert_hf_to_gguf.txt

# HF形式 -> GGUF (F16) へ変換
python llama.cpp/convert_hf_to_gguf.py finetune/output/merged_model --outfile finetune/output/my-finetuned-f16.gguf

# (推奨) llama-quantize で Q4_K_M に量子化して軽量化する場合
# llama-quantize finetune/output/my-finetuned-f16.gguf finetune/output/my-finetuned-q4_k_m.gguf Q4_K_M
```

> `llama-quantize` を使わずに F16 のまま試す場合は、[Modelfile.finetuned](Modelfile.finetuned) の `FROM` 行を `./output/my-finetuned-f16.gguf` に書き換えてください。

GGUF ファイルの準備ができたら、`ollama create` で登録し、既存の `src/` スクリプトから呼び出せます。

```powershell
ollama create my-finetuned -f finetune/Modelfile.finetuned

$env:OLLAMA_MODEL = "my-finetuned"
python src/03_chat_history.py
```

---

## VRAM が不足する（OutOfMemoryError）場合の対処

1. **より小さいモデルを使う**: `$env:BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"`
2. **エポック数を減らして試す**: `$env:NUM_EPOCHS = "3"`
3. [01_train_qlora.py](01_train_qlora.py) 内の `max_length` を `1024` → `512` に下げる
