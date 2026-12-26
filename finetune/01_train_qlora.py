"""Step 1 (Fine-tuning): QLoRA によるローカル LLM のファインチューニング

NVIDIA GPU 上で 4-bit 量子化 (NF4) + LoRA を組み合わせた QLoRA 学習を実行し、
学習済みの LoRA アダプターを `finetune/output/lora_adapter` に保存します。
"""

import inspect
import os
import sys
from pathlib import Path

import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

# 環境変数でモデルや学習設定を切り替え可能
BASE_MODEL = os.getenv("BASE_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")
BASE_DIR = Path(__file__).resolve().parent
TRAIN_FILE = Path(os.getenv("TRAIN_FILE", str(BASE_DIR / "data" / "train.jsonl")))
OUTPUT_DIR = Path(os.getenv("OUTPUT_DIR", str(BASE_DIR / "output" / "lora_adapter")))
NUM_EPOCHS = int(os.getenv("NUM_EPOCHS", "5"))


def check_gpu() -> torch.dtype:
    """CUDA GPU の利用可否を確認し、最適な計算精度 (bf16/fp16) を返す。"""
    if not torch.cuda.is_available():
        print(
            "[エラー] CUDA 対応の GPU が認識されていません。\n"
            "以下を確認してください:\n"
            "  1. nvidia-smi コマンドで GPU が見えているか\n"
            "  2. CUDA 対応版の PyTorch がインストールされているか\n"
            "     例: pip install torch --index-url https://download.pytorch.org/whl/cu124",
            file=sys.stderr,
        )
        sys.exit(1)

    device_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    use_bf16 = torch.cuda.is_bf16_supported()
    print(f"検出された GPU: {device_name} ({vram_gb:.1f} GB VRAM)")
    print(f"計算精度      : {'bf16' if use_bf16 else 'fp16'}")
    return torch.bfloat16 if use_bf16 else torch.float16


def main() -> None:
    compute_dtype = check_gpu()
    use_bf16 = compute_dtype == torch.bfloat16

    print(f"ベースモデル  : {BASE_MODEL}")
    print(f"学習データ    : {TRAIN_FILE}")
    print(f"出力先        : {OUTPUT_DIR}")
    print(f"エポック数    : {NUM_EPOCHS}\n")

    # 1. 4-bit 量子化 (QLoRA) の設定
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )

    # 2. トークナイザーとベースモデルの読み込み
    print("モデルとトークナイザーを読み込んでいます（初回はダウンロードに数分かかります）...")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        quantization_config=bnb_config,
        device_map="auto",
    )
    model.config.use_cache = False

    # 3. LoRA アダプターの設定（全線形層に適用すると精度が出やすい）
    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )

    # 4. データセットの読み込み (messages 形式の JSONL)
    dataset = load_dataset("json", data_files=str(TRAIN_FILE), split="train")
    print(f"学習データ件数: {len(dataset)} 件\n")

    # 5. 学習ハイパーパラメータ (SFTConfig)
    sft_kwargs = {
        "output_dir": str(OUTPUT_DIR),
        "num_train_epochs": NUM_EPOCHS,
        "per_device_train_batch_size": 1,
        "gradient_accumulation_steps": 4,
        "learning_rate": 2e-4,
        "lr_scheduler_type": "cosine",
        "warmup_ratio": 0.1,
        "logging_steps": 5,
        "save_strategy": "no",
        "bf16": use_bf16,
        "fp16": not use_bf16,
        "optim": "paged_adamw_8bit",
        "report_to": "none",
    }
    # trl のバージョン差異 (max_length vs max_seq_length) を吸収
    sft_sig = inspect.signature(SFTConfig.__init__).parameters
    if "max_length" in sft_sig:
        sft_kwargs["max_length"] = 1024
    elif "max_seq_length" in sft_sig:
        sft_kwargs["max_seq_length"] = 1024

    training_args = SFTConfig(**sft_kwargs)

    # 6. SFTTrainer の構築と学習実行
    trainer_kwargs = {
        "model": model,
        "args": training_args,
        "train_dataset": dataset,
        "peft_config": lora_config,
    }
    trainer_sig = inspect.signature(SFTTrainer.__init__).parameters
    if "processing_class" in trainer_sig:
        trainer_kwargs["processing_class"] = tokenizer
    elif "tokenizer" in trainer_sig:
        trainer_kwargs["tokenizer"] = tokenizer

    trainer = SFTTrainer(**trainer_kwargs)

    print("=== QLoRA 学習を開始します ===")
    trainer.train()

    # 7. LoRA アダプターとトークナイザーの保存
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    trainer.model.save_pretrained(str(OUTPUT_DIR))
    tokenizer.save_pretrained(str(OUTPUT_DIR))

    print(f"\n=== 学習完了！ LoRA アダプターを保存しました: {OUTPUT_DIR} ===")
    print("次のステップ: `python finetune/02_compare_before_after.py` で学習前後の回答を比較してください。")


if __name__ == "__main__":
    main()
