"""Step 3 (Fine-tuning): LoRA アダプターをベースモデルへマージ

Ollama で動かすための GGUF 変換に備え、ベースモデル（FP16/BF16）と
LoRA アダプターを結合して単一のモデルとして `finetune/output/merged_model` に保存します。
"""

import os
import sys
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_MODEL = os.getenv("BASE_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")
BASE_DIR = Path(__file__).resolve().parent
ADAPTER_DIR = Path(os.getenv("OUTPUT_DIR", str(BASE_DIR / "output" / "lora_adapter")))
MERGED_DIR = Path(os.getenv("MERGED_DIR", str(BASE_DIR / "output" / "merged_model")))


def main() -> None:
    if not ADAPTER_DIR.exists():
        print(
            f"[エラー] LoRA アダプターが見つかりません: {ADAPTER_DIR}\n"
            "先に `python finetune/01_train_qlora.py` を実行してください。",
            file=sys.stderr,
        )
        sys.exit(1)

    dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
    print(f"ベースモデルを {dtype} で読み込んでいます: {BASE_MODEL}")

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        torch_dtype=dtype,
        device_map="auto",
    )

    print(f"LoRA アダプターを読み込んでマージしています: {ADAPTER_DIR}")
    peft_model = PeftModel.from_pretrained(base_model, str(ADAPTER_DIR))
    merged_model = peft_model.merge_and_unload()

    MERGED_DIR.mkdir(parents=True, exist_ok=True)
    merged_model.save_pretrained(str(MERGED_DIR), safe_serialization=True)
    tokenizer.save_pretrained(str(MERGED_DIR))

    print(f"\n=== マージ完了！保存先: {MERGED_DIR} ===")
    print("次のステップ: `finetune/README.md` の手順に沿って GGUF 変換と `ollama create` を実行してください。")


if __name__ == "__main__":
    main()
