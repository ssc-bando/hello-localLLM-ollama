"""Step 2 (Fine-tuning): 学習前 (Base) vs 学習後 (LoRA) の回答比較

同じ質問を「元のベースモデル」と「QLoRA 学習済みモデル」の両方に投げかけ、
出力フォーマット（【結論】【手順】【注意点】）や社内知識の定着具合を比較します。
"""

import os
import sys
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

BASE_MODEL = os.getenv("BASE_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")
BASE_DIR = Path(__file__).resolve().parent
ADAPTER_DIR = Path(os.getenv("OUTPUT_DIR", str(BASE_DIR / "output" / "lora_adapter")))

TEST_PROMPTS = [
    "社内VPNに接続するにはどうすればいいですか？",
    "技術書を買いたいのですが、経費精算はどうすればいいですか？",
]


def generate_reply(model: AutoModelForCausalLM, tokenizer: AutoTokenizer, prompt: str) -> str:
    """チャットテンプレートを適用してモデルの回答を生成する。"""
    messages = [
        {"role": "system", "content": "あなたは株式会社ミライテックの社内ITヘルプデスクAIです。"},
        {"role": "user", "content": prompt},
    ]
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=256,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
    generated_ids = outputs[0][inputs["input_ids"].shape[1] :]
    return tokenizer.decode(generated_ids, skip_special_tokens=True).strip()


def main() -> None:
    if not torch.cuda.is_available():
        print("[エラー] CUDA GPU が認識されていません。", file=sys.stderr)
        sys.exit(1)

    if not ADAPTER_DIR.exists():
        print(
            f"[エラー] LoRA アダプターが見つかりません: {ADAPTER_DIR}\n"
            "先に `python finetune/01_train_qlora.py` を実行してください。",
            file=sys.stderr,
        )
        sys.exit(1)

    compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )

    print(f"ベースモデル読み込み中: {BASE_MODEL}")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        quantization_config=bnb_config,
        device_map="auto",
    )
    base_model.eval()

    # 1. 学習前の回答を記録
    before_answers = [generate_reply(base_model, tokenizer, p) for p in TEST_PROMPTS]

    # 2. LoRA アダプターを適用して学習後の回答を生成
    print(f"LoRA アダプター適用中 : {ADAPTER_DIR}\n")
    finetuned_model = PeftModel.from_pretrained(base_model, str(ADAPTER_DIR))
    finetuned_model.eval()

    after_answers = [generate_reply(finetuned_model, tokenizer, p) for p in TEST_PROMPTS]

    # 3. 結果の比較表示
    for idx, prompt in enumerate(TEST_PROMPTS, start=1):
        print("=" * 60)
        print(f"テスト質問 {idx}: {prompt}")
        print("-" * 60)
        print("[学習前 (Base モデル)]")
        print(before_answers[idx - 1])
        print("-" * 60)
        print("[学習後 (QLoRA 適用後)]")
        print(after_answers[idx - 1])
        print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
