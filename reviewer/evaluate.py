"""Phase 1/2: Evaluate the code reviewer against `eval_cases.jsonl`."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import ollama

from reviewer.config import OLLAMA_HOST, OLLAMA_MODEL, REVIEWER_DATA_DIR
from reviewer.review_cli import DEFAULT_NUM_PREDICT, DEFAULT_TIMEOUT, review_diff
from reviewer.schemas import JudgeResult, ReviewIssue, is_quote_grounded

JUDGE_SYSTEM_PROMPT = """あなたはコードレビュー評価の公平な審査員です。
「過去の人間のレビュー指摘」と「AIが出力したレビュー指摘一覧」を比較し、
AIの指摘の中に人間の指摘と意味的に一致・重複するものがあるかを判定してください。

判定基準:
- exact: 問題の本質（バグ・リーク・仕様不備・修正方針）が一致している
- partial: 同じコード箇所や関連するリスクに触れているが、核心が少しずれている・抽象的
- miss: 全く別の無関係な指摘しかしていない"""


def judge_semantic_match(
    client: ollama.Client,
    model: str,
    human_comment: str,
    issues: list[ReviewIssue],
    language: str,
) -> JudgeResult:
    """Use local LLM to judge whether AI issues match a human review comment."""
    if not issues:
        return JudgeResult(matched=False, match_quality="miss", brief_reason="AIの指摘が0件")

    ai_summary = "\n".join(
        f"- [{i.severity}/{i.category}] ({i.line_hint}) {i.reason} -> {i.suggestion}"
        for i in issues
    )
    prompt = (
        f"言語: {language}\n\n"
        f"【人間の過去指摘】\n{human_comment}\n\n"
        f"【AIの指摘一覧】\n{ai_summary}\n\n"
        "AIの指摘一覧に人間の過去指摘と一致するものが含まれるか判定してください。"
    )
    try:
        resp = client.chat(
            model=model,
            messages=[
                {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            format=JudgeResult.model_json_schema(),
            options={"num_ctx": 4096, "num_predict": 256, "temperature": 0.0},
        )
        return JudgeResult.model_validate_json(resp.message.content)
    except Exception as err:
        return JudgeResult(
            matched=False,
            match_quality="miss",
            brief_reason=f"Judgeエラー: {type(err).__name__}",
        )


def load_eval_cases(path: Path) -> list[dict[str, Any]]:
    """Load JSONL evaluation cases."""
    cases: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if stripped:
                cases.append(json.loads(stripped))
    return cases


def compute_summary(
    records: list[dict[str, Any]],
    model: str,
    eval_file: Path,
    use_judge: bool,
    total_wall_sec: float,
) -> dict[str, Any]:
    """Compute aggregate-only evaluation metrics (no raw code or comments)."""
    positives = [r for r in records if r["expected_issues"] > 0]
    negatives = [r for r in records if r["expected_issues"] == 0]

    parse_ok_cnt = sum(1 for r in records if r["metrics"]["parse_ok"])
    error_cnt = sum(1 for r in records if r["metrics"]["error"])

    pos_detected = sum(1 for r in positives if len(r["issues"]) > 0)
    neg_fp_all = sum(1 for r in negatives if len(r["issues"]) > 0)
    neg_fp_high = sum(
        1
        for r in negatives
        if any(i["severity"] in ("critical", "high") for i in r["issues"])
    )
    neg_fp_grounded = sum(
        1 for r in negatives if any(i["grounded"] for i in r["issues"])
    )

    all_issues = [i for r in records for i in r["issues"]]
    grounded_issues = sum(1 for i in all_issues if i["grounded"])

    by_lang: dict[str, dict[str, Any]] = {}
    lang_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        lang_groups[r["language"]].append(r)

    for lang, items in sorted(lang_groups.items()):
        l_pos = [x for x in items if x["expected_issues"] > 0]
        l_neg = [x for x in items if x["expected_issues"] == 0]
        l_exact = sum(1 for x in l_pos if x["judge"]["match_quality"] == "exact")
        l_part = sum(1 for x in l_pos if x["judge"]["match_quality"] == "partial")
        by_lang[lang] = {
            "total": len(items),
            "pos_count": len(l_pos),
            "pos_detected": sum(1 for x in l_pos if len(x["issues"]) > 0),
            "pos_exact": l_exact if use_judge else None,
            "pos_partial": l_part if use_judge else None,
            "pos_recall_exact_or_partial": (
                round((l_exact + l_part) / len(l_pos), 4) if use_judge and l_pos else None
            ),
            "neg_count": len(l_neg),
            "neg_fp": sum(1 for x in l_neg if len(x["issues"]) > 0),
        }

    latencies = [r["metrics"]["elapsed_sec"] for r in records]
    gen_tps = [r["metrics"]["gen_tok_per_sec"] for r in records if r["metrics"]["gen_tok_per_sec"] > 0]
    prompt_tps = [
        r["metrics"]["prompt_tok_per_sec"] for r in records if r["metrics"]["prompt_tok_per_sec"] > 0
    ]

    exact_cnt = sum(1 for r in positives if r["judge"]["match_quality"] == "exact")
    partial_cnt = sum(1 for r in positives if r["judge"]["match_quality"] == "partial")

    return {
        "model": model,
        "eval_file": str(eval_file),
        "use_judge": use_judge,
        "total_cases": len(records),
        "positive_cases": len(positives),
        "negative_cases": len(negatives),
        "parse_ok_count": parse_ok_cnt,
        "parse_ok_rate": round(parse_ok_cnt / len(records), 4) if records else 0.0,
        "error_count": error_cnt,
        "positive_detection_count": pos_detected,
        "positive_detection_rate": round(pos_detected / len(positives), 4) if positives else 0.0,
        "semantic_recall_exact": exact_cnt if use_judge else None,
        "semantic_recall_partial": partial_cnt if use_judge else None,
        "semantic_recall_rate": (
            round((exact_cnt + partial_cnt) / len(positives), 4)
            if use_judge and positives
            else None
        ),
        "negative_fp_count": neg_fp_all,
        "negative_fp_rate": round(neg_fp_all / len(negatives), 4) if negatives else 0.0,
        "negative_fp_high_critical_count": neg_fp_high,
        "negative_fp_grounded_count": neg_fp_grounded,
        "total_issues_reported": len(all_issues),
        "grounded_issues_count": grounded_issues,
        "grounding_rate": round(grounded_issues / len(all_issues), 4) if all_issues else 0.0,
        "severity_dist": dict(Counter(i["severity"] for i in all_issues)),
        "category_dist": dict(Counter(i["category"] for i in all_issues)),
        "confidence_dist": dict(Counter(i["confidence"] for i in all_issues)),
        "by_language": by_lang,
        "total_wall_sec": round(total_wall_sec, 2),
        "mean_sec_per_case": round(statistics.mean(latencies), 2) if latencies else 0.0,
        "median_sec_per_case": round(statistics.median(latencies), 2) if latencies else 0.0,
        "mean_gen_tok_per_sec": round(statistics.mean(gen_tps), 2) if gen_tps else 0.0,
        "mean_prompt_tok_per_sec": round(statistics.mean(prompt_tps), 2) if prompt_tps else 0.0,
    }


def main() -> None:
    default_logs = Path(__file__).resolve().parent / "logs"
    parser = argparse.ArgumentParser(description="Evaluate code reviewer against eval_cases.jsonl.")
    parser.add_argument("--eval-file", type=Path, default=REVIEWER_DATA_DIR / "eval_cases.jsonl")
    parser.add_argument("--output", type=Path, default=default_logs / "eval_phase1_baseline.json")
    parser.add_argument("--summary-output", type=Path, default=default_logs / "eval_phase1_summary.json")
    parser.add_argument("--model", default=OLLAMA_MODEL)
    parser.add_argument("--host", default=OLLAMA_HOST)
    parser.add_argument("--num-predict", type=int, default=DEFAULT_NUM_PREDICT)
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--no-judge", action="store_true")
    args = parser.parse_args()

    if not args.eval_file.exists():
        print(f"[エラー] 評価ファイルが見つかりません: {args.eval_file}", file=sys.stderr)
        sys.exit(1)

    cases = load_eval_cases(args.eval_file)
    if args.limit > 0:
        cases = cases[: args.limit]

    client = ollama.Client(host=args.host, timeout=args.timeout)
    try:
        client.list()
    except Exception as err:
        print(f"[エラー] Ollama ({args.host}) に接続できません: {err}", file=sys.stderr)
        sys.exit(1)

    use_judge = not args.no_judge
    print(f"評価開始: {len(cases)} 件 | モデル: {args.model} | Judge: {use_judge}")

    t_wall0 = time.perf_counter()
    records: list[dict[str, Any]] = []

    for idx, case in enumerate(cases, start=1):
        diff_text = case["diff_hunk"]
        report, metrics = review_diff(
            client=client,
            file_path=case["file_path"],
            language=case["language"],
            diff_text=diff_text,
            model=args.model,
            num_predict=args.num_predict,
        )
        issues_dicts = []
        for issue in report.issues:
            d = issue.model_dump()
            d["grounded"] = is_quote_grounded(issue.code_quote, diff_text)
            issues_dicts.append(d)

        if case["expected_issues"] > 0 and use_judge:
            judge_res = judge_semantic_match(
                client=client,
                model=args.model,
                human_comment=case["comment"],
                issues=report.issues,
                language=case["language"],
            )
        else:
            judge_res = JudgeResult(matched=False, match_quality="miss", brief_reason="N/A")

        grounded_cnt = sum(1 for i in issues_dicts if i["grounded"])
        judge_label = judge_res.match_quality if (case["expected_issues"] > 0 and use_judge) else "-"
        print(
            f"[{idx}/{len(cases)}] id={case['id']} lang={case['language']} "
            f"exp={case['expected_issues']} issues={len(issues_dicts)} "
            f"grounded={grounded_cnt}/{len(issues_dicts)} judge={judge_label} "
            f"({metrics['elapsed_sec']:.1f}s, {metrics['gen_tok_per_sec']:.1f} tok/s)"
            + (f" ERR={metrics['error']}" if metrics["error"] else "")
        )

        records.append(
            {
                "id": case["id"],
                "project": case["project"],
                "mr_iid": case["mr_iid"],
                "file_path": case["file_path"],
                "language": case["language"],
                "expected_issues": case["expected_issues"],
                "issues": issues_dicts,
                "judge": judge_res.model_dump(),
                "metrics": metrics,
            }
        )

    total_wall = time.perf_counter() - t_wall0
    summary = compute_summary(records, args.model, args.eval_file, use_judge, total_wall)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.summary_output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps({"summary": summary, "records": records}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    args.summary_output.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print("\n=== 評価サマリー ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
