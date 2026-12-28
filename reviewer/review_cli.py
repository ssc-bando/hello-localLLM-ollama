"""Phase 1: Minimal CLI code reviewer using Ollama structured outputs."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import ollama
from pydantic import ValidationError

from reviewer.config import OLLAMA_HOST, OLLAMA_MODEL
from reviewer.diff_utils import FileDiff, get_git_diff, parse_unified_diff_by_file
from reviewer.schemas import ReviewReport, is_quote_grounded

DEFAULT_NUM_CTX = 8192
DEFAULT_NUM_PREDICT = 1024
DEFAULT_TEMPERATURE = 0.1
DEFAULT_TIMEOUT = 120.0

SYSTEM_PROMPT = """あなたは経験豊富な C / C++ および Python のシニアソフトウェアエンジニアです。
提示された unified diff のみを対象にコードレビューを行い、指定された JSON スキーマに従って日本語で出力してください。

レビュー方針:
- バグ、メモリ/リソースリーク（fopen/fclose, new[]/delete[], 未クローズのファイルやDB接続等）、ポインタ・境界値エラー・未定義動作、例外処理の欠陥、セキュリティ脆弱性のみを指摘してください。
- フォーマッティング、命名の好み、clang-tidy / ruff 等の Linter で検出可能なスタイル指摘は行わないでください。
- `code_quote` には差分内に実際に存在するコード断片をそのまま引用してください。
- `confidence` は「high: 確実な欠陥」「medium: バグやリスクの可能性が高い」「low: 要確認」で正確に区別してください。
- 重要度の高いものを最大 5 件までに絞り、明確な欠陥が見当たらない場合は `{"issues": []}` を返してください。"""


def review_diff(
    client: ollama.Client,
    file_path: str,
    language: str,
    diff_text: str,
    model: str = OLLAMA_MODEL,
    num_ctx: int = DEFAULT_NUM_CTX,
    num_predict: int = DEFAULT_NUM_PREDICT,
    temperature: float = DEFAULT_TEMPERATURE,
    extra_context: str = "",
) -> tuple[ReviewReport, dict[str, Any]]:
    """Review a single file diff and return (ReviewReport, metrics_dict)."""
    user_prompt = f"対象ファイル: `{file_path}` (言語: {language})\n"
    if extra_context:
        user_prompt += f"\n{extra_context.strip()}\n"
    user_prompt += f"\n以下の unified diff をレビューしてください:\n\n```diff\n{diff_text}\n```"

    t0 = time.perf_counter()
    try:
        response = client.chat(
            model=model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            format=ReviewReport.model_json_schema(),
            options={
                "num_ctx": num_ctx,
                "num_predict": num_predict,
                "temperature": temperature,
            },
        )
        elapsed = time.perf_counter() - t0
    except Exception as err:
        elapsed = time.perf_counter() - t0
        return ReviewReport(), {
            "elapsed_sec": elapsed,
            "prompt_eval_count": 0,
            "prompt_tok_per_sec": 0.0,
            "eval_count": 0,
            "gen_tok_per_sec": 0.0,
            "parse_ok": False,
            "error": f"{type(err).__name__}: {err}",
        }

    p_cnt = getattr(response, "prompt_eval_count", 0) or 0
    p_dur = getattr(response, "prompt_eval_duration", 0) or 0
    e_cnt = getattr(response, "eval_count", 0) or 0
    e_dur = getattr(response, "eval_duration", 0) or 0
    p_tps = (p_cnt / (p_dur / 1e9)) if p_dur > 0 else 0.0
    e_tps = (e_cnt / (e_dur / 1e9)) if e_dur > 0 else 0.0

    raw_content = response.message.content or ""
    try:
        report = ReviewReport.model_validate_json(raw_content)
        parse_ok = True
        error_msg = ""
    except ValidationError as err:
        report = ReviewReport()
        parse_ok = False
        error_msg = f"ValidationError: {err.error_count()} errors"

    return report, {
        "elapsed_sec": elapsed,
        "prompt_eval_count": p_cnt,
        "prompt_tok_per_sec": p_tps,
        "eval_count": e_cnt,
        "gen_tok_per_sec": e_tps,
        "parse_ok": parse_ok,
        "error": error_msg,
    }


def format_markdown_report(results: list[dict[str, Any]], model: str) -> str:
    """Format per-file review results as a readable Markdown report."""
    total_issues = sum(len(r["issues"]) for r in results)
    lines = [
        f"# Local LLM コードレビュー結果 (`{model}`)",
        "",
        f"- 対象ファイル数: **{len(results)}** / 検出指摘数: **{total_issues}**",
        "",
    ]
    for r in results:
        lines.append(f"## `{r['file_path']}` ({r['language']})")
        m = r["metrics"]
        lines.append(
            f"- 推論時間: {m['elapsed_sec']:.2f}s "
            f"(gen: {m['gen_tok_per_sec']:.1f} tok/s, parse_ok={m['parse_ok']})"
        )
        if m.get("error"):
            lines.append(f"- **[エラー]** {m['error']}")
        if not r["issues"]:
            lines.append("- 指摘なし")
            lines.append("")
            continue
        for idx, issue in enumerate(r["issues"], start=1):
            grounded_tag = "実在確認済み" if issue["grounded"] else "引用未一致"
            lines.extend(
                [
                    f"### {idx}. [{issue['severity'].upper()}] {issue['category']} "
                    f"(confidence: `{issue['confidence']}`, {grounded_tag})",
                    f"- **箇所**: `{issue['line_hint']}`",
                    f"- **引用**: `{issue['code_quote'].strip()}`",
                    f"- **理由**: {issue['reason']}",
                    f"- **修正案**: {issue['suggestion']}",
                    "",
                ]
            )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Local LLM CLI code reviewer (Phase 1 baseline).")
    parser.add_argument("--staged", action="store_true", help="Review staged git diff (--cached)")
    parser.add_argument("--range", dest="diff_range", default=None, help="Git diff range (e.g. HEAD~1..HEAD)")
    parser.add_argument("--diff-file", type=Path, default=None, help="Path to unified diff file")
    parser.add_argument("--repo", type=Path, default=Path("."), help="Git repository path")
    parser.add_argument("--model", default=OLLAMA_MODEL)
    parser.add_argument("--host", default=OLLAMA_HOST)
    parser.add_argument("--format", choices=("markdown", "json"), default="markdown")
    parser.add_argument("--num-predict", type=int, default=DEFAULT_NUM_PREDICT)
    parser.add_argument("--max-lines", type=int, default=500)
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT)
    args = parser.parse_args()

    try:
        if args.diff_file is not None:
            raw_diff = args.diff_file.read_text(encoding="utf-8", errors="replace")
        else:
            raw_diff = get_git_diff(args.repo, staged=args.staged, diff_range=args.diff_range)
    except Exception as err:
        print(f"[エラー] 差分の取得に失敗しました: {err}", file=sys.stderr)
        sys.exit(1)

    file_diffs: list[FileDiff] = parse_unified_diff_by_file(
        raw_diff, max_lines_per_file=args.max_lines, target_only=True
    )
    if not file_diffs:
        print("レビュー対象の C / C++ / Python 差分が見つかりませんでした。")
        return

    client = ollama.Client(host=args.host, timeout=args.timeout)
    try:
        client.list()
    except Exception as err:
        print(f"[エラー] Ollama ({args.host}) に接続できません: {err}", file=sys.stderr)
        sys.exit(1)

    results: list[dict[str, Any]] = []
    for fd in file_diffs:
        report, metrics = review_diff(
            client=client,
            file_path=fd.file_path,
            language=fd.language,
            diff_text=fd.diff_text,
            model=args.model,
            num_predict=args.num_predict,
        )
        issues_with_grounding = []
        for issue in report.issues:
            d = issue.model_dump()
            d["grounded"] = is_quote_grounded(issue.code_quote, fd.diff_text)
            issues_with_grounding.append(d)
        results.append(
            {
                "file_path": fd.file_path,
                "language": fd.language,
                "line_count": fd.line_count,
                "truncated": fd.truncated,
                "issues": issues_with_grounding,
                "metrics": metrics,
            }
        )

    if args.format == "json":
        print(json.dumps({"model": args.model, "results": results}, ensure_ascii=False, indent=2))
    else:
        print(format_markdown_report(results, args.model))


if __name__ == "__main__":
    main()
