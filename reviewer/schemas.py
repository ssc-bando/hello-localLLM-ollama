"""Pydantic structured output schemas and grounding helpers for code review."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class ReviewIssue(BaseModel):
    """Single code review finding."""

    severity: Literal["critical", "high", "medium", "low"]
    category: Literal["bug", "security", "performance", "maintainability", "convention"]
    file: str = Field(description="対象ファイルパス")
    line_hint: str = Field(description="該当行または関数名")
    code_quote: str = Field(description="差分内からそのまま引用したコード断片")
    reason: str = Field(description="問題となる理由（日本語で簡潔に）")
    suggestion: str = Field(description="具体的な修正案（日本語で簡潔に）")
    confidence: Literal["high", "medium", "low"] = Field(
        description="指摘の確信度（high: 確実な欠陥, medium: 可能性が高い, low: 要確認）"
    )


class ReviewReport(BaseModel):
    """Structured review output for a single file diff."""

    issues: list[ReviewIssue] = Field(default_factory=list)


class JudgeResult(BaseModel):
    """Semantic comparison result for evaluation against human review comments."""

    matched: bool = Field(description="人間の指摘と意味的に一致・重複する指摘が含まれるか")
    match_quality: Literal["exact", "partial", "miss"] = Field(
        description="exact: 核心が一致, partial: 関連箇所や一部観点が一致, miss: 不一致"
    )
    brief_reason: str = Field(description="判定理由（1文）")


def _strip_diff_markers(text: str) -> str:
    """Strip leading unified-diff +/- markers from each line for flexible matching."""
    lines: list[str] = []
    for line in text.splitlines():
        if line.startswith(("+++", "---", "@@")):
            continue
        if line.startswith(("+", "-", " ")):
            lines.append(line[1:])
        else:
            lines.append(line)
    return "\n".join(lines)


def is_quote_grounded(quote: str, diff_text: str) -> bool:
    """Return True if `quote` actually appears in `diff_text`."""
    q = quote.strip()
    if not q:
        return False
    if q in diff_text:
        return True

    norm_q = " ".join(q.split())
    norm_diff = " ".join(diff_text.split())
    if norm_q in norm_diff:
        return True

    stripped_q = " ".join(_strip_diff_markers(q).split())
    stripped_diff = " ".join(_strip_diff_markers(diff_text).split())
    return bool(stripped_q) and (stripped_q in stripped_diff)
