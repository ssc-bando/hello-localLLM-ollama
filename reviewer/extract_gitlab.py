"""Phase 0: Extract, cleanse, and split past review data from GitLab.

Fetches resolved thread-root DiffNotes and pre-fix MR version diff hunks from
GitLab (excluding training/learning repositories), masks potential secrets,
adds clean merged MRs as negative evaluation cases, and performs an MR-disjoint
stratified split into RAG knowledge and Eval datasets.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from reviewer.config import (
    DEFAULT_EXCLUDED_PROJECTS,
    GITLAB_TOKEN,
    GITLAB_URL,
    REVIEWER_DATA_DIR,
    TARGET_EXTENSIONS,
)

NOISE_COMMENT_RE = re.compile(
    r"^(lgtm|ok|okay|done|fixed|thx|thanks|thank you|了解|了解です|承知|承知しました|"
    r"確認しました|修正しました|対応しました|ありがとうございます|ありがとうございました)[!！。\.\s]*$",
    re.IGNORECASE,
)

SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"glpat-[A-Za-z0-9._-]{10,}"), "[MASKED_GITLAB_TOKEN]"),
    (re.compile(r"rbp_[A-Za-z0-9]{20,}"), "[MASKED_RB_TOKEN]"),
    (re.compile(r"gh[pousr]_[A-Za-z0-9]{20,}"), "[MASKED_GH_TOKEN]"),
    (re.compile(r"AKIA[0-9A-Z]{16}"), "[MASKED_AWS_KEY]"),
    (
        re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----"),
        "[MASKED_PRIVATE_KEY]",
    ),
    (
        re.compile(r"(?i)\b(password|passwd|pwd|secret|api_key|token)\s*([:=])\s*(['\"]?)[^\s'\",;]{4,}\3"),
        r"\1\2\3[MASKED_SECRET]\3",
    ),
)

HUNK_HEADER_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


def mask_secrets(text: str) -> str:
    """Mask common token, key, and password patterns in text."""
    masked = text
    for pattern, repl in SECRET_PATTERNS:
        masked = pattern.sub(repl, masked)
    return masked


def is_excluded_project(path_with_ns: str, excludes: tuple[str, ...]) -> bool:
    """Return True if project matches an exact name or trailing-slash prefix."""
    for rule in excludes:
        if rule.endswith("/") and path_with_ns.startswith(rule):
            return True
        if path_with_ns == rule:
            return True
    return False


def detect_language(file_path: str) -> str | None:
    """Return normalized language ('c', 'cpp', 'python') or None if out of scope."""
    _, ext = os.path.splitext(file_path)
    return TARGET_EXTENSIONS.get(ext.lower())


def is_noise_comment(text: str, min_len: int) -> bool:
    """Return True if comment is too short or a trivial acknowledgement."""
    stripped = text.strip()
    if len(stripped) < min_len:
        return True
    return bool(NOISE_COMMENT_RE.match(stripped))


def extract_target_hunk(
    diff_text: str,
    new_line: int | None,
    old_line: int | None,
    max_lines: int = 120,
    window: int = 25,
) -> tuple[str, bool]:
    """Extract the unified diff hunk containing the target line.

    If the matched hunk exceeds `max_lines`, slices a +/-`window` line window
    around the target line while keeping the `@@ ... @@` header.
    """
    if not diff_text.strip():
        return "", False

    lines = diff_text.splitlines()
    hunks: list[list[str]] = []
    current: list[str] = []
    for line in lines:
        if line.startswith("@@ "):
            if current:
                hunks.append(current)
            current = [line]
        elif current:
            current.append(line)
    if current:
        hunks.append(current)

    for hunk in hunks:
        header = hunk[0]
        m = HUNK_HEADER_RE.match(header)
        if not m:
            continue
        cur_old = int(m.group(1))
        cur_new = int(m.group(3))

        matched_idx: int | None = None
        for idx, body_line in enumerate(hunk[1:], start=1):
            if body_line.startswith("\\"):
                continue
            prefix = body_line[:1]
            if prefix == "-":
                if old_line is not None and cur_old == old_line:
                    matched_idx = idx
                    break
                cur_old += 1
            elif prefix == "+":
                if new_line is not None and cur_new == new_line:
                    matched_idx = idx
                    break
                cur_new += 1
            else:
                if (new_line is not None and cur_new == new_line) or (
                    old_line is not None and cur_old == old_line
                ):
                    matched_idx = idx
                    break
                cur_old += 1
                cur_new += 1

        if matched_idx is not None:
            if len(hunk) <= max_lines:
                return "\n".join(hunk), True
            start = max(1, matched_idx - window)
            end = min(len(hunk), matched_idx + window + 1)
            sliced = [header] + hunk[start:end]
            return "\n".join(sliced), True

    return "\n".join(lines[:max_lines]), False


class GitLabClient:
    """Minimal read-only GitLab REST API v4 client with per-MR caching."""

    def __init__(self, base_url: str, token: str) -> None:
        self.base_url = base_url.rstrip("/") + "/api/v4"
        self.headers = {"Accept": "application/json", "PRIVATE-TOKEN": token}
        self._versions_cache: dict[tuple[int, int], list[dict[str, Any]]] = {}
        self._version_detail_cache: dict[tuple[int, int, int], dict[str, Any]] = {}
        self._mr_diffs_cache: dict[tuple[int, int], list[dict[str, Any]]] = {}
        self._compare_cache: dict[tuple[int, str, str], list[dict[str, Any]]] = {}

    def get_json(self, path: str) -> tuple[Any, dict[str, str]]:
        req = urllib.request.Request(self.base_url + path, headers=self.headers)
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return data, dict(resp.headers)

    def get_paginated(self, path: str, max_pages: int = 50) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        sep = "&" if "?" in path else "?"
        for page in range(1, max_pages + 1):
            data, headers = self.get_json(f"{path}{sep}per_page=100&page={page}")
            if not isinstance(data, list) or not data:
                break
            items.extend(data)
            next_page = headers.get("X-Next-Page") or headers.get("x-next-page") or ""
            if not next_page:
                break
        return items

    def get_versions(self, pid: int, iid: int) -> list[dict[str, Any]]:
        key = (pid, iid)
        if key not in self._versions_cache:
            self._versions_cache[key] = self.get_paginated(
                f"/projects/{pid}/merge_requests/{iid}/versions"
            )
        return self._versions_cache[key]

    def get_version_detail(self, pid: int, iid: int, vid: int) -> dict[str, Any]:
        key = (pid, iid, vid)
        if key not in self._version_detail_cache:
            data, _ = self.get_json(
                f"/projects/{pid}/merge_requests/{iid}/versions/{vid}"
            )
            self._version_detail_cache[key] = data
        return self._version_detail_cache[key]

    def get_mr_diffs(self, pid: int, iid: int) -> list[dict[str, Any]]:
        key = (pid, iid)
        if key not in self._mr_diffs_cache:
            self._mr_diffs_cache[key] = self.get_paginated(
                f"/projects/{pid}/merge_requests/{iid}/diffs"
            )
        return self._mr_diffs_cache[key]

    def get_compare_diffs(self, pid: int, base_sha: str, head_sha: str) -> list[dict[str, Any]]:
        key = (pid, base_sha, head_sha)
        if key not in self._compare_cache:
            q_from = urllib.parse.quote(base_sha, safe="")
            q_to = urllib.parse.quote(head_sha, safe="")
            data, _ = self.get_json(f"/projects/{pid}/repository/compare?from={q_from}&to={q_to}")
            self._compare_cache[key] = data.get("diffs", []) if isinstance(data, dict) else []
        return self._compare_cache[key]


def find_file_diff(diffs: list[dict[str, Any]], new_path: str, old_path: str) -> str | None:
    """Locate diff string matching new_path or old_path."""
    for d in diffs:
        if new_path and d.get("new_path") == new_path:
            return d.get("diff") or ""
        if old_path and d.get("old_path") == old_path:
            return d.get("diff") or ""
    return None


def resolve_diff_for_position(
    client: GitLabClient,
    pid: int,
    iid: int,
    pos: dict[str, Any],
) -> tuple[str | None, str]:
    """Retrieve pre-fix diff for a DiffNote position.

    Priority:
      1. MR version whose head_commit_sha == pos.head_sha
      2. Repository compare(base_sha..head_sha)
      3. Latest MR diffs
    """
    new_path = pos.get("new_path") or ""
    old_path = pos.get("old_path") or ""
    head_sha = pos.get("head_sha") or ""
    base_sha = pos.get("base_sha") or ""

    if head_sha:
        try:
            for ver in client.get_versions(pid, iid):
                if ver.get("head_commit_sha") == head_sha:
                    detail = client.get_version_detail(pid, iid, ver["id"])
                    diff_text = find_file_diff(detail.get("diffs", []), new_path, old_path)
                    if diff_text is not None:
                        return diff_text, "mr_version"
        except Exception:
            pass

    if base_sha and head_sha:
        try:
            comp_diffs = client.get_compare_diffs(pid, base_sha, head_sha)
            diff_text = find_file_diff(comp_diffs, new_path, old_path)
            if diff_text is not None:
                return diff_text, "compare"
        except Exception:
            pass

    try:
        mr_diffs = client.get_mr_diffs(pid, iid)
        diff_text = find_file_diff(mr_diffs, new_path, old_path)
        if diff_text is not None:
            return diff_text, "mr_latest"
    except Exception:
        pass

    return None, "missing"


def split_mr_grouped(
    positives: list[dict[str, Any]],
    eval_ratio: float,
    max_eval_pos: int,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split positive cases by (project, mr_iid) so no MR leaks across splits."""
    groups: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for item in positives:
        groups[(item["project"], item["mr_iid"])].append(item)

    by_lang: dict[str, list[tuple[str, int]]] = defaultdict(list)
    for mr_key, items in groups.items():
        lang_counts = Counter(x["language"] for x in items)
        primary_lang = lang_counts.most_common(1)[0][0]
        by_lang[primary_lang].append(mr_key)

    rng = random.Random(seed)
    for keys in by_lang.values():
        rng.shuffle(keys)

    target_eval = min(max(1, round(len(positives) * eval_ratio)), max_eval_pos)
    eval_keys: set[tuple[str, int]] = set()
    eval_count = 0

    # Round-robin across languages while respecting per-language ~eval_ratio
    lang_targets = {
        lang: max(1, round(sum(len(groups[k]) for k in keys) * eval_ratio))
        for lang, keys in by_lang.items()
    }
    lang_current: dict[str, int] = defaultdict(int)

    progressed = True
    while eval_count < target_eval and progressed:
        progressed = False
        for lang in sorted(by_lang):
            if eval_count >= target_eval:
                break
            if lang_current[lang] >= lang_targets[lang]:
                continue
            for mr_key in by_lang[lang]:
                if mr_key in eval_keys:
                    continue
                size = len(groups[mr_key])
                # Avoid a single huge MR blowing past target_eval if other MRs exist
                if eval_count > 0 and eval_count + size > target_eval + 3:
                    continue
                eval_keys.add(mr_key)
                eval_count += size
                lang_current[lang] += size
                progressed = True
                break

    rag_items: list[dict[str, Any]] = []
    eval_items: list[dict[str, Any]] = []
    for mr_key, items in groups.items():
        if mr_key in eval_keys:
            eval_items.extend(items)
        else:
            rag_items.extend(items)

    return rag_items, eval_items


def collect_negative_cases(
    client: GitLabClient,
    clean_mrs: list[dict[str, Any]],
    proj_map: dict[int, str],
    negative_count: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Collect clean merged file diffs (zero human comments) as negative eval cases."""
    rng = random.Random(seed)
    candidates = list(clean_mrs)
    rng.shuffle(candidates)

    by_lang: dict[str, list[dict[str, Any]]] = defaultdict(list)
    per_lang_cap = max(3, (negative_count + 2) // 3)
    total = 0

    for mr in candidates:
        if total >= negative_count:
            break
        pid = mr["project_id"]
        iid = mr["iid"]
        pname = proj_map[pid]
        try:
            diffs = client.get_mr_diffs(pid, iid)
        except Exception:
            continue

        picked_for_mr = False
        for d in diffs:
            if d.get("deleted_file") or d.get("generated_file"):
                continue
            fpath = d.get("new_path") or d.get("old_path") or ""
            lang = detect_language(fpath)
            if lang is None:
                continue
            if len(by_lang[lang]) >= per_lang_cap and total < negative_count - 2:
                continue
            diff_text = d.get("diff") or ""
            line_cnt = len(diff_text.splitlines())
            if not (10 <= line_cnt <= 150):
                continue

            by_lang[lang].append(
                {
                    "id": f"gl-neg-{pid}-{iid}-{len(by_lang[lang]) + 1}",
                    "source": "gitlab",
                    "project": pname,
                    "mr_iid": iid,
                    "mr_state": mr.get("state", "merged"),
                    "file_path": fpath,
                    "language": lang,
                    "old_line": None,
                    "new_line": None,
                    "diff_source": "mr_latest",
                    "hunk_matched": True,
                    "diff_hunk": mask_secrets(diff_text),
                    "comment": "",
                    "resolved": None,
                    "thread_length": 0,
                    "created_at": mr.get("created_at", ""),
                    "expected_issues": 0,
                }
            )
            total += 1
            picked_for_mr = True
            break
        if not picked_for_mr:
            continue

    negatives: list[dict[str, Any]] = []
    for lang in sorted(by_lang):
        negatives.extend(by_lang[lang])
    return negatives[:negative_count]


def write_jsonl(path: Path, items: list[dict[str, Any]]) -> None:
    """Write list of dicts as UTF-8 JSONL."""
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract GitLab review data for RAG and evaluation.")
    parser.add_argument("--gitlab-url", default=GITLAB_URL)
    parser.add_argument("--output-dir", type=Path, default=REVIEWER_DATA_DIR)
    parser.add_argument("--exclude", action="append", default=None)
    parser.add_argument("--include-unresolved", action="store_true")
    parser.add_argument("--eval-ratio", type=float, default=0.2)
    parser.add_argument("--max-eval-pos", type=int, default=40)
    parser.add_argument("--negative-count", type=int, default=15)
    parser.add_argument("--min-comment-len", type=int, default=15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    token = GITLAB_TOKEN or os.getenv("GITLAB_TOKEN", "")
    if not token:
        print("[エラー] 環境変数 GITLAB_TOKEN が設定されていません。", file=sys.stderr)
        sys.exit(1)

    excludes = tuple(args.exclude) if args.exclude is not None else DEFAULT_EXCLUDED_PROJECTS
    client = GitLabClient(args.gitlab_url, token)

    try:
        user, _ = client.get_json("/user")
    except Exception as err:
        print(f"[エラー] GitLab API ({args.gitlab_url}) に接続できません: {err}", file=sys.stderr)
        sys.exit(1)

    print(f"GitLab 接続成功: {args.gitlab_url} (user={user.get('username')})")

    all_projects = client.get_paginated("/projects?simple=true")
    included_projects: dict[int, str] = {}
    excluded_found: list[str] = []
    for p in all_projects:
        pname = p["path_with_namespace"]
        if is_excluded_project(pname, excludes):
            excluded_found.append(pname)
        else:
            included_projects[p["id"]] = pname

    all_mrs = client.get_paginated("/merge_requests?scope=all&state=all", max_pages=100)
    target_mrs_with_notes: list[dict[str, Any]] = []
    clean_merged_mrs: list[dict[str, Any]] = []

    for mr in all_mrs:
        pid = mr.get("project_id")
        if pid not in included_projects:
            continue
        unc = mr.get("user_notes_count") or 0
        if unc > 0:
            target_mrs_with_notes.append(mr)
        elif mr.get("state") == "merged":
            clean_merged_mrs.append(mr)

    drop_stats: Counter[str] = Counter()
    positives: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, int, str, int | None, int | None, str]] = set()

    for mr in target_mrs_with_notes:
        pid = mr["project_id"]
        iid = mr["iid"]
        pname = included_projects[pid]
        try:
            discussions = client.get_paginated(
                f"/projects/{pid}/merge_requests/{iid}/discussions"
            )
        except Exception:
            drop_stats["discussion_api_error"] += 1
            continue

        for disc in discussions:
            notes = disc.get("notes") or []
            if not notes:
                continue
            n0 = notes[0]
            if n0.get("system"):
                drop_stats["system_note"] += 1
                continue
            is_diff = (n0.get("type") == "DiffNote") or bool(n0.get("position"))
            if not is_diff:
                drop_stats["non_diff_note"] += 1
                continue

            pos = n0.get("position") or {}
            if pos.get("position_type") != "text":
                drop_stats["non_text_position"] += 1
                continue

            resolved = bool(n0.get("resolved"))
            if not args.include_unresolved and not resolved:
                drop_stats["unresolved"] += 1
                continue

            file_path = pos.get("new_path") or pos.get("old_path") or ""
            lang = detect_language(file_path)
            if lang is None:
                drop_stats["non_target_language"] += 1
                continue

            raw_comment = (n0.get("body") or "").strip()
            if is_noise_comment(raw_comment, args.min_comment_len):
                drop_stats["short_or_noise_comment"] += 1
                continue

            diff_text, diff_source = resolve_diff_for_position(client, pid, iid, pos)
            if diff_text is None or not diff_text.strip():
                drop_stats["missing_or_empty_diff"] += 1
                continue

            new_line = pos.get("new_line")
            old_line = pos.get("old_line")
            hunk, hunk_matched = extract_target_hunk(diff_text, new_line, old_line)
            if not hunk.strip():
                drop_stats["empty_hunk"] += 1
                continue

            masked_comment = mask_secrets(raw_comment)
            masked_hunk = mask_secrets(hunk)

            dedup_key = (pname, iid, file_path, new_line, old_line, masked_comment)
            if dedup_key in seen_keys:
                drop_stats["duplicate"] += 1
                continue
            seen_keys.add(dedup_key)

            positives.append(
                {
                    "id": f"gl-{pid}-{iid}-{n0['id']}",
                    "source": "gitlab",
                    "project": pname,
                    "mr_iid": iid,
                    "mr_state": mr.get("state", ""),
                    "file_path": file_path,
                    "language": lang,
                    "old_line": old_line,
                    "new_line": new_line,
                    "diff_source": diff_source,
                    "hunk_matched": hunk_matched,
                    "diff_hunk": masked_hunk,
                    "comment": masked_comment,
                    "resolved": resolved,
                    "thread_length": len(notes),
                    "created_at": n0.get("created_at", ""),
                    "expected_issues": 1,
                }
            )

    rag_items, eval_pos_items = split_mr_grouped(
        positives,
        eval_ratio=args.eval_ratio,
        max_eval_pos=args.max_eval_pos,
        seed=args.seed,
    )
    negative_items = collect_negative_cases(
        client,
        clean_merged_mrs,
        included_projects,
        negative_count=args.negative_count,
        seed=args.seed,
    )
    eval_items = eval_pos_items + negative_items

    # Verify zero MR overlap between RAG and Eval
    rag_mrs = {(x["project"], x["mr_iid"]) for x in rag_items}
    eval_mrs = {(x["project"], x["mr_iid"]) for x in eval_items}
    mr_overlap = len(rag_mrs & eval_mrs)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    rag_path = args.output_dir / "gitlab_knowledge_raw.jsonl"
    eval_path = args.output_dir / "eval_cases.jsonl"
    summary_path = args.output_dir / "extract_summary.json"

    write_jsonl(rag_path, rag_items)
    write_jsonl(eval_path, eval_items)

    summary = {
        "gitlab_url": args.gitlab_url,
        "excluded_projects_matched": sorted(excluded_found),
        "included_projects_count": len(included_projects),
        "mrs_with_notes_scanned": len(target_mrs_with_notes),
        "clean_merged_mrs_available": len(clean_merged_mrs),
        "drop_stats": dict(drop_stats),
        "positives_total": len(positives),
        "positives_by_language": dict(Counter(x["language"] for x in positives)),
        "positives_by_project": dict(Counter(x["project"] for x in positives).most_common()),
        "positives_by_diff_source": dict(Counter(x["diff_source"] for x in positives)),
        "positives_hunk_matched": dict(Counter(x["hunk_matched"] for x in positives)),
        "rag_count": len(rag_items),
        "rag_by_language": dict(Counter(x["language"] for x in rag_items)),
        "eval_total": len(eval_items),
        "eval_positive_count": len(eval_pos_items),
        "eval_negative_count": len(negative_items),
        "eval_positive_by_language": dict(Counter(x["language"] for x in eval_pos_items)),
        "eval_negative_by_language": dict(Counter(x["language"] for x in negative_items)),
        "mr_overlap_between_rag_and_eval": mr_overlap,
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print("\n=== 抽出結果サマリー ===")
    print(f"除外プロジェクト        : {summary['excluded_projects_matched']}")
    print(f"抽出された有効指摘 (正例): {summary['positives_total']} 件")
    print(f"  言語別                : {summary['positives_by_language']}")
    print(f"  差分取得元            : {summary['positives_by_diff_source']}")
    print(f"  ハンク行一致          : {summary['positives_hunk_matched']}")
    print(f"RAG ナレッジ出力        : {summary['rag_count']} 件 -> {rag_path}")
    print(f"  RAG 言語別            : {summary['rag_by_language']}")
    print(f"評価ベンチマーク出力    : {summary['eval_total']} 件 (正例 {summary['eval_positive_count']} + 負例 {summary['eval_negative_count']}) -> {eval_path}")
    print(f"  評価正例 言語別       : {summary['eval_positive_by_language']}")
    print(f"  評価負例 言語別       : {summary['eval_negative_by_language']}")
    print(f"RAG/Eval 間 MR 重複     : {mr_overlap} 件")
    print(f"除外理由内訳            : {summary['drop_stats']}")


if __name__ == "__main__":
    main()
