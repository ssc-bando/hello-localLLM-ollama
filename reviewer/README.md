# Local LLM 自動コードレビュー基盤 (`reviewer/`)

C / C++ および Python を対象に、社内 GitLab の過去レビュー知見（RAG）と Local LLM（Ollama `qwen2.5-coder:7b`）を組み合わせて自動コードレビューを行う基盤です。

> **重要（機密保護）**: `reviewer/data/` および `reviewer/logs/` には社内コード差分・レビューコメントが含まれるため、`.gitignore` により Git 管理から除外されています。API トークン類もコードへ直接書かず、必ず環境変数で渡してください。

---

## 1. Phase 0: GitLab 過去レビューの抽出・クレンジング

`http://mugy:8181/` の GitLab REST API から、学習・研修用リポジトリを除外した業務プロジェクトの解決済みスレッド先頭 `DiffNote` と修正前差分ハンクを抽出し、MR 単位で重複なく RAG 用・評価用に分割します。

```powershell
$env:GITLAB_TOKEN = "<your-gitlab-read-api-token>"
python -m reviewer.extract_gitlab
```

### 主な出力ファイル（`reviewer/data/`）

| ファイル | 内容 |
|---|---|
| `gitlab_knowledge_raw.jsonl` | RAG ナレッジ用の過去指摘データ（全体の約 80%） |
| `eval_cases.jsonl` | 評価ベンチマーク用データ（約 20% の正例 ＋ 指摘 0 件のマージ済み正常差分） |
| `extract_summary.json` | プロジェクト別・言語別件数や除外内訳などの集計情報（生コードを含まない） |

---

## 2. Phase 1: 最小 CLI レビュアー (`review_cli.py`) と初期評価 (`evaluate.py`)

### 手元で `git diff` をレビューする

```powershell
$env:OLLAMA_HOST = "http://127.0.0.1:11434"
$env:OLLAMA_MODEL = "qwen2.5-coder:7b"

# 作業ツリーの差分をレビュー
python -m reviewer.review_cli

# ステージ済み差分やコミット範囲を指定
python -m reviewer.review_cli --staged
python -m reviewer.review_cli --range HEAD~1..HEAD

# unified diff ファイルを指定（JSON 出力も可）
python -m reviewer.review_cli --diff-file path/to/changes.diff --format json
```

### `eval_cases.jsonl` でベースライン精度を測定する

```powershell
python -m reviewer.evaluate
```

- 詳細結果: `reviewer/logs/eval_phase1_baseline.json`
- 集計サマリー: `reviewer/logs/eval_phase1_summary.json`
