# 作業状況・再開ガイド（Local LLM 自動コードレビュー基盤）

- **最終更新**: 2026-12-28
- **現在の到達点**: **Phase 0（データ抽出・分割）および Phase 1（最小 CLI レビュアー構築・ベースライン評価）完了**
- **次回の再開ポイント**: **Phase 2（レビュー品質向上：構造化レビューカード RAG ＋ 観点別マルチレビュー ＋ 低ノイズ化）**

---

## 1. 完了済み作業チェックリスト

- [x] **対象サーバ環境調査**
  - `192.168.128.33`: Core 2 Duo E8400 / RAM 3.3 GiB / AVX・SSE4.2 非対応 / 既存サービス（Jenkins, GitBucket, Review Board, MantisBT, SVN, Redmine）同居のため Ollama 非対象と判断（環境未変更）。
  - `192.168.128.46`: Ubuntu 24.04.2 LTS / Core i9-14900（32 スレッド, AVX2・AVX-VNNI 対応）/ RAM 30 GiB（空き 29 GiB）/ GPU なし / NVMe 空き 54 GB。Ollama + `src/`（Step 1〜6）の動作確認済み（`qwen2.5:3b` で `30.2 tok/s`）。
  - `mugy` (`192.168.128.29`): Review Board (`:8040`)、GitBucket (`:9000`)、GitLab (`:8181`) の蓄積状況を調査。
- [x] **モデル事前比較ベンチマーク（`192.168.128.46`）**
  - `qwen2.5-coder:7b` vs `qwen2.5-coder:14b` を C++ / Python 差分で比較し、速度・メモリ・誤検知率のバランスから **`qwen2.5-coder:7b` を採用**。
- [x] **作業計画書の更新・機密保護**
  - [docs/code-review-localllm-plan.md](code-review-localllm-plan.md) を調査結果に合わせて更新。
  - [.gitignore](../.gitignore) に `reviewer/data/` と `reviewer/logs/` を追加。
- [x] **Phase 0 実装・実行（GitLab 抽出・二重保管）**
  - [reviewer/extract_gitlab.py](../reviewer/extract_gitlab.py) で `http://mugy:8181/` から業務プロジェクトの解決済みスレッド先頭 `DiffNote` と修正前差分ハンクを抽出・秘匿マスキング・MR 単位分割。
  - 手元 PC `reviewer/data/` および `192.168.128.46:/home/spacesolver/work/bando/reviewer_data/` の両方に保管。
- [x] **Phase 1 実装・55 件ベースライン評価**
  - [reviewer/schemas.py](../reviewer/schemas.py), [reviewer/diff_utils.py](../reviewer/diff_utils.py), [reviewer/review_cli.py](../reviewer/review_cli.py), [reviewer/evaluate.py](../reviewer/evaluate.py) を実装。
  - `192.168.128.46` 上で CLI スモークテストと全 55 件のベースライン評価を完了し、結果を `reviewer/logs/` および `192.168.128.46:/home/spacesolver/work/bando/reviewer_data/` に保存。
  - `192.168.128.46` の一時実行ディレクトリ（`phase1_run`）は削除済み、Ollama プロセス停止・ポート `11434` 閉鎖を確認済み。

---

## 2. 確定した環境・インフラ構成

| 役割 | ホスト / URL | 備考・注意点 |
|---|---|---|
| **推論・評価サーバ** | `192.168.128.46` | Ubuntu 24.04.2 LTS / Core i9-14900 / RAM 30 GiB / NVMe 空き 54 GB。`python3.12-venv` 未導入のため一時検証では `pip3 --target` を使用（常設時は `sudo apt install python3.12-venv` 推奨）。Ollama は非常駐（検証時のみ `/home/spacesolver/work/bando/` 配下で一時起動）。 |
| **データ保管先（サーバ側）** | `192.168.128.46:/home/spacesolver/work/bando/reviewer_data/` | 抽出データ 3 ファイル＋Phase 1 評価ログ 2 ファイルを保管中（削除禁止）。 |
| **過去レビュー抽出元** | `http://mugy:8181/`（GitLab CE） | 認証は環境変数 `GITLAB_TOKEN`（`read_api`）。68 プロジェクト / 319 MR / C・C++・Python の `DiffNote` 1,343 件（うち `resolved` 1,210 件）。※ ポート 80 は `401` のため `:8181` を使用。 |
| **主な PR 連携先（予定）** | `http://mugy:9000/`（GitBucket） | 認証は環境変数 `GITBUCKET_TOKEN`。34 リポジトリ。**注意点**: `/pulls?state=all` が 0 件を返す仕様のため、`state=open` と `state=closed` を個別に指定して取得すること。 |
| **対象外（参考）** | `http://mugy:8040/`（Review Board 8.0） | 67 RR / Diff コメント 14 件（C 4 件、C++/Python 0 件、2020 年中心）のため過去データ源としては不採用。 |

---

## 3. 定量結果サマリー

### Phase 0: GitLab 抽出・分割結果（`reviewer/data/extract_summary.json`）

- **除外プロジェクト（学習・研修用 4 件）**: `s-bando/nakanosanlearning`, `develop_new_employee_training/*`（3 件）
- **有効指摘（正例）**: **281 件**（すべて `resolved == True` のスレッド先頭指摘）
  - 言語別: **C `163`** / **C++ `87`** / **Python `31`**
  - プロジェクト別: `smj/pos` (`130`), `y-shimaoka/LogAnalysisTools` (`74`), `y-shimaoka/kiitamon` (`33`), `y-shimaoka/workreportcreationtool` (`28`), `smj/value_gateway` (`9`), `t-jogasaki/stera-serial` (`7`)
  - 修正前差分取得元: `compare` (`200`), `mr_version` (`81`) — 全件で修正前差分を取得
  - ハンク行一致率 (`hunk_matched`): **271 / 281（96.4%）**
- **分割結果（MR 単位で完全分離 / 重複 0 件）**:
  - RAG 用（`gitlab_knowledge_raw.jsonl`）: **238 件**（C `148` / C++ `69` / Python `21`）
  - 評価用（`eval_cases.jsonl`）: **55 件**（正例 **43 件** [C `15`, C++ `18`, Python `10`] ＋ 正常マージ負例 **12 件** [C `5`, C++ `5`, Python `2`]）

### Phase 1: ベースライン評価結果（`qwen2.5-coder:7b` / 55 件 / `eval_phase1_summary.json`）

| 指標 | Phase 1 実測値 |
|---|---|
| **JSON パース成功率** | **72.73%**（40 / 55 件、エラー 15 件：`ValidationError` 14 件 + `token repeat limit` 1 件） |
| **正例での指摘出力率** | **62.79%**（27 / 43 件） |
| **意味的再現率（Semantic Recall）** | **13.95%**（6 / 43 件：C `6.67%` [1/15], C++ `22.22%` [4/18], Python `10.0%` [1/10]） |
| **負例の誤検知率（FP）** | **75.0%**（9 / 12 件、うち `high/critical`: 7 件） |
| **`code_quote` 実在率** | **97.12%**（135 / 139 件） |
| **推論速度 / 平均処理時間** | 生成 **`12.81 tok/s`**（プロンプト `773.96 tok/s`）、平均 **63.3 秒 / 件**（中央値 71.8 秒） |
| **ロード時メモリ** | `5.5 GB`（`192.168.128.46` 空き RAM `23 GiB` 残） |

---

## 4. ファイル構成と Git 状態

### Git 追跡対象（未コミット・作業ツリー上）
- 変更: `.gitignore`, `docs/code-review-localllm-plan.md`
- 新規: `docs/work-status.md`, `reviewer/__init__.py`, `reviewer/config.py`, `reviewer/extract_gitlab.py`, `reviewer/schemas.py`, `reviewer/diff_utils.py`, `reviewer/review_cli.py`, `reviewer/evaluate.py`, `reviewer/README.md`

### `.gitignore` 除外対象（手元 PC ＋ `192.168.128.46:/home/spacesolver/work/bando/reviewer_data/` に二重保管）
- `reviewer/data/gitlab_knowledge_raw.jsonl`（238 件）
- `reviewer/data/eval_cases.jsonl`（55 件）
- `reviewer/data/extract_summary.json`
- `reviewer/logs/eval_phase1_baseline.json`
- `reviewer/logs/eval_phase1_summary.json`

---

## 5. 次回再開時のアクション（Phase 2 以降）

### Phase 2（レビュー品質向上：最重点）
Phase 1 ベースラインの 3 つの弱点（`ValidationError` 14 件、負例誤検知率 75%、Recall 13.95%）を改善する。

1. **JSON 途中切れ（`ValidationError` 14 件）の解消**
   - `max_issues=3` への絞り込み・説明文の簡潔化指示・`num_predict=1536` 調整、および必要に応じた部分 JSON リカバリの実装。
2. **誤検知率（75% → 大幅低減）の抑制**
   - 「確実な不具合・リーク・脆弱性のみ報告し、過剰な防御的チェック提案を出さない」厳格プロンプト化。
   - `code_quote` 不一致の自動除外 + `confidence == "low"` のデフォルト非表示 + Self-Critique パスの検討。
3. **構造化レビューカード RAG の実装（`reviewer/build_cards.py`）**
   - `gitlab_knowledge_raw.jsonl`（238 件）を `qwen2.5-coder:7b` で構造化カード（`pattern_summary`, `check_rule`, `category`）へ変換し、`nomic-embed-text`（または `bge-m3`）でベクトルインデックス化。
4. **観点別マルチレビューと再評価**
   - 「バグ・メモリ/リソース管理」「セキュリティ」「設計・保守性」に分割し、類似レビューカード上位 3〜5 件を注入して `eval_cases.jsonl`（55 件）を再評価し、Phase 1 数値と比較する。

### Phase 3（運用連携）
- `reviewer/gitbucket_client.py` の実装（`http://mugy:9000/api/v3`、`state=open`/`closed` 個別取得、PR コメント投稿）。
- 手元 CLI 常用化 → `pre-push` フック試験導入。

### セキュリティ上のリマインダー
- 今回の調査中にチャット上で発行・使用した API トークン（Review Board / GitBucket / GitLab）は、作業の区切りがついた段階で各サービスの管理画面から**失効・再発行**しておくことを推奨します。
