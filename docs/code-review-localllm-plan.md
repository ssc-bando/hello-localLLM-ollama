# Local LLM（Ollama）コードレビュー導入 作業計画書

本ドキュメントは、社内のソースコードを外部クラウド API に送信せず、**Local LLM（Ollama）＋ 過去の GitLab Merge Request レビュー結果** を活用して、実用的な自動コードレビュー基盤を構築するための作業計画書です。

---

## 1. 概要・目的・基本方針

### 1.1 目的
- 機密ソースコードを外部へ送信しないセキュアな環境で、人間のレビュー前にバグ・メモリ/リソースリーク・セキュリティリスク・規約違反を自動検出する。
- 過去の GitLab Merge Request に蓄積されたチーム固有のレビュー知見を再利用し、レビュー品質の底上げと属人化解消を図る。

### 1.2 基本方針
1. **品質最優先（Quality First）**:
   ワークフロー（Git フックや CI）への組み込みよりも、まず **「見逃しが少なく、誤指摘（ノイズ）が少ないレビュー品質」** の確立を優先する。
2. **定量評価に基づく段階的改善**:
   最初から複雑な構成にせず、評価ベンチマークを用いて「ベースライン → 改善施策」の効果を数値で比較しながら進める。
3. **過去レビューの活用戦略（RAG ＋ 評価セット）**:
   調査の結果、各サーバーの過去レビュー蓄積状況は以下の通りであったため、**GitLab（`http://mugy:8181/`）** を Phase 0 の主要データ源として採用する。
   - **GitLab (`http://mugy:8181/`)【採用】**: 68 プロジェクト / 319 MR / C・C++・Python のインライン `DiffNote` 1,343 件（うち `resolved` 1,210 件）。
   - Review Board (`http://mugy:8040/`)【不採用】: 67 RR / Diff コメント 14 件（うち `.c` 4 件、C++/Python 0 件、2020 年中心）のためデータ源としては不足。
   - GitBucket (`http://mugy:9000/`)【連携先として採用】: 34 リポジトリ / PR 13 件 / コメント 11 件（インライン 0 件）。過去データ源ではなく、**Phase 3 等の主な PR 連携ターゲット**として扱う。
   - **対象言語**: **C / C++**（`.c`, `.cpp`, `.h`, `.hpp` 等）および **Python**（`.py`）。
   - **対象プロジェクト範囲**: 業務プロジェクト中心（`smj/*`, `y-shimaoka/*` 等）とし、学習・研修用リポジトリ（`s-bando/nakanosanlearning`, `develop_new_employee_training/*`）は除外する。
   - **データ分割（MR 単位で完全分離）**:
     - **RAG ナレッジ用（約 80%）**: `reviewer/data/gitlab_knowledge_raw.jsonl`
     - **評価ベンチマーク用（約 20%、上限 40 件＋正常マージ差分 15 件）**: `reviewer/data/eval_cases.jsonl`
   - ※ QLoRA ファインチューニングは、別途 GPU 環境の確保と十分な高品質ペア蓄積後、プロンプト＋RAG で頭打ちになった場合の将来フェーズで検討する。

---

## 2. 前提環境・採用モデル（実測結果反映）

### 2.1 ハードウェア・ソフトウェア要件
- **推論サーバ（検証・暫定稼働先）**: `192.168.128.46`
  - OS: Ubuntu 24.04.2 LTS (`x86_64`)
  - CPU: Intel Core i9-14900（24 コア / 32 スレッド、AVX2 / AVX-VNNI 対応、CPU 推論）
  - メモリ: 30 GiB RAM（空き約 29 GiB）
  - ストレージ: NVMe 空き約 54 GB（モデルサイズに注意）
  - 注意点: `python3.12-venv`（`ensurepip`）が未導入のため、常設 `venv` 構築時は `sudo apt install python3.12-venv`（または `pip3 --target`）を利用する。
- **推論基盤**: Ollama（ローカルまたは `192.168.128.46` 上で稼働）
- **実行環境**: Python 3.11 以上（`ollama`, `pydantic` 等。抽出処理は標準ライブラリのみで動作）
- **データ源 / 連携先**:
  - 過去レビュー抽出元: GitLab REST API（`http://mugy:8181/api/v4`、環境変数 `GITLAB_TOKEN` で認証）
  - ワークフロー連携先: 手元 CLI（`git diff`）＋ GitBucket（`http://mugy:9000/api/v3`、環境変数 `GITBUCKET_TOKEN` で認証。※ GitBucket API は `pulls?state=all` が 0 件を返すため `state=open` / `state=closed` を個別指定する）

### 2.2 推奨モデルと事前ベンチマーク結果

`192.168.128.46` 上で C++ / Python 差分を用いた事前計測を実施した結果、**`qwen2.5-coder:7b`** を第一候補として採用する。

| 用途 | 候補モデル | 実測結果（`192.168.128.46` CPU 推論） | 採用判定 |
|---|---|---|---|
| **コードレビュー本体** | **`qwen2.5-coder:7b`** | サイズ `4.7 GB` / ロード時 RAM `5.5 GB` / 生成速度 **`13.4〜15.5 tok/s`** / `cpp_clean` 誤検知 0 件 (2.48s) | **採用** |
| **コードレビュー本体（比較）** | `qwen2.5-coder:14b` | サイズ `9.0 GB` / ロード時 RAM `10 GB` / 生成速度 `6.7〜6.8 tok/s` / `cpp_clean` 過剰指摘 1 件 (68.07s) | 見送り（7B 優先） |
| **埋め込み（RAG 検索用）** | `nomic-embed-text` または `bge-m3` | `nomic-embed-text` (`274 MB`) 動作確認済み。日本語検索精度重視時は `bge-m3` を比較検討 | **`nomic-embed-text` 基準** |

#### ベンチマークから得られた設計上の必須対策（Phase 1〜2 へ反映）
1. **構造化出力のタイムアウト防止**: `format=JSON Schema` 指定時に複数バグを含むファイル（`python_bugs`）で 300 秒タイムアウトが発生したため、`options={"num_predict": 1024}` 等の出力上限設定と観点別分割を行う。
2. **観点別プロンプトの必要性**: 1 パスの汎用レビューでは `i <= count` の境界外アクセスは検出できた一方、早期リターン時のリソースリークや `delete` / `delete[]` 不一致を取りこぼしたため、Phase 2 で観点別マルチレビューを導入する。
3. **`confidence` のキャリブレーション**: `1〜5` の数値指定では真のバグでも `1` になりやすいため、プロンプト例示や段階ラベルの見直しを行う。

---

## 3. フェーズ別作業計画（Phase 0 〜 Phase 3）

```text
[Phase 0] GitLab 過去レビュー抽出・クレンジング・MR単位分割 (mugy:8181 -> 80% RAG / 20% Eval)
    ↓
[Phase 1] ベースライン CLI レビュアー構築 & 初期精度測定 (qwen2.5-coder:7b)
    ↓
[Phase 2] レビュー品質向上（構造化カードRAG・観点別分割・ノイズ削減・Linter分業）
    ↓
[Phase 3] ワークフロー組み込み（手元CLI -> GitBucket PR連携 -> Gitフック/CI）
```

---

### Phase 0: GitLab データ抽出・クレンジング・評価基盤構築

**目的**: GitLab（`http://mugy:8181/`）の過去 MR 議論から「ノイズのない教師・参照データ」を作り、精度を測る物差しを用意する。

#### 作業タスク
- [x] **GitLab API 連携確認**
  - 読み取り専用の `read_api` トークンで `/api/v4/projects`・`/merge_requests`・`/discussions`・`/versions` への疎通を確認済み。
- [x] **過去レビュー抽出スクリプトの作成（`reviewer/extract_gitlab.py`）**
  - 学習・研修用プロジェクト（`s-bando/nakanosanlearning`, `develop_new_employee_training/*`）を除外。
  - `/discussions` API から **スレッド先頭の `DiffNote` のみ** を取得（「修正しました」等の返信ノイズを除外）し、原則 `resolved == True` のみを抽出。
  - 修正前の正確な差分を取得するため、`/versions` の `head_commit_sha == position.head_sha` を優先照合し（フォールバック: `repository/compare` → MR 最新 `diffs`）、対象行を含むハンクを抽出する。
- [x] **クレンジング・秘匿情報マスキング**
  - 短文（15 文字未満）や「LGTM」「確認しました」等の定型挨拶を除外。
  - トークン・秘密鍵・パスワード記述パターンを正規表現で自動マスキング。
- [x] **データセット分割・二重保管**
  - 同一 MR が RAG と Eval の両方に混入しないよう **MR 単位で層化分割**（C / C++ / Python のバランスを考慮）。
  - **RAG 用（約 80%）**: `reviewer/data/gitlab_knowledge_raw.jsonl`
  - **評価用（約 20%、上限 40 件 ＋ 指摘 0 件のマージ済み正常差分 15 件）**: `reviewer/data/eval_cases.jsonl`
  - **保管先**: 手元 PC（`reviewer/data/`、`.gitignore` 対象）および `192.168.128.46`（`/home/spacesolver/work/bando/reviewer_data/`）の両方に保管。

#### 完了条件（DoD）
- `gitlab_knowledge_raw.jsonl` と `eval_cases.jsonl` が生成され、JSONL としてパースでき、RAG / Eval 間で MR の重複がないこと。

---

### Phase 1: ベースライン CLI レビュアー構築と初期精度測定

**目的**: 最小構成のローカル CLI レビュアーを作り、改善前の基準スコア（ベースライン）を記録する。

#### 作業タスク
- [ ] **最小 CLI レビュアーの作成（`reviewer/review_cli.py`）**
  - `git diff -U10`（前後 10 行のコンテキスト付き）を取得し、**ファイル単位**に分割して処理する。
  - 自動生成ファイル・バイナリ等を除外し、対象言語（C / C++ / Python）に絞る。
  - Ollama（`qwen2.5-coder:7b`）で `options={"num_ctx": 8192, "num_predict": 1024, "temperature": 0.1}` 程度で推論を実行する。
- [ ] **Pydantic による構造化出力スキーマの定義**
  - `severity`, `category`, `file`, `line_hint`, `code_quote`, `reason`, `suggestion`, `confidence` を必須化。
- [ ] **初期評価の実行（`reviewer/evaluate.py`）**
  - `eval_cases.jsonl` に対してベースラインを実行し、再現率（Recall）・誤検知率（False Positive Rate）・`code_quote` 実在率を記録する。

#### 完了条件（DoD）
- `git diff` を入力として構造化 JSON／見やすい Markdown レポートを出力でき、Phase 1 のベースライン評価レポートが残っていること。

---

### Phase 2: レビュー品質向上（最重点フェーズ）

**目的**: Phase 1 のベースラインに対し、プロンプト設計・RAG・ノイズ削減・静的解析の分業によって実用レベルの精度へ引き上げる。

#### 作業タスク
- [ ] **過去指摘の「構造化レビューカード」化（RAG 前処理）**
  - `gitlab_knowledge_raw.jsonl` を Local LLM で事前要約し、`reviewer/data/review_cards.json` として保存・ベクトル化（`nomic-embed-text` / `bge-m3`）。
- [ ] **観点別マルチレビューの実装**
  - 1 回のプロンプトに詰め込まず、タイムアウト防止と検出率向上のため専用プロンプトに分割して呼び出し、結果をマージ・重複排除する：
    1. **バグ・リソース/メモリ管理観点**（C/C++ のポインタ・配列境界・`new`/`delete[]`・ファイル/メモリリーク、Python の例外時リソース解放・ミュータブル引数）
    2. **セキュリティ観点**（バッファオーバーフロー、SQL/コマンドインジェクション、機密情報ハードコード）
    3. **設計・保守性観点**（責務過多、エラーハンドリング漏れ、既存仕様との整合）
- [ ] **RAG による類似過去事例の注入**
  - 言語・差分内容に応じて類似度の高い上位 3〜5 件の「レビューカード」を検索し、プロンプトへ注入する。
- [ ] **ノイズ（誤検知）削減フィルタの導入**
  - `code_quote` が実際の diff 内に存在しない指摘を自動除外する（ハルシネーション対策）。
  - 低確信度の指摘をフィルタし、必要に応じて Self-Critique パスを検討する。
- [ ] **静的解析 / Linter との役割分担**
  - C/C++（`clang-tidy` / `cppcheck` 等）や Python（`ruff` / `flake8` 等）で検出可能なスタイル・単純構文エラーは Linter に任せ、LLM はロジック・リーク・仕様不整合に集中させる。
- [ ] **効果測定**
  - `eval_cases.jsonl` で再評価し、Phase 1 ベースラインと比較する。

#### 完了条件（DoD）
- Phase 1 と比較して、Recall の向上および正常差分への誤検知減少が数値で確認できること。

---

### Phase 3: ワークフロー組み込みと継続運用

**目的**: 品質が担保されたレビューエンジンを、開発者の負担にならない形で段階的に開発フローへ組み込む。

#### 作業タスク
- [ ] **Step 3-1: 手元 CLI の常用化**
  - 開発者が PR 作成前に `python -m reviewer.review_cli` を実行してセルフレビューする運用を開始する。
- [ ] **Step 3-2: GitBucket PR 連携（`reviewer/gitbucket_client.py`）**
  - `http://mugy:9000/api/v3` から対象 PR の差分を取得し、レビュー結果を PR コメントとして自動投稿（または下書き表示）する仕組みを構築する。
- [ ] **Step 3-3: Git フック（`pre-push`）への試験導入**
  - `severity` が `critical` または `high` の場合のみ警告を表示する軽量ゲートとして導入する。
- [ ] **Step 3-4: 継続的改善ループの確立**
  - 実運用で出た「有益な人間レビュー」を月次でレビューカード（RAG）へ追加し、見落としや誤検知を `eval_cases.jsonl` に追加して回帰テストに使う。

#### 完了条件（DoD）
- 手元 CLI および GitBucket PR 連携が稼働し、月次で評価・ナレッジ更新を回せる状態になっていること。

---

## 4. ディレクトリ構成

```text
hello-localLLM-ollama/
├── src/                        # 既存の学習用サンプル (Step 1〜6)
├── finetune/                   # 既存の QLoRA ハンズオン
├── docs/
│   └── code-review-localllm-plan.md   # 本作業計画書
└── reviewer/                   # コードレビュー基盤
    ├── __init__.py
    ├── README.md               # レビュアーの使い方・抽出・評価手順
    ├── config.py               # Ollama / GitLab / GitBucket 設定
    ├── extract_gitlab.py       # Phase 0: GitLab API 抽出・クレンジング・分割
    ├── build_cards.py          # Phase 2: 構造化レビューカード & 埋め込み生成（予定）
    ├── review_cli.py           # Phase 1〜2: ローカル CLI レビュアー本体（予定）
    ├── gitbucket_client.py     # Phase 3: GitBucket PR 連携（予定）
    ├── evaluate.py             # Phase 1〜2: eval_cases.jsonl に対する精度評価（予定）
    └── data/                   # ※ .gitignore 対象（192.168.128.46 にも複製保管）
        ├── gitlab_knowledge_raw.jsonl
        ├── eval_cases.jsonl
        ├── extract_summary.json
        └── review_cards.json
```

---

## 5. リスク・注意点と対策

| リスク | 影響 | 対策 |
|---|---|---|
| **抽出データの機密漏洩** | GitLab の社内コード・コメントが Git に誤コミットされる | `reviewer/data/` および `reviewer/logs/` を `.gitignore` へ登録し、トークン類は環境変数のみで扱う |
| **誤検知（ノイズ）による形骸化** | 的外れな指摘が多いと開発者がレビュー結果を読まなくなる | Phase 2 の `code_quote` 実在チェック・閾値フィルタ・Linter 分業を徹底する |
| **構造化出力のタイムアウト** | 複数バグを含む差分で生成が長大化し CPU 推論がタイムアウトする | `num_predict` 上限設定と観点別分割プロンプトを適用する |
| **巨大差分・自動生成ファイル** | コンテキスト長超過による精度劣化・処理タイムアウト | 自動生成物・バイナリを除外し、1 ファイルあたりの差分行数上限を設ける |

---

## 6. 着工前チェックリスト（確認済み事項）

1. **対象プログラミング言語**: **C / C++** および **Python**（確認済み）
2. **実行マシンのスペック**: **`192.168.128.46`**（Core i9-14900 / 30 GiB RAM / CPU 推論）、採用候補 **`qwen2.5-coder:7b`**（確認済み）
3. **過去レビューのデータ源**: **GitLab (`http://mugy:8181/`)**、学習・研修用リポジトリ除外（確認済み）
4. **主な連携先**: **手元 CLI (`git diff`) ＋ GitBucket (`http://mugy:9000/`)**（確認済み）
5. **抽出データの保管ルール**: 手元 PC `reviewer/data/`（`.gitignore` 除外）＋ `192.168.128.46:/home/spacesolver/work/bando/reviewer_data/`（確認済み）
6. **既存 Linter / 静的解析ツール**: 導入チームで使用中のツール（例: `clang-tidy`, `cppcheck`, `ruff` 等）は Phase 2 着手時に合わせて確認する
