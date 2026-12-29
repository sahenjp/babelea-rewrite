<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/wordmark-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/wordmark-light.svg">
    <img alt="babelea-rewrite" src="assets/wordmark-light.svg" width="540">
  </picture>
</p>

<p align="center"><b>埋め込みモデル不要・外部クレートゼロの LLM エージェント向け検索メモリ</b></p>

<p align="center">
  <a href="https://github.com/sahenjp/babelea-rewrite/actions/workflows/ci.yml"><img src="https://github.com/sahenjp/babelea-rewrite/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <img src="https://img.shields.io/badge/rust-1.89%2B-orange.svg" alt="Rust 1.89+">
  <img src="https://img.shields.io/badge/dependencies-0-2dd4bf.svg" alt="Zero Dependencies">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="License: MIT"></a>
</p>

<p align="center">日本語 | <a href="README.en.md">English</a></p>

<h3 align="center">質問の根拠だけを、トークン予算内に詰めて返す。</h3>

<p align="center"><a href="https://github.com/Babelea/Babelea">Babelea</a> を Pure Rust で再実装し、時系列メモリ・原文スパン検索・指示文隔離・Merkle 証明・18 の MCP ツールを単一バイナリに収めました。</p>

<p align="center">
  <a href="#aiエージェントにそのまま導入してもらう">導入</a> ·
  <a href="#できること">使い方</a> ·
  <a href="#mcp">MCP ツール</a> ·
  <a href="#対応環境">対応環境</a> ·
  <a href="#測定記録">測定記録</a>
</p>

<p align="center"><img src="assets/demo.svg" alt="bab CLI のデモ: 索引作成、メモ追加、予算付き検索" width="680"></p>

## AIエージェントにそのまま導入してもらう

Claude Code / Codex / Cursor / Gemini CLI のいずれかに、下のプロンプトをそのまま貼り付けてください。

```text
babelea-rewrite (https://github.com/sahenjp/babelea-rewrite) をこの環境に導入してください
1. リポジトリを取得し、cargo build --release でビルドして PATH 上に bab / babelea を配置してください（Rust 1.89 以上）
2. babelea sigma-bench を実行し、all_passed: true であることを確認してください
3. 使用中のクライアント（Claude Code / Codex / Cursor / Gemini CLI）の設定ファイルに、既存設定を残したまま MCP サーバーとして `bab serve <store.bab>` を登録してください
4. 一時ストアで `bab add` と `bab query` を実行して動作確認し、結果を報告してください
```

## できること

<p align="center"><img src="assets/features.svg" alt="babelea-rewrite の主な機能: 予算内検索、時系列・原文メモリ、隔離・証明・MCP" width="100%"></p>

### 索引作成と予算付き検索

返る文には出典（ファイルは `[notes/ops.md:12]`、メモは `[#3 2026-12-25]`）が付きます。同じ CLI を `bab` と `babelea` のどちらでも実行でき、全オプションは `bab --help` で確認できます。

```console
$ cargo build --release                          # Rust 1.89+ (Linux / macOS / Windows)
$ bab build notes.bab ./notes --ext md,txt       # ディレクトリから索引を作成
$ bab add   memory.bab "本番の鍵は毎週金曜に更新する"
$ bab query memory.bab "鍵の更新日は？" --budget 256 --mount notes=notes.bab
$ bab serve memory.bab --mount notes=notes.bab   # stdio JSON-RPC 2.0 MCP サーバー
```

### 知識グラフ・会話フック・検証

```console
$ bab init project.bab
$ bab sync ./src project.bab --ext rs,py,ts,js,go,md
$ bab inspect project.bab
$ bab query-pack project.bab "CacheServer" --reason --multihop --dedup --show-pack
$ bab hook ingest memory.bab "本番の鍵は毎週金曜に更新する" --session ops
$ bab hook prefetch memory.bab "鍵の更新日は？" --session work --json
$ bab sigma-bench --seed 1                       # 証明・抜粋・矛盾検出・補完・語彙マスクの動作検査
```

- **`run` / `export` / `sync`**: 単一ファイル検索、文章・TSV・`.bfacts` のコンパイル、ディレクトリ同期（TSV 標準列はパック名・タイトル・開始・終了・本文）。
- **`pipe` / `eval-smoke`**: 標準入力の各行検索と、JSONL による簡易回帰検査（`expect_top_contains` / `forbid_top_contains` / `expect_passthrough`）。
- **`diff` / `merge` / `what-if`**: 事実 ID 差分、主語・述語単位の 3 方向マージ（同信頼度の衝突は両方を保持し `DISPUTED_BY` 表示）、保存なしの仮定矛盾検出。
- **`web-search` / `web-sync`**: ループバック上の [RustXNG](https://github.com/RustXNG/RustXNG)（既定 `http://127.0.0.1:29483`）と連携し、キャッシュを更新します。

## MCP

`bab serve <store.bab>` は stdio の JSON-RPC 2.0 で 18 ツールを提供します（ツール名の先頭は `babelea_`）。

| 用途 | ツール |
|---|---|
| 検索と推論 | `query`、`reason`、`repack`、`stigmergy`、`web_search` |
| 保存と管理 | `upsert`、`tombstone`、`compact`、`stats` |
| 会話とセッション | `memory_append`、`session_turn`、`preconscious` |
| 時系列と原文の検索 | `chrono_pack`、`span_search` |
| 証明と検査 | `issue_proof`、`verify_proof`、`sigma_capabilities`、`sigma_bench` |

成功応答は `content[0].text` と `structuredContent` を含み、事実 ID は十進文字列で返ります。`session_turn` は初回に固定した本文（`kv_prefix_text`）を保持し、次回以降は差分だけを返します。

### 時系列メモリと原文スパン検索

どちらもメインストアの有効な事実と `memory_append` で記録した会話を対象にします（必須引数: `query`、既定 `budget_tokens`: 500、日付単位: 1970-01-01 からの日数）。

- **`babelea_chrono_pack`（ChronoResonance）**: 「昨日」「last month」などの相対日付を発言日から解決し、話者付き発言（例: `美咲：先月大阪に引っ越した。`）の状態変化を予算内で `[State Updates]` にまとめます。`query_day` で基準日・対象上限を指定できます。
- **`babelea_span_search`（SpanMDL）**: 原文の UTF-8 バイト範囲 `[byte_start, byte_end)` と厳密一致する抜粋を返し、根拠の充足度を `Grounded` / `Partial` / `Abstain` で判定します。`max_spans`、`max_span_tokens`、`neighbor_turns`、`ground_dates` で調整できます。

## 保存ファイルと信頼境界

- **ファイル構成**: ストア本体（`.bab`）・先行書き込みログ（`.log`）・ロック（`.lock`）に加え、事実メタデータ（`.bfacts`）、会話ターン（`.bturns`）、フックセッション（`.kv.<hash>.json`）を隣に保存します。バックアップ時はまとめて保管してください。
- **オプション**: `--wal FILE` でログ配置を変更でき、`--tombstone FILE` で削除済み ID の入出力を同期できます。
- **隔離と削除**: `bab query` とフックは、プロンプトインジェクション指示文を隔離し、低信頼度による上書き試行を返しません。`rm` / `tombstone` は事実本文と紐づく会話ターンを論理削除します（物理除去は `compact` 時）。
- **整合性**: ストア固有 ID で別ストアの WAL 共有を拒否し、途中の破損は切り詰めず `InvalidData` で失敗します（末尾の書きかけのみ安全に破棄）。長さ CRC 付き WAL を採用しているため、旧バイナリとの混在利用は避けてください。

## 対応環境

| OS | アーキテクチャ | 索引の読み込み | 検証状況 |
|---|---|---|---|
| Linux | x86-64 | `mmap` | テスト実行・C11 ABI 検証 |
| Linux | AArch64 | `mmap` | CI テスト・C11 ABI 検証 |
| Linux | 32-bit | メモリ読み込み（上限 1 GiB） | 読み込み経路を x86-64 で検証 |
| macOS | Apple Silicon / x86-64 | `mmap` | CI テスト |
| Windows (MSVC / GNU) | x86-64 | メモリ読み込み（上限 1 GiB） | CI テスト（MSVC） |
| `wasm32-unknown-unknown` | — | ファイル操作なし（ライブラリ） | CI Node.js プローブ |

- Linux x86-64 リリースバイナリは約 3.2 MB。SIMD（AVX2 / SHA-NI / SSE4.2+PCLMUL / NEON / ARMv8 SHA-2）は実行時検出し、非対応 CPU ではスカラーへフォールバックします。
- Linux / macOS ではストア・キャッシュを所有者のみ読取可能な権限（`0600`）で作成し、一時ファイルはシンボリックリンク追従を防いで置換します。Windows では親ディレクトリの権限を引き継ぎます。
- PowerShell では `export PATH=...` の代わりに `$env:Path = "$PWD\target\release;$env:Path"` を使用してください。

## 測定記録

### 合成データでのコマンド応答（参考値）

Linux x86-64、5,000 件の合成データでのコマンド 1 回の時間（15 回中央値、先行 Rust 実装での計測）:

| 状態 | 時間 |
|---|---|
| `query`（サイドカーなし） | 2.4 ms |
| `query`（最新 `.bfacts` あり） | 2.3 ms |
| `query`（`.bfacts` 更新待ち・全件読込） | 8.6 ms |
| `query-pack --reason`（最新 `.bfacts` あり） | 27 ms |

### 旧版（C + ASM 併用版）での公開データセット比較記録

以下の数値は旧実装（C とアセンブリ併用、バイナリ 1.2 MB）で計測した記録です。現行 Pure Rust 版では公開 4 データセットの再計測を行っていません。比較対象は Babelea v0.4.0 main（`2ca58b7`、`tiktoken` 有効）、予算 500 トークン、1 ジョブ 1 スレッド物理コア固定（Ryzen 7 5700X）、交互 3 ラウンド中央値です。

| データ | 抜粋上限 | 回収率 Babelea → 旧版 | 検索 p50 Babelea → 旧版 |
|---|---|---|---|
| SQuAD v1.1 dev（10,570 問・未調整） | 160 | 89.6% → 91.8% | 1,275 → 100 µs |
| JSQuAD 日本語（4,442 問） | 160 | 95.6% → 96.4% | 2,420 → 147 µs |
| LongMemEval-S（470 問） | 160 | 73.8% → 78.5% | 4,870 → 71 µs |
| LoCoMo（1,982 問） | 160 | 74.0% → 73.2% | 417 → 49 µs |
| LongMemEval-S | 8 | 96.6% → 96.4% | 5,248 → 236 µs |
| LoCoMo | 8 | 87.9% → 88.0% | 724 → 103 µs |

| `rust-lang/rfcs` 663 ファイル（9.5 MB、`8d546453`） | Babelea | 旧版 |
|---|---|---|
| 索引作成（1 スレッド、3 回中央値） | 6.31 秒 | 0.12 秒 |
| 索引サイズ | 44.5 MiB | 14.9 MiB |
| 検索コマンド 1 回（50 回中央値） | 3.4 ms | 3.3 ms |

再現コマンド:

```sh
python bench/table.py bench/results.txt
cargo build --release --bins --examples
bench/run.sh new target/release/examples/eval data out
bench/files.sh target/release/bab rfcs work "async fn in traits"
```

## 制限

- トークン計数は内蔵の o200k 語彙フィルタによる最長一致近似です（実 BPE との差を吸収するため予算の 5% の余裕を取っています）。
- 独自の `BABSEG` 形式を使用しており、上流の `.bpack` ファイルを直接読むことはできません。
- `.bproof` 証明は署名を含みません。出所検証には信頼できる経路で取得した Merkle ルートまたはコミットメントが必要です。
- 検索性能・回収率の最終判断には、対象コーパス上での再計測を行ってください。

## ライセンス

[MIT ライセンス](LICENSE)。語幹化規則と順位付けの着想は Babelea（Copyright (c) 2026 deshihito）、語彙フィルタは OpenAI tiktoken（MIT）、ChronoResonance は [chronostate-core（MIT）](src/memory/chrono/LICENSE) に基づきます。
