# Babelea-rewrite

[Babelea](https://github.com/Babelea/Babelea) を Rust で書き直した、LLM エージェント用の検索メモリです。
質問に関係する文を、指定したトークン予算の中に詰めて返します。埋め込みモデルも外部クレートも使いません。

```bash
cargo build --release          # Rust 1.89 以上。Linux、macOS、Windows
export PATH="$PWD/target/release:$PATH"
bab build notes.bab ./notes --ext md,txt      # ファイルから索引を作る（毎回作り直す）
bab add   memory.bab "本番の鍵は毎週金曜に更新する"
bab query memory.bab "鍵の更新日は？" --budget 256 --mount notes=notes.bab
bab serve memory.bab --mount notes=notes.bab  # MCP サーバー（stdio）
```

返る文には出典が付きます。ファイルなら `[notes/ops.md:12]`、`add` したメモなら `[#3 2026-12-25]` です。
同じ CLI を `bab` と `babelea` のどちらでも実行できます。全オプションは `bab --help` で確認できます。

上の手順は Linux と macOS のシェル向けです。Windows の PowerShell では、`export` の行の代わりに `$env:Path = "$PWD\target\release;$env:Path"` を実行します。

## 対応環境

| OS | CPU | 索引の読み込み | 確認した範囲 |
|---|---|---|---|
| Linux | x86-64 | `mmap` | テスト実行 |
| Linux | AArch64（musl） | `mmap` | `cargo check` のみ |
| Linux | 32ビット | ファイル全体をメモリへ読み込む | 未確認（読み込み経路は x86-64 上でテスト） |
| macOS | x86-64、Apple Silicon | `mmap` | `cargo check` のみ |
| Windows（MSVC、GNU） | x86-64 | ファイル全体をメモリへ読み込む | Wine 上でテスト実行（MSVC・GNU は `cargo check`） |
| `wasm32-unknown-unknown` | — | ファイル操作なし（ライブラリのみ） | Node.js 上でライブラリ動作を確認 |

Linux x86-64 のリリースビルドの実行ファイルは約 3.2 MB です。

- Windows で索引をメモリへ読み込むのは、マップ中のファイルは置き換えられないためです。大きい索引では、その分のメモリと起動時間が増えます。
- 保存する出典のパス区切りは、どの OS でも `/` です。
- Linux と macOS では、ストアと Web キャッシュのファイルを所有者だけが読める権限（0600）で作ります。Windows では親フォルダーの権限を引き継ぎます。
- 日付は OS のローカル時刻で数えます。Windows は `TZ` 環境変数ではなく、システムのタイムゾーン設定を使います。

## 知識と会話メモリ

```bash
bab init project.bab
bab sync ./src project.bab --ext rs,py,ts,js,go,md
bab inspect project.bab
bab query-pack project.bab "CacheServer" --reason --multihop --dedup --show-pack
bab hook ingest memory.bab "本番の鍵は毎週金曜に更新する" --session ops
bab hook prefetch memory.bab "鍵の更新日は？" --session work --json
bab serve memory.bab --mount code:project=project.bab
```

- `run` は単一ファイルの検索、`export` は文章や TSV・bfacts のコンパイル、`sync` はディレクトリからの再構築に使います。TSV の標準列はパック名、タイトル、開始位置、終了位置、本文です。取り込み時に使用するのはパック名、タイトル、本文です。
- `pipe` は標準入力の各行を検索します。`eval-smoke` は JSONL の各行で `query` と `expect_top_contains`、`forbid_top_contains`、`expect_passthrough` のいずれかを検査します。
- `diff` は事実 ID で比較し、`merge` は同じ主語と述語の変更を 3 方向で比較します。同じ信頼度の衝突は両方を保持し、`DISPUTED_BY` と表示します。`what-if` は仮定を保存せずに矛盾を調べます。
- `web-search` と `web-sync` はループバック上の RustXNG を使用します。既定の接続先は `http://127.0.0.1:29483` です。`web-sync` はキャッシュを更新します。
- `sigma-bench --seed 1` は証明、抜粋、矛盾検出、補完候補、語彙マスクのローカル動作検査です。検索性能の計測は別途必要です。

## MCP

stdio の JSON-RPC 2.0 で 18 ツールを提供します。各名前の先頭に `babelea_` を付けます。

| 用途 | ツール |
|---|---|
| 検索と推論 | `query`、`reason`、`repack`、`stigmergy`、`web_search` |
| 保存と管理 | `upsert`、`tombstone`、`compact`、`stats` |
| 会話とセッション | `memory_append`、`session_turn`、`preconscious` |
| 時系列と原文の検索 | `chrono_pack`、`span_search` |
| 証明と検査 | `issue_proof`、`verify_proof`、`sigma_capabilities`、`sigma_bench` |

成功応答は `content[0].text` と `structuredContent` を含み、事実 ID は十進文字列で返します。`session_turn` の既定では初回に固定した本文を返し、次回からは差分だけを返します。差分が空でも `kv_prefix_text` には初回の本文が残ります。

### 時系列と原文の検索

どちらもメインストアの有効な事実と `memory_append` で記録した会話を検索します。必須の引数は `query` です。`budget_tokens` の既定値は 500、`day` と `query_day` の単位は 1970 年 1 月 1 日からの日数です。

- **`babelea_chrono_pack`** は ChronoResonance で関連する発言をたどり、「昨日」や「last month」を発言日から解釈します。`美咲：先月大阪に引っ越した。` のように話者名を付けると、同じ話者の居住地などがセッション間で変わったときに、予算内で `[State Updates]` に変化を示します。`query_day` を指定すると、その日までの記録を対象にします。省略時は最新の記録日を質問内の相対日付の基準にします。`hits` には発言や事実の ID と日付が入り、`total_tokens` は ChronoResonance の推定値です。
- **`babelea_span_search`** は SpanMDL で原文を抜き出し、質問の裏付けを `verdict` に `Grounded`（十分）、`Partial`（一部）、`Abstain`（抜粋なし）で示します。`spans` の各要素では `source`（`fact` または `turn:セッション名`）と `record_id` が出典を示します。`text` は原文の UTF-8 バイト範囲 `[byte_start, byte_end)` と一致し、`rendered` には日付が付くことがあります。`query_day` は相対日付の基準日です。検索件数と各抜粋の長さは `max_spans` と `max_span_tokens`、前後の発言と日付の補足は `neighbor_turns` と `ground_dates` で調整できます。

### 保存ファイル

ストア本体と `.log`、書き込みを調整する `.lock` のほか、事実のメタデータは `.bfacts`、会話ターンは `.bturns`、フックのセッションは `.kv.<hash>.json` に保存します。旧形式の `.facts.json` と `.turns.json` は読み込み、次の保存で置き換えます。`.bfacts` は `export` の TSV 入力の拡張子でもあるため、`export x.bfacts x` のように名前が重なる出力先は拒否します。バックアップ時は一緒に保管してください。MCP のセッションはプロセス内で保持します。`--wal FILE` でログの場所を変更できます（`add`、`rm`、`import`、`query`、`stats`、`inspect`、`query-pack`、`hook`、`serve`）。使用中のログは `.lock` に記録するので、`--wal` を付けない読み手も同じ内容を読みます。`--tombstone FILE` は削除済み ID の一覧を起動時に読み込み、更新時に書き出します。

## 現行版の挙動と代償

- `bab query` とフックは、隔離した文と、低い信頼度で上書きを試みた文を返しません。
- ストアには識別子を持たせ、別のストアのログを `--wal` で共有すると拒否します。ロックファイルを消した状態で独自の WAL だけが残っている場合も拒否します。
- ログの途中が壊れている場合は `InvalidData` を返し、ログを切り詰めません。末尾の書きかけだけを捨てます。
- `rm` と `tombstone` は事実の本文と、その事実に紐づく会話ターンを消します。`fact_id` を付けずに記録したターンは残ります。追記型のログと索引には、まとめ直すまで本文が残ります。
- `export` と `sync` は、内容が同じ事実の ID を引き継ぎます。そのため ID の順はファイル内の順と一致しないことがあります。

Linux x86-64、5,000件の合成データでのコマンド1回の時間（15回の中央値、参考値）:

| 状態 | 時間 |
|---|---|
| `query`、サイドカーなし | 2.4 ms |
| `query`、最新の `.bfacts` あり | 2.3 ms |
| `query`、`.bfacts` が古い（`add` の後。全件を読み込む） | 8.6 ms |
| `query-pack --reason`、最新の `.bfacts` あり | 27 ms |

## 旧版の測定記録

以下の「本実装」と実行ファイルの 1.2 MB は、C とアセンブリを併用していた旧版の値です。現行の Rust 版では回収率も検索時間も再測定していません。

比較対象は Babelea v0.4.0 の main（`2ca58b7`、`tiktoken` 有効）です。
どちらも予算 500 トークン、1ジョブ1スレッドで物理コアに固定し、Ryzen 7 5700X で測りました。
回収率は「質問の根拠になる発言や段落を、全部含められた割合」です。

| データ | 抜粋の上限 | 回収率 Babelea → 本実装 | 検索 p50 Babelea → 本実装 |
|---|---|---|---|
| SQuAD v1.1 dev（10,570問、**調整に未使用**） | 160 | 89.6% → 91.8% | 1,275 → 100 µs |
| JSQuAD 日本語（4,442問） | 160 | 95.6% → 96.4% | 2,420 → 147 µs |
| LongMemEval-S（470問） | 160 | 73.8% → 78.5% | 4,870 → 71 µs |
| LoCoMo（1,982問） | 160 | 74.0% → 73.2% | 417 → 49 µs |
| LongMemEval-S | 8 | 96.6% → 96.4% | 5,248 → 236 µs |
| LoCoMo | 8 | 87.9% → 88.0% | 724 → 103 µs |

（`new` ↔ `babelea` の順を交互に 3 回ずつ測定し、検索 p50 は 3 回の中央値。回収率は全ラウンドで一致。）

| `rust-lang/rfcs` 663 ファイル（9.5 MB、`8d546453`） | Babelea（既定ビルド） | 本実装 |
|---|---|---|
| 索引の作成（1スレッド、3回中央値） | 6.31 秒 | 0.12 秒 |
| 索引の大きさ | 44.5 MiB | 14.9 MiB |
| コマンド1回の検索（50回中央値） | 3.4 ms | 3.3 ms |
| 実行ファイル | 8.4 MB | 1.2 MB |

読むときの注意:

- 順位付けの係数は SQuAD 以外の3データを見て決めました。未知のデータでの目安は SQuAD の行です。予算の余裕（下記の5%）だけは SQuAD の超過も見て決めました。
- 上限 8 は Babelea の公表値と同じ条件です。1件を8トークンに切って約55件詰めるため、回収率は高く出ますが、読んで役に立つ長さではありません。
- LoCoMo の上限 160 と LongMemEval-S の上限 8 では、本実装がわずかに下回ります。

旧版の回収率と検索時間の表は `python bench/table.py bench/results.txt` で再生成できます。
現行版の測定には次のコマンドを使います。`bench/files.sh` は `bab` 単体で Markdown の索引作成時間、索引サイズ、検索時間を測ります。

```bash
mkdir -p data out
python bench/convert.py locomo locomo10.json data/loco.c   # ほかの種類と入手先はファイル冒頭
cargo build --release --bins --examples
bench/run.sh new target/release/examples/eval data out     # 4 種類のデータセットが必要
bench/files.sh target/release/bab rfcs work "async fn in traits"
```

## 仕組み

| 層 | 担当 |
|---|---|
| `src/lex.rs` | 字句解析、英語の語幹化、日本語の文字バイグラム、トークン数の計数 |
| `src/o200k.bin` | o200k の語彙を収めた 512 KiB のフィルタ（`bench/vocab.py` で生成） |
| `src/kernel.rs` | スコアの平滑化と閾値走査（AVX2、NEON、スカラー） |
| `src/engine.rs` | 索引、事実、会話、セッションとマウントの統合 |
| `src/serve.rs`、`src/serve/` | MCP の入出力とツール |

1. BM25 の寄与を索引作成時に8ビットへ量子化し、検索時は密な `u16` 配列へ足すだけにします。
2. セッションの間に空きを2つ置き、前後の発言への加点を境界判定なしの畳み込みで済ませます。
3. 上位8件に出る珍しい語で検索を広げ、上位200件だけを話者、日付、セッションで採点し直します。
4. まだ拾えていない語を含む文を優先し、予算が尽きるまで詰めます。

`add` はログへの追記と `fdatasync` で確定し、256 KiB を超えると本体へまとめます。複数のプロセスが同じファイルを使えます。

## 制限

- トークン数は o200k の語彙との最長一致で数えます。本来の BPE とは少しずれるため、予算の5%を空けています。旧版の全 19,984 回を実際の o200k で数えると、超過は23回（最大 522）で、すべて LoCoMo の上限 8 でした。
- 索引の本文は CRC-32C で検査します。検査値を持たない旧形式の索引は、壊れていても内容の誤りを検出できません。
- 独自の BABSEG 形式を使用します。上流の `.bpack` ファイルを直接読み込むことはできません。
- 証明は署名を含みません。出所の検証には信頼できる経路で入手したルートまたはコミットメントが必要です。
- SIMD 命令は実行時に選択し、非対応 CPU ではスカラー処理を使います。OS 依存部は `src/sys.rs` と `src/sys/` にまとめています。

## ライセンス

[MIT ライセンス](LICENSE)。語幹化の規則と順位付けの考え方は Babelea（Copyright (c) 2026 deshihito）に、語彙は OpenAI の tiktoken（MIT）に基づきます。ChronoResonance には [chronostate-core の MIT ライセンス](src/memory/chrono/LICENSE)（Copyright (c) 2026 sahenjp）が適用されます。
