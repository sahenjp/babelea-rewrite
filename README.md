<img src="assets/icon.svg" width="64" height="64" alt="">

# Babelea-rewrite

[Babelea](https://github.com/Babelea/Babelea) の中核だけを Rust / C / x86-64 アセンブリで書き直した、LLM エージェント用の検索メモリです。
質問に関係する文を、指定したトークン予算の中に詰めて返します。埋め込みモデルも外部クレートも使いません。

```bash
cargo build --release          # Rust 1.89 以上、C コンパイラ、AVX2 対応の x86-64 Linux
bab build notes.bab ./notes --ext md,txt      # ファイルから索引を作る（毎回作り直す）
bab add   memory.bab "本番の鍵は毎週金曜に更新する"
bab query memory.bab "鍵の更新日は？" --budget 256 --mount notes=notes.bab
bab serve memory.bab --mount notes=notes.bab  # MCP サーバー（stdio）
```

返る文には出典が付きます。ファイルなら `[notes/ops.md:12]`、`add` したメモなら `[#3 2026-12-25]` です。
MCP のツールは `babelea_query`、`babelea_upsert`、`babelea_tombstone`、`babelea_stats` の4つです。

## 性能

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

再現の手順（結果は `bench/results.txt`）:

```bash
python bench/convert.py locomo locomo10.json data/loco.c   # ほかの種類と入手先はファイル冒頭
cargo build --release --examples
bench/run.sh new target/release/examples/eval data out     # Babelea 側は bench/upstream.rs
python bench/table.py bench/results.txt                    # README の表を生成
bench/files.sh target/release/bab /path/to/babelea /path/to/rfcs work "async fn in traits"
```

## 仕組み

| 層 | 担当 |
|---|---|
| `src/lex.c` | 字句解析、英語の語幹化、日本語の文字バイグラム、トークン数の計数（AVX2） |
| `src/o200k.bin` | o200k の語彙を収めた 512 KiB のフィルタ（`bench/vocab.py` で生成） |
| `src/kernel.s` | スコアの平滑化と閾値走査（AVX2。素直な Rust の約20倍） |
| Rust | 索引形式、検索、保存、MCP、CLI |

1. BM25 の寄与を索引作成時に8ビットへ量子化し、検索時は密な `u16` 配列へ足すだけにします。
2. セッションの間に空きを2つ置き、前後の発言への加点を境界判定なしの畳み込みで済ませます。
3. 上位8件に出る珍しい語で検索を広げ、上位200件だけを話者、日付、セッションで採点し直します。
4. まだ拾えていない語を含む文を優先し、予算が尽きるまで詰めます。

`add` はログへの追記と `fdatasync` で確定し、256 KiB を超えると本体へまとめます。複数のプロセスが同じファイルを使えます。

## 制限

- トークン数は o200k の語彙との最長一致で数えます。本来の BPE とは少しずれるため、予算の5%を空けています。上の全 19,984 回を実際の o200k で数えると、超過は23回（最大 522）で、すべて LoCoMo の上限 8 でした。
- 本文の検査値はありません。破損した索引を読んでも落ちませんが、内容の誤りは検出しません。
- Babelea の `.bpack` は読めません。カタカナと英語の音の照合（キャッシュ ↔ cache）、推論、証明、Web 検索、`neveremem` は省きました。
- x86-64 Linux 専用です。AVX2 のない CPU では起動時にエラーで止まります。

## ライセンス

MIT。語幹化の規則と順位付けの考え方は Babelea（Copyright (c) 2026 deshihito）に、語彙は OpenAI の tiktoken（MIT）に基づきます。
