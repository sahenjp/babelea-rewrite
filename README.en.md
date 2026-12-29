<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/wordmark-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/wordmark-light.svg">
    <img alt="babelea-rewrite" src="assets/wordmark-light.svg" width="540">
  </picture>
</p>

<p align="center"><b>Zero-dependency retrieval and cognitive memory engine for LLM agents</b></p>

<p align="center">
  <a href="https://github.com/sahenjp/babelea-rewrite/actions/workflows/ci.yml"><img src="https://github.com/sahenjp/babelea-rewrite/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <img src="https://img.shields.io/badge/rust-1.89%2B-orange.svg" alt="Rust 1.89+">
  <img src="https://img.shields.io/badge/dependencies-0-2dd4bf.svg" alt="Zero Dependencies">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="License: MIT"></a>
</p>

<p align="center"><a href="README.md">日本語</a> | English</p>

<h3 align="center">Pack only the evidence that fits your token budget.</h3>

<p align="center">A pure-Rust reimplementation of <a href="https://github.com/Babelea/Babelea">Babelea</a> with temporal memory, verbatim span search, prompt-injection quarantine, SHA-256 Merkle proofs, a C11 ABI, and 18 MCP tools in a single binary.</p>

<p align="center">
  <a href="#let-your-ai-agent-install-it">Install</a> ·
  <a href="#what-it-does">Usage</a> ·
  <a href="#mcp">MCP Tools</a> ·
  <a href="#platforms">Platforms</a> ·
  <a href="#benchmarks">Benchmarks</a>
</p>

<p align="center"><img src="assets/demo-en.svg" alt="bab CLI demo: build index, add dated note, query within token budget" width="680"></p>

## Let your AI agent install it

Paste this prompt into Claude Code, Codex, Cursor, or Gemini CLI:

```text
Install babelea-rewrite (https://github.com/sahenjp/babelea-rewrite) in this environment:
1. Clone the repository, build with `cargo build --release` (Rust 1.89+), and place `bab` / `babelea` on PATH.
2. Run `babelea sigma-bench` and verify `all_passed: true`.
3. Register `bab serve <store.bab>` as an MCP server in my active client config without overwriting existing entries.
4. Smoke-test `bab add` and `bab query` on a temporary store and report the result.
```

## What it does

<p align="center"><img src="assets/features-en.svg" alt="Core capabilities: strict token budgets, temporal and span memory, quarantine and MCP" width="100%"></p>

### Indexing and budgeted retrieval

Every returned passage carries a source citation (`[notes/ops.md:12]` for files, `[#3 2026-12-25]` for notes). Both `bab` and `babelea` invoke the same CLI; see `bab --help` for all flags.

```console
$ cargo build --release                          # Rust 1.89+ (Linux / macOS / Windows)
$ bab build notes.bab ./notes --ext md,txt       # Index a directory
$ bab add   memory.bab "Deploy keys rotate every Friday at 09:00 UTC."
$ bab query memory.bab "when do deploy keys rotate?" --budget 256 --mount notes=notes.bab
$ bab serve memory.bab --mount notes=notes.bab   # stdio JSON-RPC 2.0 MCP server
```

### Knowledge graph, hooks, and verification

```console
$ bab init project.bab
$ bab sync ./src project.bab --ext rs,py,ts,js,go,md
$ bab inspect project.bab
$ bab query-pack project.bab "CacheServer" --reason --multihop --dedup --show-pack
$ bab hook ingest memory.bab "Deploy keys rotate every Friday at 09:00 UTC." --session ops
$ bab hook prefetch memory.bab "when do deploy keys rotate?" --session work --json
$ bab sigma-bench --seed 1                       # Local check for proofs, spans, what-if, draft, and DFA masks
```

- **`run` / `export` / `sync`**: Single-file search, prose/TSV/`.bfacts` compilation, and directory synchronization.
- **`pipe` / `eval-smoke`**: Line-by-line stdin search and JSONL regression checks (`expect_top_contains`, `forbid_top_contains`, `expect_passthrough`).
- **`diff` / `merge` / `what-if`**: Fact-ID diffs, three-way `(subject, predicate)` merges (equal-trust conflicts retain both with `DISPUTED_BY`), and non-mutating counterfactual consistency checks.
- **`web-search` / `web-sync`**: Queries a loopback [RustXNG](https://github.com/RustXNG/RustXNG) instance (default `http://127.0.0.1:29483`) and refreshes the local cache.

## MCP

`bab serve <store.bab>` exposes 18 JSON-RPC 2.0 tools over stdio (all prefixed with `babelea_`):

| Category | Tools |
|---|---|
| Search & reasoning | `query`, `reason`, `repack`, `stigmergy`, `web_search` |
| Storage & maintenance | `upsert`, `tombstone`, `compact`, `stats` |
| Sessions & memory | `memory_append`, `session_turn`, `preconscious` |
| Temporal & verbatim | `chrono_pack`, `span_search` |
| Proofs & verification | `issue_proof`, `verify_proof`, `sigma_capabilities`, `sigma_bench` |

Successful responses include both `content[0].text` and `structuredContent`, with fact IDs encoded as decimal strings. `session_turn` freezes the initial prefix (`kv_prefix_text`) and streams only deltas on subsequent turns.

### Temporal memory and verbatim span search

Both tools query live main-store facts and conversation turns recorded via `memory_append` (required: `query`; default `budget_tokens`: 500; day unit: days since 1970-01-01).

- **`babelea_chrono_pack` (ChronoResonance)**: Resolves relative dates ("yesterday", "last month") from turn timestamps and summarizes speaker state changes in `[State Updates]` within the budget. Use `query_day` to anchor the reference date and upper bound.
- **`babelea_span_search` (SpanMDL)**: Extracts exact UTF-8 byte ranges `[byte_start, byte_end)` from source records and reports support as `Grounded`, `Partial`, or `Abstain`. Tunable via `max_spans`, `max_span_tokens`, `neighbor_turns`, and `ground_dates`.

## Storage and trust boundaries

- **On-disk files**: Alongside the base store (`.bab`), WAL (`.log`), and lock (`.lock`), metadata lives in `.bfacts`, turns in `.bturns`, and hook session ledgers in `.kv.<hash>.json`. Back them up together.
- **Flags**: `--wal FILE` relocates the WAL; `--tombstone FILE` synchronizes deleted fact IDs on startup and write.
- **Quarantine & deletion**: `bab query` and hooks filter prompt-injection directives and hide lower-trust overwrite attempts. `rm` and `tombstone` logically delete facts and linked turns; `compact` reclaims space on disk.
- **Integrity**: Store IDs prevent cross-store WAL sharing; mid-log corruption fails closed with `InvalidData` while torn trailing appends are discarded safely. Logs carry length CRCs, so avoid mixing older binaries on the same store.

## Platforms

| OS | Architecture | Index loading | Verification |
|---|---|---|---|
| Linux | x86-64 | `mmap` | Full test suite & C11 ABI |
| Linux | AArch64 | `mmap` | CI tests & C11 ABI |
| Linux | 32-bit | Heap read (1 GiB cap) | Read path tested on x86-64 |
| macOS | Apple Silicon / x86-64 | `mmap` | CI tests |
| Windows (MSVC / GNU) | x86-64 | Heap read (1 GiB cap) | CI tests (MSVC) |
| `wasm32-unknown-unknown` | — | Library only (no FS) | CI Node.js probe |

- The Linux x86-64 release binary is ~3.2 MB. Hardware acceleration (AVX2, SHA-NI, SSE4.2 + PCLMUL, NEON, ARMv8 SHA-2) is detected at runtime with portable scalar fallbacks.
- On Linux and macOS, store and cache files are created with `0600` permissions and replaced atomically without following symlinks. On Windows, files inherit parent directory ACLs.

## Benchmarks

### Synthetic CLI latency (reference)

Linux x86-64, 5,000 synthetic passages, median of 15 single-command runs (prior pure-Rust measurement):

| State | Latency |
|---|---|
| `query` (no sidecars) | 2.4 ms |
| `query` (fresh `.bfacts`) | 2.3 ms |
| `query` (stale `.bfacts`, full reload) | 8.6 ms |
| `query-pack --reason` (fresh `.bfacts`) | 27 ms |

### Historical C + ASM dataset comparison

The dataset numbers below are from the earlier C + assembly prototype (1.2 MB binary) and have not been re-measured on the current pure-Rust codebase. Baseline: Babelea v0.4.0 main (`2ca58b7`, `tiktoken` enabled), 500-token budget, single thread pinned per core on Ryzen 7 5700X, median of 3 alternating rounds.

| Dataset | Excerpt cap | Recall: Babelea → Prior | Search p50: Babelea → Prior |
|---|---|---|---|
| SQuAD v1.1 dev (10,570 Qs, untuned) | 160 | 89.6% → 91.8% | 1,275 → 100 µs |
| JSQuAD Japanese (4,442 Qs) | 160 | 95.6% → 96.4% | 2,420 → 147 µs |
| LongMemEval-S (470 Qs) | 160 | 73.8% → 78.5% | 4,870 → 71 µs |
| LoCoMo (1,982 Qs) | 160 | 74.0% → 73.2% | 417 → 49 µs |
| LongMemEval-S | 8 | 96.6% → 96.4% | 5,248 → 236 µs |
| LoCoMo | 8 | 87.9% → 88.0% | 724 → 103 µs |

| `rust-lang/rfcs` 663 files (9.5 MB, `8d546453`) | Babelea | Prior |
|---|---|---|
| Index build (1 thread, median of 3) | 6.31 s | 0.12 s |
| Index size | 44.5 MiB | 14.9 MiB |
| CLI query (median of 50) | 3.4 ms | 3.3 ms |

Reproduce locally:

```sh
python bench/table.py bench/results.txt
cargo build --release --bins --examples
bench/run.sh new target/release/examples/eval data out
bench/files.sh target/release/bab rfcs work "async fn in traits"
```

## Limitations

- Token counting approximates `o200k` BPE via longest-match against an embedded filter (leaving a 5% budget margin).
- Uses the `BABSEG` segment format and cannot directly open upstream `.bpack` files.
- `.bproof` certificates are unkeyed; provenance verification requires an expected Merkle root or commitment from a trusted channel.

## License

[MIT License](LICENSE). Stemming and ranking ideas derive from Babelea (Copyright (c) 2026 deshihito), vocabulary data from OpenAI tiktoken (MIT), and ChronoResonance from [chronostate-core (MIT)](src/memory/chrono/LICENSE).
