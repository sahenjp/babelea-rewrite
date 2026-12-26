use crate::{json::Json, obj};

fn tool(name: &str, description: &str, required: &str, fields: &str) -> Json {
    let properties = fields.split_whitespace().map(|key| (key.into(), property(key))).collect();
    let schema = obj! {
        "type" => "object",
        "properties" => Json::Obj(properties),
        "required" => Json::Arr(required.split_whitespace().map(Json::from).collect()),
    };
    obj! {"name" => format!("babelea_{name}"), "description" => description, "inputSchema" => schema}
}

fn property(key: &str) -> Json {
    let kind = match key {
        "fact_id" | "supersede_fact_id" | "pin_fact_id" => return id_schema(),
        "fact_ids" | "revoked_fact_ids" => return obj! {"type" => "array", "items" => id_schema()},
        "spans" => {
            let fields = obj! {
                "fact_id" => id_schema(),
                "byte_start" => obj! {"type" => "integer", "minimum" => 0u64},
                "byte_len" => obj! {"type" => "integer", "minimum" => 1u64, "maximum" => 65535u64},
                "trust_tier" => obj! {"type" => "integer", "minimum" => 0u64, "maximum" => 4u64},
            };
            let item = obj! {
                "type" => "object",
                "properties" => fields,
                "required" => Json::Arr(vec!["fact_id".into(), "byte_start".into(), "byte_len".into()]),
            };
            return obj! {"type" => "array", "items" => item, "minItems" => 1u64, "maxItems" => 4096u64};
        }
        "anchors" | "state_texts" | "spec_texts" | "include_domains" => {
            return obj! {"type" => "array", "items" => obj! {"type" => "string"}};
        }
        "multihop"
        | "reason"
        | "dedup"
        | "gate"
        | "emit_slots"
        | "kv_delta"
        | "auto_supersede"
        | "force_core"
        | "pin"
        | "force_refresh"
        | "unsat_checked"
        | "check_engine_liveness"
        | "require_unsat_checked"
        | "full_source_audit" => "boolean",
        "memory_ratio" | "resident_ratio" | "dedup_threshold" => "number",
        "budget_tokens"
        | "delta_budget_tokens"
        | "excerpt_tokens"
        | "max_excerpt_tokens"
        | "top_k"
        | "day"
        | "query_day"
        | "salience"
        | "max_slots"
        | "max_waves"
        | "max_results"
        | "ttl_secs"
        | "as_of_day"
        | "min_trust_tier"
        | "default_span_trust_tier"
        | "manifest_gen"
        | "expected_manifest_gen"
        | "required_as_of_day"
        | "required_min_trust_tier"
        | "seed" => "integer",
        _ => "string",
    };
    obj! {"type" => kind}
}

fn id_schema() -> Json {
    obj! {"oneOf" => Json::Arr(vec![
        obj! {"type" => "string", "pattern" => "^#?[0-9]+$"},
        obj! {"type" => "integer", "minimum" => 0u64},
    ])}
}

pub(super) fn tools() -> Json {
    Json::Arr(vec![
        tool(
            "query",
            "Search English and Japanese passages within a token budget.",
            "query",
            "query budget_tokens excerpt_tokens top_k anchors facet reason multihop dedup dedup_threshold \
             gate emit_slots session_id kv_delta delta_budget_tokens",
        ),
        tool(
            "reason",
            "Find linked facts and compute a grounded answer.",
            "query",
            "query budget_tokens top_k anchors facet multihop dedup dedup_threshold gate",
        ),
        tool(
            "repack",
            "Pack evidence for a task checkpoint.",
            "original_request",
            "original_request state_texts spec_texts next_task checkpoint budget_tokens top_k facet",
        ),
        tool(
            "upsert",
            "Save a fact with optional trust and replacement policy.",
            "text",
            "text session pack title trust_tier supersede_fact_id auto_supersede",
        ),
        tool("tombstone", "Retire a live fact.", "fact_id", "fact_id"),
        tool("compact", "Fold the log into the bound store.", "", "out_path"),
        tool(
            "memory_append",
            "Record an episodic turn, optionally linked to a fact.",
            "session_id turn_id text",
            "session_id turn_id text day fact_id",
        ),
        tool("memory_pack", "Recall relevant turns.", "query", "query query_day budget_tokens max_excerpt_tokens"),
        tool(
            "hybrid_pack",
            "Share one budget between facts and turns.",
            "query",
            "query query_day budget_tokens memory_ratio anchors facet dedup dedup_threshold",
        ),
        tool(
            "neveremem_ingest",
            "Distill text into the bound Markdown repository.",
            "text",
            "text repo_dir today salience audience force_core pin",
        ),
        tool(
            "neveremem_inject",
            "Pack core, relevant and pinned memories.",
            "query",
            "query repo_dir today budget_tokens audience max_slots",
        ),
        tool("neveremem_decay", "Age and archive expired entries.", "", "repo_dir today"),
        tool(
            "session_turn",
            "Freeze the first prefix and deliver subsequent deltas.",
            "query",
            "query session_id budget_tokens excerpt_tokens resident_ratio top_k pin_fact_id kv_delta \
             delta_budget_tokens",
        ),
        tool(
            "preconscious",
            "Retrieve evidence for newly seen identifiers.",
            "stream_text",
            "stream_text session_id task_context budget_tokens top_k",
        ),
        tool(
            "stigmergy",
            "Relay shared symbols across mounted shards.",
            "query",
            "query anchors budget_tokens top_k max_waves",
        ),
        tool("stats", "Count live facts, turns and shards.", "", ""),
        tool(
            "web_search",
            "Search loopback RustXNG and pack verified claims.",
            "query",
            "query rustxng_url budget_tokens include_domains max_results ttl_secs cache_dir force_refresh",
        ),
        tool(
            "issue_proof",
            "Seal source spans selected by query, fact IDs or byte ranges.",
            "",
            "bsrc_text bsrc_path spans fact_ids query top_k budget_tokens as_of_day manifest_gen \
             min_trust_tier default_span_trust_tier unsat_checked check_engine_liveness",
        ),
        tool(
            "verify_proof",
            "Check an evidence certificate against its source and optional trusted commitment.",
            "",
            "bsrc_text bsrc_path certificate_hex proof_path expected_merkle_root_hex \
             expected_commitment_hex expected_manifest_gen required_as_of_day required_min_trust_tier \
             require_unsat_checked check_engine_liveness full_source_audit revoked_fact_ids",
        ),
        tool("sigma_capabilities", "List proof and benchmark features.", "", "probe_query"),
        tool("sigma_bench", "Run a seeded local smoke suite.", "", "seed"),
    ])
}
