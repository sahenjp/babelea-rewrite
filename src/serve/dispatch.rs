use super::{stats, Memory};
use crate::engine::{bounded, pack_hits, BabeleaEngine, Evidence, QueryOptions};
use crate::facts::{Fact, TrustTier};
use crate::memory::{repack::build_repack_query, session::SessionConfig, MemoryTurn};
use crate::spanmdl::SpanQuery;
use crate::{json::Json, obj, text};
use std::borrow::BorrowMut;
use std::io::{Error, ErrorKind, Result};
use std::path::Path;

pub(super) fn bad(msg: impl Into<String>) -> Error {
    Error::new(ErrorKind::InvalidInput, msg.into())
}
pub(super) fn array<T: Into<Json>>(v: impl IntoIterator<Item = T>) -> Json {
    Json::Arr(v.into_iter().map(Into::into).collect())
}
pub(super) fn ids(v: &[u64]) -> Json {
    array(v.iter().map(u64::to_string))
}
pub(super) fn number(n: impl Into<f64>) -> Json {
    let n = n.into();
    if n.is_finite() {
        Json::Num(n.to_string())
    } else {
        Json::Null
    }
}
pub(super) fn fact_id(j: &Json) -> Result<u64> {
    j.parse_fact_id()
        .or_else(|| Json::from(j.str()?.strip_prefix('#')?).parse_fact_id())
        .ok_or_else(|| bad("expected an unsigned fact ID"))
}

pub(super) struct Args<'a>(pub &'a Json);

impl<'a> Args<'a> {
    pub fn get(&self, k: &str) -> Option<&'a Json> {
        self.0.get(k).filter(|v| **v != Json::Null)
    }
    pub fn string(&self, k: &str) -> Result<Option<&'a str>> {
        self.get(k).map(|v| v.str().ok_or_else(|| bad(format!("'{k}' must be a string")))).transpose()
    }
    pub fn need(&self, k: &str) -> Result<&'a str> {
        self.string(k)?.filter(|s| !s.trim().is_empty()).ok_or_else(|| bad(format!("missing string argument '{k}'")))
    }
    pub fn flag(&self, k: &str, d: bool) -> Result<bool> {
        self.get(k).map_or(Ok(d), |v| v.bool().ok_or_else(|| bad(format!("invalid '{k}'"))))
    }
    pub fn uint(&self, k: &str, d: u64) -> Result<u64> {
        self.get(k).map_or(Ok(d), |v| v.u64().ok_or_else(|| bad(format!("invalid '{k}'"))))
    }
    pub fn tokens(&self, k: &str, d: u32) -> Result<u32> {
        Ok(self.uint(k, d.into())?.min(131072) as u32)
    }
    pub fn day(&self, k: &str) -> Result<i32> {
        self.get(k).map_or_else(
            || Ok(text::today()),
            |v| v.i64().and_then(|d| d.try_into().ok()).ok_or_else(|| bad(format!("invalid '{k}'"))),
        )
    }
    fn ratio(&self, k: &str, d: f64, low: f64, high: f64) -> Result<f64> {
        self.get(k).map_or(Ok(d), |v| {
            v.f64().filter(|x| (low..=high).contains(x)).ok_or_else(|| bad(format!("invalid '{k}'")))
        })
    }
    pub fn strings(&self, k: &str) -> Result<Vec<String>> {
        let Some(v) = self.get(k) else { return Ok(vec![]) };
        let err = || bad(format!("'{k}' must be a string array"));
        v.arr().ok_or_else(err)?.iter().map(|v| v.str().map(str::to_owned).ok_or_else(err)).collect()
    }
    pub fn options(&self, budget: u32, top: u64, reason: bool) -> Result<QueryOptions> {
        let facet = self.string("facet")?;
        if facet.is_some_and(|f| f.trim().is_empty()) {
            return Err(bad("empty facet"));
        }
        Ok(QueryOptions {
            budget: self.tokens("budget_tokens", budget)?,
            excerpt: self.tokens("excerpt_tokens", 160)?,
            top_k: self.uint("top_k", top)?.min(4096) as usize,
            facet: facet.map(str::to_owned),
            anchors: self.strings("anchors")?,
            dedup: self.flag("dedup", reason)?.then(|| self.ratio("dedup_threshold", 0.88, 0.5, 1.)).transpose()?,
            multihop: self.flag("multihop", reason)?,
        })
    }
}

fn hits_json(hits: &[Evidence]) -> Json {
    array(hits.iter().map(|h|obj!{"fact_id"=>h.id.to_string(),"text"=>h.text.as_str(),"score"=>number(h.score),"source"=>h.source.as_str()}))
}

// Some legacy replies have fixed text independent of the structured result.
type Reply = (Option<String>, Json);

fn silent(result: Result<Json>) -> Result<Reply> {
    Ok((None, result?))
}

/// Matches the store's maximum session name length.
const MAX_ID_BYTES: usize = 256;

/// Ids reach sidecars and pack text, so they stay bounded and control-free.
fn check_id<'a>(key: &str, id: &'a str) -> Result<&'a str> {
    if id.is_empty() || id.len() > MAX_ID_BYTES || id.chars().any(char::is_control) {
        return Err(bad(format!("invalid {key}")));
    }
    Ok(id)
}

/// Optional session ids may be empty (preserving `--session ""`), but never
/// oversized or control-bearing.
fn check_optional_id<'a>(key: &str, id: &'a str) -> Result<&'a str> {
    if id.len() > MAX_ID_BYTES || id.chars().any(char::is_control) {
        return Err(bad(format!("invalid {key}")));
    }
    Ok(id)
}

fn session_id<'a>(a: &Args<'a>) -> Result<&'a str> {
    check_optional_id("session_id", a.string("session_id")?.unwrap_or("default"))
}

impl<M: BorrowMut<Memory>> BabeleaEngine<M> {
    pub fn call(&mut self, name: &str, args: &Json) -> Result<(String, Json)> {
        if !matches!(args, Json::Obj(_)) {
            return Err(bad("arguments must be an object"));
        }
        let a = Args(args);
        let name = name
            .strip_prefix("babelea_")
            .or_else(|| name.strip_prefix("babelea/"))
            .ok_or_else(|| bad("unknown tool"))?;
        let (message, result) = match name {
            "query" | "reason" | "session_turn" => silent(self.tool_recall(name, &a))?,
            "repack" => silent(self.tool_repack(&a))?,
            "upsert" => self.tool_upsert(&a)?,
            "tombstone" => self.tool_tombstone(&a)?,
            "compact" => silent(self.tool_compact(&a))?,
            "stats" => (Some(stats(self.memory.borrow_mut())?), self.stats()?),
            "memory_append" => silent(self.tool_memory_append(&a))?,
            "chrono_pack" => silent(self.tool_chrono_pack(&a))?,
            "span_search" => silent(self.tool_span_search(&a))?,
            "preconscious" => silent(self.tool_preconscious(&a))?,
            "stigmergy" => silent(self.tool_stigmergy(&a))?,
            "web_search" => silent(self.web_search(args))?,
            "issue_proof" => silent(self.issue_proof(args))?,
            "verify_proof" => silent(self.verify_proof(args))?,
            "sigma_capabilities" => (None, self.sigma_capabilities()),
            "sigma_bench" => silent(self.sigma_bench(a.uint("seed", 0x516a2026)?))?,
            _ => return Err(bad(format!("unknown tool '{name}'"))),
        };
        let text = message.unwrap_or_else(|| {
            result
                .get("pack_text")
                .or(result.get("markdown_table"))
                .and_then(Json::str)
                .map_or_else(|| result.to_string(), str::to_owned)
        });
        Ok((text, result))
    }

    fn tool_recall(&mut self, name: &str, a: &Args) -> Result<Json> {
        let reason = name == "reason" || a.flag("reason", false)?;
        let opt = a.options(if name == "query" { 500 } else { 256 }, if name == "query" { 16 } else { 24 }, reason)?;
        let in_session = name == "query" && a.get("session_id").is_some() && a.flag("kv_delta", true)?;
        if name == "session_turn" || in_session {
            self.tool_session_turn(a, &opt)
        } else {
            self.tool_query(a, &opt, reason)
        }
    }

    fn tool_session_turn(&mut self, a: &Args, opt: &QueryOptions) -> Result<Json> {
        let config = SessionConfig {
            budget_tokens: opt.budget,
            delta_budget_tokens: a.tokens("delta_budget_tokens", 64)?.min(opt.budget),
            prefix_ratio: a.ratio("resident_ratio", 0.55, 0.1, 0.85)? as f32,
            kv_delta: a.flag("kv_delta", true)?,
            ..Default::default()
        };
        let pin = a.get("pin_fact_id").map(fact_id).transpose()?;
        let session = session_id(a)?;
        let t = self.session_turn(session, a.need("query")?, opt, config, pin)?;
        let turn = t.turn as u64;
        Ok(obj! {
            "session_id" => session, "pack_text" => t.pack_text, "premise_text" => t.premise_text,
            "passthrough" => t.passthrough, "kv_delta_mode" => config.kv_delta,
            "kv_turn" => turn, "turn" => turn,
            "kv_prefix_text" => t.kv_prefix_text.as_str(), "prefix_text" => t.kv_prefix_text.as_str(),
            "resident_prefix_text" => t.kv_prefix_text,
            "prefix_tokens" => t.prefix_tokens as u64, "kv_prefix_tokens" => t.prefix_tokens as u64,
            "tail_delta_text" => t.tail_delta_text.as_str(), "fleeting_tail_text" => t.tail_delta_text,
            "delta_tokens" => t.delta_tokens as u64, "tail_tokens" => t.delta_tokens as u64,
            "total_tokens" => t.total_tokens as u64, "fact_ids" => ids(&t.emitted_fact_ids),
            "prefix_byte_identical" => t.prefix_byte_identical,
            "prefix_reused" => t.prefix_byte_identical && t.prefix_tokens > 0,
            "patch_count" => t.patches.len() as u64,
        })
    }

    fn tool_query(&mut self, a: &Args, opt: &QueryOptions, reason: bool) -> Result<Json> {
        let q = a.need("query")?;
        let (hits, reasoning) = self.retrieve(q, opt, reason)?;
        let (mut body, mut tokens) = pack_hits(&hits, opt.budget);
        let mut mode = if hits.is_empty() { "Silent" } else { "Intrinsic" }.to_string();
        let mut answer = Json::Null;
        let mut abstain = hits.is_empty();
        let mut why = Json::Null;
        let mut boundary = Json::Null;
        let mut symbolic = Json::Arr(vec![]);
        if let Some(found) = reasoning.filter(|_| reason) {
            let r = found.reasoning;
            if r.mode == crate::reasoning::EpistemicMode::KnownUnknownBoundary {
                boundary = r.premise.lines().next().map_or(Json::Null, Json::from);
            }
            mode = format!("{:?}", r.mode);
            abstain = r.abstain.is_some();
            why = r.abstain.map_or(Json::Null, |v| format!("{v:?}").into());
            if let Some(s) = r.answer.as_deref().filter(|_| !abstain) {
                let evidence = array(found.evidence.iter().map(String::as_str));
                symbolic = array([obj! { "answer" => s, "evidence" => evidence }]);
            }
            answer = r.answer.map_or(Json::Null, Json::from);
            // A silent reasoner adds no premise, so the retrieved passages stay.
            if !r.passthrough || hits.is_empty() {
                (body, tokens) = (r.premise, r.tokens);
            }
        }
        if a.flag("gate", false)? && abstain {
            (body, tokens) = bounded("[EVIDENCE: INSUFFICIENT]", opt.budget);
        }
        let slots = if a.flag("emit_slots", reason)? { array(body.lines()) } else { Json::Arr(vec![]) };
        let coverage = crate::reasoning::QueryContentMatcher::new(q).coverage(&body);
        let delta_hits = hits.iter().filter(|h| h.source == "delta").count();
        Ok(obj! {
            "passthrough" => body.is_empty(), "pack_text" => body.as_str(), "intrinsic_premise" => body,
            "total_tokens" => tokens as u64, "hits" => hits_json(&hits),
            "base_hits" => (hits.len() - delta_hits) as u64, "delta_hits" => delta_hits as u64,
            "fact_ids" => array(hits.iter().map(|h| h.id.to_string())),
            "known_facts" => array(hits.iter().map(|h| h.text.as_str())), "unknown_boundary" => boundary,
            "epistemic_mode" => mode, "best_synthesis" => answer, "symbolic_candidates" => symbolic,
            "abstain" => abstain, "abstain_reason" => why, "query_coverage" => number(coverage), "slots" => slots,
            "cross_script_phonetic_hits" => hits.iter().filter(|h| h.phonetic).count() as u64,
        })
    }

    fn tool_repack(&mut self, a: &Args) -> Result<Json> {
        let mut opt = a.options(256, 32, false)?;
        opt.anchors.extend(a.strings("spec_texts")?);
        let q = build_repack_query(
            a.need("original_request")?,
            &a.strings("state_texts")?,
            a.string("next_task")?.unwrap_or(""),
            a.string("checkpoint")?.unwrap_or("StageBoundary").parse().unwrap(),
        );
        let r = self.repack(&q, &opt)?;
        Ok(
            obj! {"passthrough"=>r.pack_text.is_empty(),"pack_text"=>r.pack_text,"total_tokens"=>r.total_tokens as u64,"fact_ids"=>ids(&r.selected_ids)},
        )
    }

    fn tool_upsert(&mut self, a: &Args) -> Result<Reply> {
        let old = a.get("supersede_fact_id").map(fact_id).transpose()?;
        let tier = match a.string("trust_tier")? {
            Some(s) => TrustTier::from_str(s).ok_or_else(|| bad("invalid trust_tier"))?,
            None => TrustTier::L0Staging,
        };
        let pack = a.string("pack")?.unwrap_or("live");
        let f =
            Fact::statement(0, a.need("text")?, pack, text::today(), tier).with_title(a.string("title")?.unwrap_or(""));
        let out = self.upsert(f, a.string("session")?.unwrap_or(pack), old, a.flag("auto_supersede", false)?)?;
        let result = obj! {"fact_id"=>out.id.to_string(),"fact_ids"=>ids(&[out.id]),"superseded_ids"=>ids(&out.superseded),
        "protected_ids"=>ids(&out.disputed),"quarantined_directive"=>out.quarantined.is_some(),"disputed_fork"=>!out.disputed.is_empty(),
        "trust_tier"=>self.state.facts().effective_tier(out.id).unwrap_or(tier).as_str(),"delta_facts"=>self.memory.borrow().main.views()[1].seg.len() as u64};
        Ok((Some(format!("saved #{}", out.id)), result))
    }

    fn tool_tombstone(&mut self, a: &Args) -> Result<Reply> {
        let id = fact_id(a.get("fact_id").ok_or_else(|| bad("missing fact_id"))?)?;
        self.tombstone(id)?;
        let dead = self.memory.borrow().main.views()[0].dead.len() as u64;
        Ok((Some(format!("deleted #{id}")), obj! {"fact_id"=>id.to_string(),"tombstoned"=>true,"base_dead"=>dead}))
    }

    fn tool_compact(&mut self, a: &Args) -> Result<Json> {
        if let Some(p) = a.string("out_path")? {
            let bound = self.memory.borrow().main.path();
            if Path::new(p) != bound && Path::new(p).canonicalize()? != bound.canonicalize()? {
                return Err(bad("out_path must match the bound store"));
            }
        }
        self.compact()?;
        self.stats()
    }

    fn tool_memory_append(&mut self, a: &Args) -> Result<Json> {
        let body = a.need("text")?;
        let turn = MemoryTurn {
            session: check_id("session_id", a.need("session_id")?)?.into(),
            turn_id: check_id("turn_id", a.need("turn_id")?)?.into(),
            text: body.into(),
            day: a.day("day")?,
            speaker: text::split_speaker(body).0.map(str::to_owned),
        };
        let n = self.memory_append(turn, a.get("fact_id").map(fact_id).transpose()?)?;
        Ok(obj! {"turn_index"=>n.saturating_sub(1) as u64,"memory_turns"=>n as u64})
    }

    fn tool_preconscious(&mut self, a: &Args) -> Result<Json> {
        let opt = a.options(64, 16, true)?;
        let (novel, hits) =
            self.preconscious(session_id(a)?, a.need("stream_text")?, a.string("task_context")?, &opt)?;
        let (body, n) = pack_hits(&hits, opt.budget);
        Ok(obj! {"passthrough"=>body.is_empty(),"triggered"=>!novel.is_empty(),"novel_triggers"=>array(novel),
        "delta_slots"=>array(body.lines()),"delta_premise"=>body.as_str(),"pack_text"=>body,"delta_tokens"=>n as u64})
    }

    fn tool_stigmergy(&mut self, a: &Args) -> Result<Json> {
        let q = a.need("query")?;
        let opt = a.options(256, 24, false)?;
        let waves = a.uint("max_waves", self.state.config.stigmergy_max_waves as u64)? as usize;
        let r = self.stigmergy(q, &opt, waves)?;
        let shards = array(
            r.activated_shards
                .into_iter()
                .map(|s| obj! {"shard"=>s.shard,"wave"=>s.wave as u64,"top_score"=>number(s.top_score)}),
        );
        Ok(obj! {"passthrough"=>r.passthrough,"waves_fired"=>r.waves_fired as u64,"activated_shards"=>shards,
        "blackboard_symbols"=>array(crate::federated::extract_blackboard_symbols(&r.intrinsic_premise)),
        "slots"=>array(r.hits.into_iter().map(|h|h.hit.text)),"total_tokens"=>r.total_tokens as u64,
        "intrinsic_premise"=>r.intrinsic_premise.as_str(),"pack_text"=>r.intrinsic_premise})
    }

    fn tool_chrono_pack(&mut self, a: &Args) -> Result<Json> {
        let day = a.get("query_day").map(|_| a.day("query_day")).transpose()?;
        let pack = self.chrono_pack(a.need("query")?, a.tokens("budget_tokens", 500)?, day)?;
        let hits = array(pack.turns.iter().map(|hit| {
            let t = hit.turn;
            obj! {
                "fact_id"=>t.fact_id.map_or(Json::Null, |id| id.to_string().into()),
                "session_id"=>t.session_id.as_str(), "turn_id"=>t.id.as_str(), "speaker"=>t.speaker.as_str(),
                "date"=>t.date.map_or(Json::Null, |d| d.to_string().into()),
                "text"=>hit.excerpt.unwrap_or(&t.text), "score"=>number(hit.score)
            }
        }));
        Ok(obj! {
            "passthrough"=>pack.context.is_empty(), "pack_text"=>pack.context,
            "total_tokens"=>pack.estimated_tokens as u64, "hits"=>hits
        })
    }

    fn tool_span_search(&mut self, a: &Args) -> Result<Json> {
        let mut query = SpanQuery::new(a.need("query")?, a.tokens("budget_tokens", 500)?);
        query.as_of = Some(a.day("query_day")?);
        query.max_spans = a.uint("max_spans", query.max_spans as u64)?.min(4096) as usize;
        query.max_span_tokens = a.tokens("max_span_tokens", query.max_span_tokens)?;
        query.neighbor_turns = a.flag("neighbor_turns", query.neighbor_turns)?;
        query.ground_dates = a.flag("ground_dates", query.ground_dates)?;
        let pack = self.span_search(&query)?;
        let spans = array(pack.spans.into_iter().map(|s| obj! {
            "source"=>s.source, "record_id"=>s.record_id, "text"=>s.text, "rendered"=>s.rendered,
            "byte_start"=>s.bytes.start as u64, "byte_end"=>s.bytes.end as u64, "line"=>s.line as u64,
            "role"=>format!("{:?}", s.role), "gain_bits"=>number(s.gain_bits)
        }));
        let coverage = pack.coverage;
        Ok(obj! {
            "pack_text"=>pack.packed, "total_tokens"=>pack.total_tokens as u64, "spans"=>spans,
            "verdict"=>format!("{:?}", coverage.verdict), "confidence"=>number(coverage.confidence),
            "missing"=>array(coverage.missing), "explained_bits"=>number(coverage.explained_bits),
            "total_bits"=>number(coverage.total_bits)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::EngineConfig;
    use crate::store::Store;

    fn engine() -> BabeleaEngine<Memory> {
        let dir = std::env::temp_dir().join(format!("bab-dispatch-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        BabeleaEngine::new(
            Memory::new(Store::open(&dir.join("main"), true).unwrap(), vec![]),
            EngineConfig::default(),
        )
        .unwrap()
    }

    fn append(e: &mut BabeleaEngine<Memory>, session: &str, turn: &str) -> Result<(String, Json)> {
        e.call(
            "babelea_memory_append",
            &obj! {"session_id"=>session, "turn_id"=>turn, "text"=>"The Orion gateway is in Tokyo."},
        )
    }

    #[test]
    fn ids_with_control_characters_are_rejected() {
        let long = "x".repeat(MAX_ID_BYTES + 1);
        for bad in ["s\nleak", "s\rx", "s\u{0}", "s\u{7}", "", long.as_str()] {
            assert!(check_id("session_id", bad).is_err(), "{bad:?}");
        }
        let full = "x".repeat(MAX_ID_BYTES);
        for good in ["s", "turn-42", "セッション", full.as_str()] {
            assert!(check_id("session_id", good).is_ok(), "{good:?}");
        }
        assert!(check_optional_id("session_id", "").is_ok());
        assert!(check_optional_id("session_id", &long).is_err());
        assert!(check_optional_id("session_id", "s\nleak").is_err());
    }

    #[test]
    fn memory_append_validates_ids_at_the_boundary() {
        let mut e = engine();
        assert!(append(&mut e, "s\nleak", "t").is_err());
        assert!(append(&mut e, "s", "t\u{0}").is_err());
        let long = "x".repeat(MAX_ID_BYTES + 1);
        assert!(append(&mut e, &long, "t").is_err());
        let ok_200 = "x".repeat(200);
        assert!(append(&mut e, &ok_200, "t").is_ok());
        assert!(append(&mut e, "s", "t").is_ok());
    }
}
