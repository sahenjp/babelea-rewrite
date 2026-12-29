use super::dispatch::{array, bad, fact_id, number, Args};
use super::Memory;
use crate::engine::BabeleaEngine;
use crate::proof::{self, IssueProofRequest, ProofSpan, VerifyProofRequest};
use crate::store::canonical;
use crate::whatif::{AtomKind, UnsatEngine};
use crate::{json::Json, obj, web::WebCache};
use std::borrow::BorrowMut;
use std::collections::HashSet;
use std::io::{Error, Read, Result};
use std::path::{Path, PathBuf};
use std::time::Duration;

/// Largest source a proof is taken over; bigger inputs are refused, not parsed.
const MAX_BSRC: usize = 16 << 20;

/// Reads a file refusing sizes past the proof-source cap.
fn read_capped(p: &Path) -> Result<Vec<u8>> {
    let mut data = vec![];
    std::fs::File::open(p)?.take(MAX_BSRC as u64 + 1).read_to_end(&mut data)?;
    if data.len() > MAX_BSRC {
        return Err(bad("file over 16 MiB"));
    }
    Ok(data)
}

/// Linear substring search: Two-Way on text, KMP over raw bytes.
fn find_sub(hay: &[u8], needle: &[u8]) -> Option<usize> {
    if let (Ok(h), Ok(n)) = (str::from_utf8(hay), str::from_utf8(needle)) {
        return h.find(n);
    }
    if needle.is_empty() {
        return Some(0);
    }
    if hay.len() < needle.len() {
        return None;
    }
    let mut fail = vec![0usize; needle.len()];
    let (mut i, mut j) = (1, 0);
    while i < needle.len() {
        if needle[i] == needle[j] {
            fail[i] = j + 1;
            i += 1;
            j += 1;
        } else if j > 0 {
            j = fail[j - 1];
        } else {
            fail[i] = 0;
            i += 1;
        }
    }
    let (mut i, mut j) = (0, 0);
    while i < hay.len() {
        if hay[i] == needle[j] {
            i += 1;
            j += 1;
            if j == needle.len() {
                return Some(i - j);
            }
        } else if j > 0 {
            j = fail[j - 1];
        } else {
            i += 1;
        }
    }
    None
}

fn hex(data: &[u8]) -> String {
    use std::fmt::Write;
    data.iter().fold(String::with_capacity(data.len() * 2), |mut s, b| {
        write!(s, "{b:02x}").unwrap();
        s
    })
}

fn unhex(s: &str) -> Result<Vec<u8>> {
    if !s.is_ascii() || !s.len().is_multiple_of(2) {
        return Err(bad("invalid certificate_hex"));
    }
    (0..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16).map_err(Error::other)).collect()
}

fn tier(a: &Args, key: &str, default: u8) -> Result<u8> {
    let n = a.uint(key, default as u64)?;
    if n > 4 {
        return Err(bad("trust tier outside 0..4"));
    }
    Ok(n as u8)
}

fn span_json(s: &ProofSpan) -> Json {
    obj! {"fact_id"=>s.fact_id.to_string(),"byte_start"=>s.byte_start as u64,"byte_len"=>s.byte_len as u64,"trust_tier"=>s.trust_tier as u64}
}

fn digest(a: &Args, k: &str) -> Result<Option<[u8; 32]>> {
    a.string(k)?.map(|s| proof::parse_hex32(s).ok_or_else(|| bad(format!("invalid {k}")))).transpose()
}

/// Where a proof's source bytes came from.
enum Origin {
    /// Passed in by the caller.
    Given,
    /// A file the caller did not name.
    File(PathBuf),
    /// Assembled from the live facts.
    Live,
}

/// Fact ids cited by a certificate: 16-byte spans after its 64-byte header.
fn cited_ids(cert: &[u8]) -> Vec<u64> {
    let count = cert.get(24..28).map_or(0, |b| u32::from_le_bytes(b.try_into().unwrap()));
    let spans = cert.get(64..).unwrap_or(&[]).as_chunks::<16>().0.iter().take(count as usize);
    spans.map(|s| u64::from_le_bytes(s[..8].try_into().unwrap())).collect()
}

impl<M: BorrowMut<Memory>> BabeleaEngine<M> {
    fn root(&self) -> &Path {
        self.memory.borrow().main.path().parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."))
    }
    fn read_bound(&self, p: &Path, ext: &str) -> Result<Vec<u8>> {
        let root = self.root().canonicalize()?;
        let p = if p.is_absolute() { p.to_owned() } else { root.join(p) };
        if p.extension().is_none_or(|s| s != ext)
            || !p.symlink_metadata()?.is_file()
            || p.canonicalize()?.parent() != Some(&root)
        {
            return Err(bad(format!("expected a bound .{ext} file")));
        }
        read_capped(&p)
    }
    /// The named or bound source, else the live facts in id order.
    fn source(&self, a: &Args) -> Result<(Vec<u8>, Origin)> {
        if let Some(s) = a.string("bsrc_text")? {
            if s.len() > MAX_BSRC {
                return Err(bad("bsrc_text over 16 MiB"));
            }
            return Ok((s.as_bytes().to_vec(), Origin::Given));
        }
        if let Some(s) = a.string("bsrc_path")? {
            return Ok((self.read_bound(Path::new(s), "bsrc")?, Origin::Given));
        }
        if let Some(p) = &self.state.config.default_bsrc_path {
            return Ok((read_capped(p)?, Origin::File(p.clone())));
        }
        let p = self.memory.borrow().main.path().with_extension("bsrc");
        if p.exists() {
            let p = std::path::absolute(p)?;
            return Ok((self.read_bound(&p, "bsrc")?, Origin::File(p)));
        }
        let facts = self.state.facts();
        Ok((self.concatenated(facts.facts().filter(|f| facts.is_live(f.id)).map(|f| f.id)), Origin::Live))
    }
    /// One line per fact, so later unrelated writes cannot change the bytes.
    fn concatenated(&self, ids: impl Iterator<Item = u64>) -> Vec<u8> {
        let mut seen = HashSet::new();
        let mut data = vec![];
        for f in ids.filter(|&id| seen.insert(id)).filter_map(|id| self.state.facts().get(id)) {
            data.extend(f.text.as_bytes());
            data.push(b'\n');
        }
        data
    }
    fn bound_span(&self, s: &ProofSpan, src: &[u8], day: i32) -> bool {
        let start = s.byte_start as usize;
        self.state.facts().get(s.fact_id).is_some_and(|f| {
            self.state.facts().is_live(f.id)
                && f.validity.from.is_none_or(|d| d <= day)
                && f.validity.to.is_none_or(|d| d >= day)
                && src.get(start..start + s.byte_len as usize) == Some(f.text.as_bytes())
        })
    }
    /// Checks span bindings and consistency across the cited facts.
    fn consistent(&self, spans: &[ProofSpan], src: &[u8], day: i32) -> bool {
        let mut solver = UnsatEngine::new();
        let added = spans.iter().all(|s| {
            let Some(f) = self.state.facts().get(s.fact_id).filter(|_| self.bound_span(s, src, day)) else {
                return false;
            };
            let slot = f
                .slot_key
                .as_ref()
                .map_or_else(|| format!("fact:{}", f.id), |k| format!("{}:{}", k.subject, k.predicate));
            let value = f.object.as_ref().unwrap_or(&f.text).to_lowercase();
            solver.add(AtomKind::Equality { slot, value, label: f.text.clone() }).is_ok()
        });
        added && solver.check().sat
    }
    /// Caps each span at its fact's current tier and refuses disputed forks.
    fn cap_to_live(&self, spans: &mut [ProofSpan]) -> Result<()> {
        let facts = self.state.facts();
        for s in spans {
            if facts.is_challenger(s.fact_id) {
                return Err(bad(format!("#{} is disputed", s.fact_id)));
            }
            s.trust_tier = s.trust_tier.min(facts.effective_tier(s.fact_id).map_or(0, |t| t as u8));
        }
        Ok(())
    }
    pub fn issue_proof(&mut self, args: &Json) -> Result<Json> {
        let a = &Args(args);
        if !self.state.config.allow_bproof_verifier {
            return Err(bad("proofs disabled"));
        }
        self.facts()?;
        let day = a.day("as_of_day")?;
        let check = a.flag("check_engine_liveness", true)?;
        let default = tier(a, "default_span_trust_tier", 2)?;
        let min = tier(a, "min_trust_tier", 2)?;
        let mut spans = vec![];
        let (src, origin);
        if let Some(values) = a.get("spans") {
            (src, origin) = self.source(a)?;
            let rows = values.arr().filter(|v| v.len() <= 4096).ok_or_else(|| bad("invalid spans"))?;
            for row in rows {
                let row = Args(row);
                spans.push(ProofSpan {
                    fact_id: fact_id(row.get("fact_id").ok_or_else(|| bad("missing fact_id"))?)?,
                    byte_start: row.uint("byte_start", u64::MAX)?.try_into().map_err(Error::other)?,
                    byte_len: row.uint("byte_len", 0)?.try_into().map_err(Error::other)?,
                    trust_tier: tier(&row, "trust_tier", default)?,
                    flags: 0,
                });
            }
        } else {
            let ids = match a.get("fact_ids") {
                Some(ids) => ids
                    .arr()
                    .filter(|v| v.len() <= 4096)
                    .ok_or_else(|| bad("invalid fact_ids"))?
                    .iter()
                    .map(fact_id)
                    .collect::<Result<Vec<_>>>()?,
                None => {
                    let hits = self.query(a.need("query")?, &a.options(256, 16, false)?)?;
                    // Mounted hits have no fact here and cannot be certified.
                    hits.into_iter().map(|h| h.id).filter(|&id| self.state.facts().get(id).is_some()).collect()
                }
            };
            (src, origin) = match self.source(a)? {
                // Only the cited facts, so the snapshot holds nothing else.
                (_, Origin::Live) => (self.concatenated(ids.iter().copied()), Origin::Live),
                named => named,
            };
            for id in ids {
                let text = self.state.facts().get(id).ok_or_else(|| bad("unknown fact_id"))?.text.as_bytes();
                if text.is_empty() {
                    return Err(bad("empty fact"));
                }
                let start = find_sub(&src, text).ok_or_else(|| bad("fact missing from source"))?;
                spans.push(ProofSpan {
                    fact_id: id,
                    byte_start: start.try_into().map_err(Error::other)?,
                    byte_len: text.len().try_into().map_err(Error::other)?,
                    trust_tier: default,
                    flags: 0,
                });
            }
        }
        if spans.is_empty() {
            return Err(bad("no spans to certify"));
        }
        if check {
            self.cap_to_live(&mut spans)?;
        }
        if spans.iter().any(|s| s.trust_tier < min || check && !self.bound_span(s, &src, day)) {
            return Err(bad("untrusted, stale or unbound span"));
        }
        let unsat_checked = a.flag("unsat_checked", false)? && self.consistent(&spans, &src, day);
        let req = IssueProofRequest {
            spans,
            manifest_gen: a.uint("manifest_gen", self.memory.borrow().main.views()[0].seg.gen())?,
            as_of_day: day,
            unsat_checked,
        };
        let cert = proof::issue_proof(&src, &req).map_err(bad)?;
        let mut out = obj! {"certificate_hex"=>hex(&cert.cert),"commitment_digest_hex"=>hex(&cert.commitment),"bsrc_merkle_root_hex"=>hex(&cert.merkle_root),
            "header_bytes"=>64u64,"total_bytes"=>cert.cert.len() as u64,"bsrc_num_pages"=>cert.page_count as u64,
            "manifest_gen"=>req.manifest_gen,"as_of_day"=>Json::Num(day.to_string()),"unsat_checked"=>req.unsat_checked,
            "num_spans"=>req.spans.len() as u64,"packed_spans"=>array(req.spans.iter().map(span_json))};
        // A source the caller did not name is handed back, so the proof stays checkable.
        if let Json::Obj(fields) = &mut out {
            match origin {
                Origin::Given => {}
                Origin::File(p) => fields.push(("bsrc_path".into(), p.display().to_string().into())),
                Origin::Live => fields.push(("bsrc_text".into(), String::from_utf8_lossy(&src).into_owned().into())),
            }
        }
        Ok(out)
    }
    pub fn verify_proof(&mut self, args: &Json) -> Result<Json> {
        let a = &Args(args);
        if !self.state.config.allow_bproof_verifier {
            return Err(bad("proofs disabled"));
        }
        self.facts()?;
        let cert = match a.string("certificate_hex")? {
            Some(s) => unhex(s)?,
            None => self.read_bound(Path::new(a.need("proof_path")?), "bproof")?,
        };
        let (mut src, origin) = self.source(a)?;
        if matches!(origin, Origin::Live) {
            let cited = self.concatenated(cited_ids(&cert).into_iter());
            if cert.get(32..64) == Some(&proof::merkle_root(&cited).0[..]) {
                src = cited;
            }
        }
        let check = a.flag("check_engine_liveness", true)?;
        let mut req = VerifyProofRequest {
            expected_merkle_root: digest(a, "expected_merkle_root_hex")?,
            expected_commitment: digest(a, "expected_commitment_hex")?,
            manifest_gen: a.get("expected_manifest_gen").map(|_| a.uint("expected_manifest_gen", 0)).transpose()?,
            as_of_day: a.get("required_as_of_day").map(|_| a.day("required_as_of_day")).transpose()?,
            min_trust_tier: tier(a, "required_min_trust_tier", 0)?,
            require_unsat_checked: a.flag("require_unsat_checked", false)?,
            cited_pages_only: !a.flag("full_source_audit", true)?,
            ..Default::default()
        };
        if let Some(v) = a.get("revoked_fact_ids") {
            req.revoked_fact_ids =
                v.arr().ok_or_else(|| bad("expected array"))?.iter().map(fact_id).collect::<Result<_>>()?
        }
        if check {
            for f in self.state.facts().facts() {
                if !self.state.facts().is_live(f.id) {
                    req.revoked_fact_ids.push(f.id)
                } else if let Some(t) = self.state.facts().effective_tier(f.id) {
                    req.live_trust_tiers.push((f.id, t as u8))
                }
            }
        }
        // Without a trusted root or commitment the certificate only vouches for itself.
        let anchored = req.expected_merkle_root.is_some() || req.expected_commitment.is_some();
        let mut v = proof::verify_proof(&cert, &src, &req);
        if v.valid && req.require_unsat_checked && !anchored {
            v.valid = false;
            v.failure_code = Some("UNANCHORED".into());
            v.verified_spans.clear();
        }
        if v.valid {
            let day = i32::from_le_bytes(cert[16..20].try_into().unwrap());
            if v.verified_spans.is_empty() || check && v.verified_spans.iter().any(|s| !self.bound_span(s, &src, day)) {
                v.valid = false;
                v.failure_code = Some("SPAN_BINDING_MISMATCH".into());
                v.verified_spans.clear();
            } else if check && v.verified_spans.iter().any(|s| self.state.facts().is_challenger(s.fact_id)) {
                v.valid = false;
                v.failure_code = Some("DISPUTED_FACT".into());
                v.verified_spans.clear();
            }
        }
        if check {
            for s in &mut v.verified_spans {
                let live = self.state.facts().effective_tier(s.fact_id).map_or(0, |t| t as u8);
                s.trust_tier = s.trust_tier.min(live);
            }
        }
        Ok(
            obj! {"anchored"=>anchored,"valid"=>v.valid,"failure_code"=>v.failure_code.map_or(Json::Null,Json::from),"verified_spans"=>v.verified_spans.len() as u64,
            "packed_spans"=>array(v.verified_spans.iter().map(span_json)),"elapsed_ns"=>v.elapsed_ns,"within_100us_sla"=>v.within_100us_sla},
        )
    }

    pub fn sigma_capabilities(&self) -> Json {
        obj! {"sigma_phase"=>9u64,"protocol"=>"babelea","bproof_header_bytes"=>64u64,"bproof_span_bytes"=>16u64,"bproof_page_bytes"=>proof::PAGE_BYTES as u64,
        "bound_bpack"=>self.memory.borrow().main.path().display().to_string(),
        "feature_toggles"=>obj!{"bproof_verifier"=>self.state.config.allow_bproof_verifier,"benchmark_suite"=>self.state.config.allow_benchmark_suite},
        "coprocessor"=>obj!{"attached"=>false,"active"=>false},"methods"=>array(["babelea_issue_proof","babelea_verify_proof","babelea_sigma_capabilities","babelea_sigma_bench"])}
    }
    pub fn sigma_bench(&self, seed: u64) -> Result<Json> {
        if !self.state.config.allow_benchmark_suite {
            return Err(bad("benchmark disabled"));
        }
        let r = proof::sigma_bench(seed);
        Ok(
            obj! {"seed"=>seed,"all_passed"=>r.all_passed,"overall_score"=>number(r.overall_score),"markdown_table"=>r.markdown_table,"mean_verify_ns"=>r.mean_verify_ns,
            "dimensions"=>array(r.dimensions.into_iter().map(|d|obj!{"name"=>d.name,"passed"=>d.passed as u64,"total"=>d.total as u64}))},
        )
    }
    pub fn web_search(&self, args: &Json) -> Result<Json> {
        let a = &Args(args);
        let root = canonical(self.root())?;
        // Resolve both sides alike, or symlinked roots and verbatim prefixes never match.
        let dir = canonical(&root.join(a.string("cache_dir")?.unwrap_or(".babelea-web")))?;
        let sub = dir.strip_prefix(&root).map_err(|_| bad("cache_dir outside store directory"))?;
        web_result(&root, sub, a)
    }
}

pub(super) fn web_result(root: &Path, dir: &Path, a: &Args) -> Result<Json> {
    let cache = WebCache::open(root, dir, Duration::from_secs(a.uint("ttl_secs", 900)?)).map_err(Error::other)?;
    let query = a.need("query")?;
    let endpoint = a.string("rustxng_url")?.unwrap_or("http://127.0.0.1:29483");
    let budget = a.tokens("budget_tokens", 500)?;
    let domains = a.strings("include_domains")?;
    let limit = a.uint("max_results", u64::MAX)? as usize;
    let out = cache
        .search_filtered(endpoint, query, a.flag("force_refresh", false)?, &domains, limit)
        .map_err(Error::other)?;
    let v = proof::verify_proof(&out.bproof, &out.bsrc, &Default::default());
    if !v.valid {
        return Err(bad("web cache verification failed"));
    }
    let mut pack = String::new();
    let mut used = 0;
    let mut spans = vec![];
    for (claim, s) in out.claims.promoted.iter().zip(v.verified_spans) {
        let line = if pack.is_empty() { claim.text.clone() } else { format!("{pack}\n{}", claim.text) };
        let (cut, n) = crate::lex::fit_tokens(line.as_bytes(), budget);
        if cut < line.len() {
            continue;
        }
        spans.push(obj!{"fact_id"=>s.fact_id.to_string(),"url"=>claim.url.as_str(),"statement"=>claim.text.as_str(),
            "bsrc_byte_start"=>s.byte_start as u64,"bsrc_byte_len"=>s.byte_len as u64,"tokens"=>n.saturating_sub(used) as u64,"trust_tier"=>"L0Staging"});
        pack = line;
        used = n;
    }
    let key = WebCache::key(endpoint, query, &domains, limit);
    let path = |ext: &str| root.join(dir).join(format!("{key}.{ext}")).display().to_string();
    Ok(
        obj! {"provider"=>"RustXNG","query"=>query,"cache_hit"=>out.cached,"cache_key"=>key.as_str(),"pack_text"=>pack.as_str(),"packed_text"=>pack,
        "budget_tokens"=>budget as u64,"used_tokens"=>used as u64,"total_tokens"=>used as u64,"packed_spans"=>Json::Arr(spans),
        "quarantined_injection_count"=>out.claims.quarantined_count() as u64,"total_quarantined_claims"=>out.claims.quarantined_count() as u64,
        "promoted_l1_count"=>0u64,"bsrc_path"=>path("bsrc"),"bproof_path"=>path("bproof"),"bproof_valid"=>v.valid,"bsrc_merkle_root_hex"=>hex(&proof::merkle_root(&out.bsrc).0)},
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::EngineConfig;
    use crate::store::Store;

    #[test]
    fn find_sub_stays_linear_on_large_sources() {
        let tail = "Rotate the deploy key on Friday.";
        let hay = format!("{}{tail}", "x".repeat(1 << 20));
        assert_eq!(find_sub(hay.as_bytes(), tail.as_bytes()), Some(hay.len() - tail.len()));
        assert_eq!(find_sub(hay.as_bytes(), b"missing entirely"), None);
        // Repeated-prefix haystacks are the quadratic worst case of a naive scan.
        let worst = "ab".repeat(1 << 18);
        let needle = format!("{}c", "ab".repeat(1 << 10));
        assert_eq!(find_sub(worst.as_bytes(), needle.as_bytes()), None);
        // Raw-byte sources fall back to KMP.
        assert_eq!(find_sub(b"\xff\x00\xffabc\xff", b"abc"), Some(3));
        assert_eq!(find_sub(b"abc", b"abcd"), None);
    }

    #[test]
    fn oversized_sources_are_refused() {
        let dir = std::env::temp_dir().join(format!("bab-sigma-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mem = Memory::new(Store::open(&dir.join("main"), true).unwrap(), vec![]);
        let mut engine = BabeleaEngine::new(mem, EngineConfig::default()).unwrap();
        let big = "a".repeat(MAX_BSRC + 1);
        let err = engine
            .issue_proof(&obj! {"bsrc_text"=>big, "spans"=>Json::Arr(vec![])})
            .unwrap_err();
        assert!(err.to_string().contains("16 MiB"), "{err}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
