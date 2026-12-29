//! Select a single source span, using indexed feature offsets as excerpt anchors.
//!
//! Excerpts are returned with their byte offset inside `Turn::text` so callers
//! never have to recover offsets from pointers.
use super::{bits, estimate_tokens, ChronoStateEngine, Wave};

fn clause_break(ch: char) -> bool {
    matches!(ch, '.' | '?' | '!' | ';' | '。' | '？' | '！' | '；' | '\n')
}

fn excerpt_weight(body: &str) -> f32 {
    let quantity = body.bytes().any(|byte| byte.is_ascii_digit());
    let complete = body.ends_with(clause_break);
    let question = body.ends_with(['?', '？']);
    0.38 * f32::from(quantity) + 0.12 * f32::from(complete) - 0.16 * f32::from(question)
}

/// Returns `(offset within text, body, density)` for the best window near `anchor`.
fn window<'a>(text: &'a str, anchor: usize, limit: usize, weights: &[(usize, f32)]) -> Option<(usize, &'a str, f32)> {
    if !text.is_char_boundary(anchor) {
        return None;
    }
    let radius = limit.saturating_mul(9).max(35);
    let start = crate::memory::ceil_char_boundary(text, anchor.saturating_sub(radius));
    let end = crate::memory::floor_char_boundary(text, anchor.saturating_add(radius));
    let local = &text[start..end];
    let mut boundaries = Vec::new();
    let mut word = None;
    for (pos, ch) in local.char_indices() {
        let pos = start + pos;
        if ch.is_whitespace() {
            if let Some(open) = word.take() {
                boundaries.push((open, pos));
            }
        } else {
            let open = *word.get_or_insert(pos);
            if clause_break(ch) || (!ch.is_ascii() && pos - open >= 12) {
                boundaries.push((open, pos + ch.len_utf8()));
                word = None;
            }
        }
    }
    if let Some(open) = word {
        boundaries.push((open, end));
    }
    let mut best = None;
    let mut right = 0;
    let mut cost = 0;
    let costs: Vec<_> = boundaries.iter().map(|&(from, to)| estimate_tokens(&text[from..to])).collect();
    for (left, &(from, _)) in boundaries.iter().enumerate() {
        while right < boundaries.len() && cost + costs[right] <= limit {
            if right > left
                && (text[boundaries[right - 1].1..boundaries[right].0].contains('\n')
                    || text[..boundaries[right - 1].1].ends_with(clause_break))
            {
                break;
            }
            cost += costs[right];
            right += 1;
        }
        if right == left {
            right += 1;
            continue;
        }
        let to = boundaries[right - 1].1;
        if (anchor == 0 || (from <= anchor && anchor < to)) && text[from..to].chars().any(char::is_alphanumeric) {
            let slice = &text[from..to];
            let body = slice.trim();
            let offset = from + (slice.len() - slice.trim_start().len());
            if estimate_tokens(body) <= limit {
                let signal: f32 = weights
                    .iter()
                    .filter(|&&(position, _)| from <= position && position < to)
                    .map(|&(_, weight)| weight)
                    .sum();
                let density =
                    signal + excerpt_weight(body) + 0.045 * cost as f32 - (from as f32 * 0.000_015).min(0.15);
                if best.is_none_or(|(_, _, best_score)| density > best_score) {
                    best = Some((offset, body, density));
                }
            }
        }
        cost -= costs[left];
    }
    best
}

pub(super) fn extract<'a>(
    engine: &'a ChronoStateEngine,
    wave: &Wave,
    id: usize,
    limit: usize,
) -> Option<(usize, &'a str)> {
    if limit == 0 {
        return None;
    }
    let doc = &engine.turns[id];
    let source = &doc.turn.text;
    let leading = source.len() - source.trim_start().len();
    let text = source.trim();
    if text.is_empty() {
        return None;
    }
    if doc.text_tokens <= limit {
        return text.chars().any(char::is_alphanumeric).then_some((leading, text));
    }
    let row = &wave.evidence[id];
    let mut weights = Vec::<(usize, f32)>::new();
    for (term, weight) in bits(row.exact)
        .map(|i| (wave.query_atoms[i], wave.weights[i]))
        .chain(bits(row.bridge).map(|i| (wave.bridge_atoms[i], 0.42 * wave.bridge_weights[i])))
    {
        let hits = &engine.postings[&term].hits;
        if let Ok(at) = hits.binary_search_by_key(&(id as u32), |hit| hit.turn) {
            let pos = hits[at].position;
            if pos != u32::MAX && (pos as usize) >= leading {
                weights.push((pos as usize - leading, weight));
            }
        }
    }
    weights.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    let mut best = window(text, 0, limit, &weights);
    let max_anchors = if engine.session_count() >= 128 { 3 } else { 6 };
    let mut explored = [0_usize; 6];
    let mut explored_count = 1;
    for &(anchor, _) in &weights {
        if explored[..explored_count].iter().any(|&position| position.abs_diff(anchor) < 20) {
            continue;
        }
        if let Some(candidate) = window(text, anchor, limit, &weights) {
            if best.is_none_or(|(_, _, score)| candidate.2 > score) {
                best = Some(candidate);
            }
        }
        explored[explored_count] = anchor;
        explored_count += 1;
        if explored_count == max_anchors {
            break;
        }
    }
    best.map(|(offset, body, _)| (leading + offset, body))
}

#[cfg(test)]
mod tests {
    use super::window;

    #[test]
    fn windows_report_exact_source_offsets() {
        let text = "  alpha beta 東京の甘味  \n gamma";
        let anchor = text.find("東京").unwrap();
        let (offset, body, _) = window(text, anchor, 12, &[(anchor, 1.0)]).unwrap();
        assert_eq!(&text[offset..offset + body.len()], body);
        assert!(body.contains("東京"));
        assert!(offset <= anchor && anchor < offset + body.len());

        // A leading-space text must not shift the reported offset.
        let padded = "   padding words here";
        let (offset, body, _) = window(padded, 0, 12, &[]).unwrap();
        assert_eq!(&padded[offset..offset + body.len()], body);
        assert!(!body.starts_with(' '));
    }
}
