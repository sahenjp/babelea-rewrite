//! Zero-dictionary Katakana <-> ASCII consonant-skeleton bridge.
//!
//! Both scripts map to the consonants Japanese loanword spelling preserves. Palatal
//! sibilants (sh, ch, j) take two symbols, so short words such as "cache" stay distinctive.

use std::collections::{BTreeMap, BTreeSet};

/// Shorter skeletons collide too often to be evidence.
const MIN_PHONEMES: usize = 3;

const STOP: &[&str] = &[
    "about", "after", "also", "and", "are", "been", "before", "but", "can", "could", "did", "does", "for", "from",
    "had", "has", "have", "how", "into", "its", "not", "please", "should", "than", "that", "the", "their", "them",
    "then", "there", "these", "they", "this", "those", "was", "were", "what", "when", "where", "which", "who", "why",
    "will", "with", "would", "you", "your",
];

/// Half-width katakana from U+FF66 to U+FF9D, in code point order.
const HALF_KANA: [char; 56] = [
    'ヲ', 'ァ', 'ィ', 'ゥ', 'ェ', 'ォ', 'ャ', 'ュ', 'ョ', 'ッ', 'ー', 'ア', 'イ', 'ウ', 'エ', 'オ',
    'カ', 'キ', 'ク', 'ケ', 'コ', 'サ', 'シ', 'ス', 'セ', 'ソ', 'タ', 'チ', 'ツ', 'テ', 'ト', 'ナ',
    'ニ', 'ヌ', 'ネ', 'ノ', 'ハ', 'ヒ', 'フ', 'ヘ', 'ホ', 'マ', 'ミ', 'ム', 'メ', 'モ', 'ヤ', 'ユ',
    'ヨ', 'ラ', 'リ', 'ル', 'レ', 'ロ', 'ワ', 'ン',
];

fn is_kana(c: char) -> bool {
    matches!(c, '\u{3041}'..='\u{3096}' | '\u{30a1}'..='\u{30fa}' | 'ー' | '\u{ff66}'..='\u{ff9f}')
}

/// Composes a katakana with a half-width (han)dakuten.
fn voiced(base: char, mark: char) -> Option<char> {
    let shift = match mark {
        '\u{ff9e}' if base == 'ウ' => return Some('ヴ'),
        '\u{ff9e}' if "カキクケコサシスセソタチツテトハヒフヘホ".contains(base) => 1,
        '\u{ff9f}' if "ハヒフヘホ".contains(base) => 2,
        _ => return None,
    };
    char::from_u32(base as u32 + shift)
}

/// Folds hiragana and half-width katakana to full-width katakana.
fn to_katakana(word: &str) -> Vec<char> {
    let mut out: Vec<char> = Vec::with_capacity(word.len() / 3);
    for c in word.chars() {
        match c {
            '\u{3041}'..='\u{3096}' => out.extend(char::from_u32(c as u32 + 0x60)),
            '\u{ff66}'..='\u{ff9d}' => out.push(HALF_KANA[c as usize - 0xff66]),
            // Voiced marks follow their base in half-width text.
            // A mark on an unvoiceable base is dropped.
            '\u{ff9e}' | '\u{ff9f}' => {
                if let Some(last) = out.last_mut() {
                    *last = voiced(*last, c).unwrap_or(*last);
                }
            }
            _ => out.push(c),
        }
    }
    out
}

/// Appends the symbols of one katakana character.
fn kana_symbols(c: char, prev: Option<char>, next: Option<char>, at_start: bool, out: &mut String) {
    let small = |set: &str| next.is_some_and(|n| set.contains(n));
    let s = match c {
        // ッチ spells "tch" and ジ spells "j", apart from シ.
        'チ' if prev == Some('ッ') && !small("ャュェョ") => "ty",
        'ジ' | 'ヂ' => "zy",
        'カ' | 'キ' | 'ク' | 'ケ' | 'コ' | 'ヵ' | 'ヶ' => "k",
        'ガ' | 'ギ' | 'グ' | 'ゲ' | 'ゴ' => "g",
        'シ' => "sy",
        'チ' => {
            if small("ャュェョ") || !at_start {
                "sy"
            } else {
                // Initial チ usually spells English "ti", as in チーム.
                "t"
            }
        }
        'サ' | 'ス' | 'セ' | 'ソ' | 'ザ' | 'ズ' | 'ゼ' | 'ゾ' | 'ヅ' => "s",
        'ツ' => {
            if at_start {
                "t"
            } else {
                "ts"
            }
        }
        'タ' | 'テ' | 'ト' => "t",
        'ダ' | 'デ' | 'ド' => "d",
        'ナ' | 'ニ' | 'ヌ' | 'ネ' | 'ノ' | 'ン' => "n",
        'ハ' | 'ヒ' | 'フ' | 'ヘ' | 'ホ' => "h",
        'バ' | 'ビ' | 'ブ' | 'ベ' | 'ボ' | 'ヴ' => "b",
        'パ' | 'ピ' | 'プ' | 'ペ' | 'ポ' => "p",
        'マ' | 'ミ' | 'ム' | 'メ' | 'モ' => "m",
        'ラ' | 'リ' | 'ル' | 'レ' | 'ロ' => "r",
        // Vowels, glides, small kana and length marks carry no consonant.
        _ => "",
    };
    out.push_str(s);
}

/// Appends the symbols of one lowercase ASCII word using English spelling rules.
fn ascii_symbols(word: &[u8], out: &mut String) {
    let mut w: Vec<u8> = word.to_vec();
    if [&b"kn"[..], b"wr", b"ps", b"gn"].iter().any(|p| w.starts_with(p)) {
        w.remove(0);
    }
    // Doubled letters are one sound; "cc" before a front vowel is two.
    let mut i = 1;
    while i < w.len() {
        let front = w.get(i + 1).is_some_and(|c| b"eiy".contains(c));
        if w[i] == w[i - 1] && !b"aeiou".contains(&w[i]) && !(w[i] == b'c' && front) && !w[i..].starts_with(b"sion") {
            w.remove(i);
        } else {
            i += 1;
        }
    }
    let vowel = |i: usize| w.get(i).is_some_and(|c| b"aeiouy".contains(c));
    let mut i = 0;
    while i < w.len() {
        let rest = &w[i..];
        let prev = if i > 0 { w[i - 1] } else { 0 };
        let next = w.get(i + 1).copied().unwrap_or(0);
        let (sym, used): (&str, usize) = if rest.starts_with(b"ssion") {
            ("syn", 5)
        } else if rest.starts_with(b"sion") && (prev == b'r' || b"aeiou".contains(&prev)) {
            // "version" and "vision" are voiced, unlike "tension".
            ("zyn", 4)
        } else if rest.starts_with(b"tion") || rest.starts_with(b"sion") {
            ("syn", 4)
        } else if rest.starts_with(b"sch") {
            ("sk", 3)
        } else if rest.starts_with(b"tch") {
            ("ty", 3)
        } else if rest.starts_with(b"dge") {
            ("zy", 3)
        } else {
            match (w[i], next) {
                (b'c', b'h') => (if matches!(w.get(i + 2), Some(b'r' | b'n')) { "k" } else { "sy" }, 2),
                (b's', b'h') => ("sy", 2),
                (b'p', b'h') => ("h", 2),
                (b't', b'h') => ("s", 2),
                (b'g', b'h') => (if i == 0 { "g" } else { "" }, 2),
                (b'c', b'k') => ("k", 2),
                (b'w', b'h') => ("", 2),
                (b'c', b'e' | b'i' | b'y') => ("s", 1),
                (b'c' | b'k' | b'q', _) => ("k", 1),
                (b'g', _) => {
                    let ends = next == b'e' && (i + 2 == w.len() || (i + 3 == w.len() && w[i + 2] == b's'));
                    let soft = ends
                        || (next == b'e' && prev == b'a')
                        || (matches!(next, b'e' | b'i' | b'y') && matches!(prev, b'n' | b'r'));
                    (if soft { "zy" } else { "g" }, 1)
                }
                (b'j', _) => ("zy", 1),
                (b'x', _) => ("ks", 1),
                (b'z' | b's', _) => ("s", 1),
                (b'v' | b'b', _) => ("b", 1),
                (b'f', _) => ("h", 1),
                (b'h', _) => (if vowel(i + 1) { "h" } else { "" }, 1),
                // Japanese drops a post-vocalic r, including a final "-re".
                (b'r' | b'l', _) => {
                    let silent = w[i] == b'r'
                        && b"aeiou".contains(&prev)
                        && (!vowel(i + 1) || (next == b'e' && i + 2 == w.len()));
                    (if silent { "" } else { "r" }, 1)
                }
                (b't', _) => ("t", 1),
                (b'd', _) => ("d", 1),
                (b'm', _) => ("m", 1),
                (b'n', _) => ("n", 1),
                (b'p', _) => ("p", 1),
                _ => ("", 1),
            }
        };
        out.push_str(sym);
        i += used;
    }
}

/// Short vowel-less tokens are spelled out; case is ignored.
fn is_acronym(w: &str) -> bool {
    w.len() <= 5 && !w.bytes().any(|b| b"aeiouyAEIOUY".contains(&b))
}

/// Returns the consonant skeleton of a kana or ASCII word or phrase.
pub fn phonetic_skeleton(word: &str) -> Option<String> {
    let mut raw = String::new();
    let parts = word.split(|c: char| c.is_whitespace() || matches!(c, '-' | '_' | '・' | '=' | '゠'));
    for part in parts.filter(|p| !p.is_empty()) {
        if part.bytes().all(|b| b.is_ascii_alphabetic()) {
            if is_acronym(part) {
                return None;
            }
            ascii_symbols(part.to_ascii_lowercase().as_bytes(), &mut raw);
        } else if part.chars().all(is_kana) {
            let k = to_katakana(part);
            for (i, &c) in k.iter().enumerate() {
                let prev = i.checked_sub(1).map(|p| k[p]);
                kana_symbols(c, prev, k.get(i + 1).copied(), i == 0, &mut raw);
            }
        } else {
            return None;
        }
    }
    // Nasals assimilate before labials: コンパイル spells "compile".
    let chars: Vec<char> = raw.chars().collect();
    let out: String = chars
        .iter()
        .enumerate()
        .map(|(i, &c)| if c == 'm' && matches!(chars.get(i + 1), Some('b' | 'p')) { 'n' } else { c })
        .collect();
    if out.len() >= MIN_PHONEMES {
        return Some(out);
    }
    er_key(word, &out)
}

/// Keys a short "-er" word by its final long vowel and any initial vowel.
fn er_key(word: &str, skeleton: &str) -> Option<String> {
    let low = word.to_ascii_lowercase();
    let (long_end, vowel_start) = if low.bytes().all(|b| b.is_ascii_alphabetic()) {
        let stem = low.strip_suffix('s').unwrap_or(&low);
        let ends = ["er", "or", "ar", "ur"].iter().any(|e| stem.ends_with(e));
        (ends, low.starts_with(['a', 'e', 'i', 'o', 'u']))
    } else if word.chars().all(is_kana) {
        let k = to_katakana(word);
        let vowel = k.first().is_some_and(|c| "アイウエオヤユヨ".contains(*c));
        (k.last() == Some(&'ー'), vowel)
    } else {
        return None;
    };
    // The marks cannot occur in a plain skeleton, so these keys only meet each other.
    let key = format!("{}{skeleton}q", if vowel_start { "'" } else { "" });
    (long_end && !skeleton.is_empty() && key.len() >= MIN_PHONEMES).then_some(key)
}

/// Returns the distinct skeletons of the words and adjacent word pairs in `text`.
pub fn extract_phonetic_keys(text: &str) -> Vec<String> {
    #[derive(PartialEq, Clone, Copy)]
    enum Script {
        Ascii,
        Kana,
        Other,
    }
    // Hiragana is excluded from runs because in running text it is mostly grammar.
    let script = |c: char| match c {
        c if c.is_ascii_alphanumeric() => Script::Ascii,
        '\u{30a1}'..='\u{30fa}' | 'ー' | '\u{ff66}'..='\u{ff9f}' => Script::Kana,
        _ => Script::Other,
    };
    let mut keys = Vec::new();
    let mut seen = BTreeSet::new();
    let mut push = |k: Option<String>| {
        if let Some(k) = k {
            if seen.insert(k.clone()) {
                keys.push(k);
            }
        }
    };
    let mut prev: Option<(Script, &str)> = None;
    let mut rest = text;
    while let Some(first) = rest.chars().next() {
        let s = script(first);
        let end = rest.find(|c| script(c) != s).unwrap_or(rest.len());
        let (run, tail) = rest.split_at(end);
        rest = tail;
        if s == Script::Other {
            // Only spaces, hyphens and interpuncts keep two words in one compound.
            if !run.chars().all(|c| matches!(c, ' ' | '-' | '_' | '・' | '\u{3000}')) {
                prev = None;
            }
            continue;
        }
        if s == Script::Ascii && (run.len() < 3 || STOP.contains(&run.to_ascii_lowercase().as_str())) {
            prev = None;
            continue;
        }
        push(phonetic_skeleton(run));
        if let Some((_, p)) = prev.filter(|p| p.0 == s) {
            push(phonetic_skeleton(&format!("{p} {run}")));
        }
        prev = Some((s, run));
    }
    keys
}

/// Inverted index from phonetic skeleton to fact ids.
#[derive(Clone, Debug, Default)]
pub struct PhoneticIndex {
    postings: BTreeMap<String, Vec<u64>>,
    keys: BTreeMap<u64, Vec<String>>,
}

impl PhoneticIndex {
    pub fn new() -> Self {
        Self::default()
    }

    /// Indexes `text` under `id`, replacing any earlier entry.
    pub fn insert(&mut self, id: u64, text: &str) {
        self.remove(id);
        let keys = extract_phonetic_keys(text);
        for k in &keys {
            let list = self.postings.entry(k.clone()).or_default();
            if let Err(at) = list.binary_search(&id) {
                list.insert(at, id);
            }
        }
        if !keys.is_empty() {
            self.keys.insert(id, keys);
        }
    }

    pub fn remove(&mut self, id: u64) {
        for k in self.keys.remove(&id).unwrap_or_default() {
            if let Some(list) = self.postings.get_mut(&k) {
                list.retain(|&x| x != id);
                if list.is_empty() {
                    self.postings.remove(&k);
                }
            }
        }
    }

    /// Returns `(id, matched keys)`, best first, ties by id.
    pub fn query(&self, text: &str) -> Vec<(u64, usize)> {
        let mut hits: BTreeMap<u64, usize> = BTreeMap::new();
        for k in extract_phonetic_keys(text) {
            for &id in self.postings.get(&k).into_iter().flatten() {
                *hits.entry(id).or_default() += 1;
            }
        }
        let mut out: Vec<_> = hits.into_iter().collect();
        out.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loanword_pairs_match() {
        for (ja, en) in [
            ("キャッシュ", "cache"),
            ("データベース", "database"),
            ("レートリミット", "rate limit"),
            ("ログイン", "login"),
            ("ログアウト", "logout"),
            ("メトリクスサーバー", "metrics server"),
            ("スレッド", "thread"),
            ("コンパイル", "compile"),
            ("セッション", "session"),
            ("メトリクス", "metrics"),
            ("ﾃﾞｰﾀﾍﾞｰｽ", "database"),
            ("でーたべーす", "database"),
        ] {
            let a = phonetic_skeleton(ja);
            assert!(a.is_some() && a == phonetic_skeleton(en), "{ja} {a:?} {en} {:?}", phonetic_skeleton(en));
        }
    }

    #[test]
    fn partial_and_short_words_do_not_match() {
        assert_eq!(phonetic_skeleton("ログ"), None);
        assert_eq!(phonetic_skeleton("カー"), None);
        assert_eq!(phonetic_skeleton("car"), None);
        assert_eq!(phonetic_skeleton("log"), None);
        assert_ne!(phonetic_skeleton("ログイン"), phonetic_skeleton("logging"));
        assert_eq!(phonetic_skeleton("SQL"), None);
        assert_eq!(phonetic_skeleton("東京"), None);
        assert_eq!(phonetic_skeleton("abc123"), None);
    }

    #[test]
    fn index_inserts_queries_and_removes() {
        let mut ix = PhoneticIndex::new();
        ix.insert(1, "データベースのキャッシュを消す");
        ix.insert(2, "ログを確認する");
        ix.insert(3, "the rate limit is 100");
        assert_eq!(ix.query("database cache"), [(1, 2)]);
        assert_eq!(ix.query("レートリミット"), [(3, 1)]);
        assert!(ix.query("login").is_empty());
        ix.remove(1);
        assert!(ix.query("database").is_empty());
    }

    #[test]
    fn voicing_marks_fold_only_onto_voiceable_kana() {
        let fold = |s: &str| to_katakana(s).into_iter().collect::<String>();
        assert_eq!(fold("ｶﾞﾊﾞﾊﾟｳﾞﾂﾞ"), "ガバパヴヅ");
        assert_eq!(fold("ｱﾞｶﾟｯﾞﾅﾞｳﾟ"), "アカッナウ");
        assert_eq!(fold("ﾞｱ"), "ア");
        assert_eq!(fold("ｦﾝ"), "ヲン");
        assert_eq!(to_katakana(&('\u{ff66}'..='\u{ff9d}').collect::<String>()).as_slice(), &HALF_KANA);
    }

    #[test]
    fn acronym_detection_ignores_case() {
        for w in ["json", "sql", "nasa"] {
            assert_eq!(phonetic_skeleton(w), phonetic_skeleton(&w.to_ascii_uppercase()), "{w}");
        }
        assert!(phonetic_skeleton("JSON").is_some());
    }

    #[test]
    fn short_tech_loanwords_get_keys() {
        for (ja, en) in [("サーバー", "server"), ("ユーザー", "user"), ("エラー", "error"), ("ドッカー", "docker")] {
            let a = phonetic_skeleton(ja);
            assert!(a.is_some() && a == phonetic_skeleton(en), "{ja} {a:?} {en} {:?}", phonetic_skeleton(en));
        }
        let keys: BTreeSet<_> = ["badge", "batch", "bush"].iter().map(|w| phonetic_skeleton(w)).collect();
        assert_eq!(keys.len(), 3, "{keys:?}");
        for (ja, en) in [("バッジ", "badge"), ("バッチ", "batch"), ("ブッシュ", "bush"), ("バージョン", "version")] {
            assert_eq!(phonetic_skeleton(ja), phonetic_skeleton(en), "{ja}");
        }
    }
}
