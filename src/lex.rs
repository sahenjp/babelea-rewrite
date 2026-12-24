//! Safe wrapper over the C lexer.

/// One stemmed term: a 64-bit hash and its byte range in the source text.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Term {
    pub hash: u64,
    pub pos: u32,
    pub end: u32,
}

#[repr(C)]
struct Ctx {
    _opaque: [u8; 0],
}

extern "C" {
    fn bab_ctx_size() -> usize;
    fn bab_ctx_init(c: *mut Ctx);
    fn bab_lex(c: *mut Ctx, s: *const u8, n: usize, out: *mut Term, cap: usize) -> usize;
    fn bab_tokens(vocab: *const u8, s: *const u8, n: usize, limit: u32, used: *mut u32) -> usize;
}

/// Lexer with a private stem cache; create one per thread.
pub struct Lexer {
    ctx: Box<[u64]>,
    buf: Vec<Term>,
}

impl Default for Lexer {
    fn default() -> Self {
        Self::new()
    }
}

impl Lexer {
    pub fn new() -> Self {
        crate::kernel::require_cpu();
        // SAFETY: the buffer is zeroed, 8-byte aligned and at least `bab_ctx_size` bytes long.
        let ctx = unsafe {
            let mut ctx = vec![0u64; bab_ctx_size().div_ceil(8)].into_boxed_slice();
            bab_ctx_init(ctx.as_mut_ptr() as *mut Ctx);
            ctx
        };
        Self { ctx, buf: Vec::new() }
    }

    /// Returns the terms of `text` in order; text past 4 GiB is ignored.
    pub fn terms(&mut self, text: &[u8]) -> &[Term] {
        let text = &text[..text.len().min(u32::MAX as usize)];
        self.buf.clear();
        self.buf.reserve(text.len() + 8);
        // SAFETY: C reads only `text` and writes at most the reserved capacity.
        unsafe {
            let ctx = self.ctx.as_mut_ptr() as *mut Ctx;
            let n = bab_lex(ctx, text.as_ptr(), text.len(), self.buf.as_mut_ptr(), text.len() + 8);
            self.buf.set_len(n);
        }
        &self.buf
    }

    /// Returns the hash of the first term, if `word` has one.
    pub fn hash(&mut self, word: &str) -> Option<u64> {
        self.terms(word.as_bytes()).first().map(|t| t.hash)
    }
}

/// Filter over the o200k_base vocabulary; see bench/vocab.py.
static VOCAB: &[u8; 1 << 19] = include_bytes!("o200k.bin");

/// Counts tokens of the longest prefix within `limit`, close to but not exactly o200k_base.
///
/// Returns `(prefix_len, used)`; the prefix ends on a character boundary.
pub fn fit_tokens(text: &[u8], limit: u32) -> (usize, u32) {
    let mut used = 0;
    // SAFETY: C reads only `text` and the 512 KiB filter, and writes `used`.
    let n = unsafe { bab_tokens(VOCAB.as_ptr(), text.as_ptr(), text.len(), limit, &mut used) };
    (n, used)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn h(l: &mut Lexer, s: &str) -> Vec<u64> {
        l.terms(s.as_bytes()).iter().map(|t| t.hash).collect()
    }

    #[test]
    fn inflections_share_a_stem() {
        let mut l = Lexer::new();
        for set in [
            &["jogging", "jogged", "jogs", "Jog"][..],
            &["running", "ran", "runs"],
            &["parties", "party"],
            &["bought", "buying"],
            &["children", "child"],
        ] {
            let first = l.hash(set[0]).unwrap();
            for w in set {
                assert_eq!(l.hash(w), Some(first), "{w}");
            }
        }
        assert_ne!(l.hash("cat"), l.hash("dog"));
    }

    #[test]
    fn stop_words_and_contraction_tails_vanish() {
        let mut l = Lexer::new();
        assert!(h(&mut l, "the was it's I A what").is_empty());
        assert_eq!(h(&mut l, "C 7").len(), 2);
    }

    #[test]
    fn identifiers_split_and_keep_the_whole() {
        let mut l = Lexer::new();
        let id = h(&mut l, "getUserById");
        let user = l.hash("user").unwrap();
        let whole = l.hash("getuserbyid").unwrap();
        assert!(id.contains(&user) && id.contains(&whole));
        let http = h(&mut l, "HTTPServer");
        assert!(http.contains(&l.hash("http").unwrap()) && http.contains(&l.hash("server").unwrap()));
        assert_eq!(h(&mut l, "HTTP").len(), 1);
    }

    #[test]
    fn spelling_variants_meet() {
        let mut l = Lexer::new();
        for (text, query) in [
            ("well-being", "wellbeing"),
            ("Send e-mail", "email"),
            ("The X-ray machine", "xray"),
            ("I can't attend", "cant"),
            ("Ask O'Brien", "obrien"),
            ("1,000,000 rows", "1000000"),
            ("a café", "cafe"),
            ("École", "ecole"),
            ("半角のﾃｽﾄ", "テスト"),
            ("ﾊﾞｯｸｱｯﾌﾟ", "バックアップ"),
            ("ｳﾞｧｲｵﾘﾝ", "ヴァイオリン"),
        ] {
            let have = h(&mut l, text);
            assert!(h(&mut l, query).iter().all(|q| have.contains(q)), "{query} in {text}");
        }
        for (text, not) in [("she'll", "shell"), ("I'll go", "ill"), ("1,2", "12"), ("12,3456", "123456")] {
            let hash = l.hash(not).unwrap();
            assert!(!h(&mut l, text).contains(&hash), "{not} in {text}");
        }
    }

    #[test]
    fn japanese_runs_make_bigrams() {
        let mut l = Lexer::new();
        let a = h(&mut l, "東京都");
        assert_eq!(a.len(), 5);
        assert!(h(&mut l, "京都").iter().all(|x| a.contains(x)));
        assert!(h(&mut l, "の。、").is_empty());
        assert_eq!(h(&mut l, "ＡＢＣ１"), h(&mut l, "abc1"));
        assert_eq!(h(&mut l, "École"), h(&mut l, "école"));
    }

    #[test]
    fn terms_carry_byte_ranges() {
        let mut l = Lexer::new();
        let s = "東京 server";
        let t = *l.terms(s.as_bytes()).last().unwrap();
        assert_eq!(&s[t.pos as usize..t.end as usize], "server");
    }

    #[test]
    fn arbitrary_bytes_are_safe() {
        let mut l = Lexer::new();
        let mut x = 88172645463325252u64;
        for n in 0..400usize {
            let b: Vec<u8> = (0..n)
                .map(|_| {
                    x ^= x << 13;
                    x ^= x >> 7;
                    x ^= x << 17;
                    (x >> 20) as u8
                })
                .collect();
            for t in l.terms(&b) {
                assert!(t.hash != 0 && t.pos < t.end && t.end as usize <= n);
            }
            let (k, used) = fit_tokens(&b, 10);
            assert!(k <= n && used <= 10);
        }
    }

    #[test]
    fn token_counts_match_o200k() {
        for (s, n) in [
            ("", 0),
            ("Hello, world!", 4),
            ("in December 2026.", 6),
            ("The glaucophyte chloroplast", 7),
            ("fn getUserById(id: u64)", 10),
            ("東京都の本番環境", 6),
            ("キャッシュを消す", 5),
        ] {
            assert_eq!(fit_tokens(s.as_bytes(), u32::MAX), (s.len(), n), "{s}");
        }
    }

    #[test]
    fn token_prefix_keeps_characters_and_words_whole() {
        let s = "日本語のテキスト and glaucophyte English 🎄 text";
        for lim in 0..40 {
            let cut = fit_tokens(s.as_bytes(), lim).0;
            assert!(s.is_char_boundary(cut));
            assert!(!s[..cut].ends_with("gla") && !s[..cut].ends_with(' '), "{lim}");
        }
    }
}
