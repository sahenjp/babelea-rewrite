//! Just enough JSON for newline-delimited JSON-RPC.

use std::fmt::Write;

#[derive(Debug, Clone, PartialEq)]
pub enum Json {
    Null,
    Bool(bool),
    /// Kept as written, so request ids echo back exactly.
    Num(String),
    Str(String),
    Arr(Vec<Json>),
    Obj(Vec<(String, Json)>),
}

impl Json {
    pub fn get(&self, key: &str) -> Option<&Json> {
        match self {
            Json::Obj(o) => o.iter().rev().find(|x| x.0 == key).map(|x| &x.1),
            _ => None,
        }
    }

    pub fn str(&self) -> Option<&str> {
        match self {
            Json::Str(s) => Some(s),
            _ => None,
        }
    }

    /// Returns a number written as an unsigned integer that fits `u64`.
    pub fn u64(&self) -> Option<u64> {
        match self {
            Json::Num(s) => s.parse().ok(),
            _ => None,
        }
    }

    /// Returns a number written as an integer that fits `i64`.
    pub fn i64(&self) -> Option<i64> {
        match self {
            Json::Num(s) => s.parse().ok(),
            _ => None,
        }
    }

    /// Returns a number as the nearest finite `f64`.
    pub fn f64(&self) -> Option<f64> {
        match self {
            Json::Num(s) => s.parse().ok().filter(|v: &f64| v.is_finite()),
            _ => None,
        }
    }

    pub fn bool(&self) -> Option<bool> {
        match *self {
            Json::Bool(b) => Some(b),
            _ => None,
        }
    }

    pub fn arr(&self) -> Option<&[Json]> {
        match self {
            Json::Arr(a) => Some(a),
            _ => None,
        }
    }

    /// Reads a fact ID from an unsigned integer or a string of ASCII digits.
    pub fn parse_fact_id(&self) -> Option<u64> {
        match self {
            // `u64::from_str` alone would accept a leading `+`.
            Json::Num(s) | Json::Str(s) if s.bytes().all(|b| b.is_ascii_digit()) => s.parse().ok(),
            _ => None,
        }
    }

    /// Reads a non-negative integer, also from a string or a float such as `100.0`.
    pub fn u32(&self) -> Option<u32> {
        match self {
            Json::Num(s) => s.parse::<f64>().ok().filter(|v| *v as u32 as f64 == *v).map(|v| v as u32),
            Json::Str(s) => s.trim_start_matches('#').parse().ok(),
            _ => None,
        }
    }

    pub fn parse(s: &str) -> Option<Json> {
        let mut p = Parser { s, at: 0 };
        let v = p.value(0)?;
        p.space();
        (p.at == s.len()).then_some(v)
    }
}

impl std::fmt::Display for Json {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        match self {
            Json::Null => f.write_str("null"),
            Json::Bool(b) => write!(f, "{b}"),
            Json::Num(n) => f.write_str(n),
            Json::Str(s) => {
                f.write_char('"')?;
                for c in s.chars() {
                    match c {
                        '"' => f.write_str("\\\"")?,
                        '\\' => f.write_str("\\\\")?,
                        '\n' => f.write_str("\\n")?,
                        c if (c as u32) < 0x20 => write!(f, "\\u{:04x}", c as u32)?,
                        c => f.write_char(c)?,
                    }
                }
                f.write_char('"')
            }
            Json::Arr(a) => {
                f.write_char('[')?;
                for (i, v) in a.iter().enumerate() {
                    write!(f, "{}{v}", if i > 0 { "," } else { "" })?;
                }
                f.write_char(']')
            }
            Json::Obj(o) => {
                f.write_char('{')?;
                for (i, (k, v)) in o.iter().enumerate() {
                    write!(f, "{}{}:{v}", if i > 0 { "," } else { "" }, Json::Str(k.clone()))?;
                }
                f.write_char('}')
            }
        }
    }
}

impl From<&str> for Json {
    fn from(s: &str) -> Self {
        Json::Str(s.into())
    }
}
impl From<String> for Json {
    fn from(s: String) -> Self {
        Json::Str(s)
    }
}
impl From<bool> for Json {
    fn from(b: bool) -> Self {
        Json::Bool(b)
    }
}
impl From<u64> for Json {
    fn from(n: u64) -> Self {
        Json::Num(n.to_string())
    }
}

/// Builds an object from `key => value` pairs.
#[macro_export]
macro_rules! obj {
    ($($k:expr => $v:expr),* $(,)?) => { $crate::json::Json::Obj(vec![$(($k.to_string(), $crate::json::Json::from($v))),*]) };
}

/// Checks the JSON number grammar, which is stricter than Rust's float parser.
fn is_number(s: &str) -> bool {
    let digits = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
    let (mantissa, exp) = s.split_once(['e', 'E']).map_or((s, None), |(m, e)| (m, Some(e)));
    let (int, frac) = mantissa.split_once('.').map_or((mantissa, None), |(i, f)| (i, Some(f)));
    let int = int.strip_prefix('-').unwrap_or(int);
    digits(int)
        && (int == "0" || !int.starts_with('0'))
        && frac.is_none_or(digits)
        && exp.is_none_or(|e| digits(e.strip_prefix(['+', '-']).unwrap_or(e)))
}

struct Parser<'a> {
    s: &'a str,
    at: usize,
}

impl Parser<'_> {
    fn peek(&self) -> Option<u8> {
        self.s.as_bytes().get(self.at).copied()
    }

    fn space(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\t' | b'\n' | b'\r')) {
            self.at += 1;
        }
    }

    fn eat(&mut self, lit: &str) -> Option<()> {
        self.s[self.at..].starts_with(lit).then(|| self.at += lit.len())
    }

    fn value(&mut self, depth: u32) -> Option<Json> {
        self.space();
        match self.peek()? {
            _ if depth > 64 => None,
            b'n' => self.eat("null").map(|_| Json::Null),
            b't' => self.eat("true").map(|_| Json::Bool(true)),
            b'f' => self.eat("false").map(|_| Json::Bool(false)),
            b'"' => self.string().map(Json::Str),
            b'[' => {
                let mut a = vec![];
                self.list(b']', |p| p.value(depth + 1).map(|v| a.push(v)))?;
                Some(Json::Arr(a))
            }
            b'{' => {
                let mut o = vec![];
                self.list(b'}', |p| {
                    p.space();
                    let k = p.string()?;
                    p.space();
                    p.eat(":")?;
                    p.value(depth + 1).map(|v| o.push((k, v)))
                })?;
                Some(Json::Obj(o))
            }
            _ => {
                let start = self.at;
                while matches!(self.peek(), Some(b'0'..=b'9' | b'-' | b'+' | b'.' | b'e' | b'E')) {
                    self.at += 1;
                }
                let n = &self.s[start..self.at];
                is_number(n).then(|| Json::Num(n.into()))
            }
        }
    }

    fn list(&mut self, close: u8, mut item: impl FnMut(&mut Self) -> Option<()>) -> Option<()> {
        self.at += 1;
        self.space();
        if self.peek()? == close {
            self.at += 1;
            return Some(());
        }
        loop {
            item(self)?;
            self.space();
            let c = self.peek()?;
            self.at += 1;
            if c == close {
                return Some(());
            }
            if c != b',' {
                return None;
            }
        }
    }

    fn string(&mut self) -> Option<String> {
        self.eat("\"")?;
        let mut out = String::new();
        loop {
            let rest = &self.s[self.at..];
            let n = rest.find(['"', '\\'])?;
            out.push_str(&rest[..n]);
            self.at += n + 1;
            if rest.as_bytes()[n] == b'"' {
                return Some(out);
            }
            let c = self.peek()?;
            self.at += 1;
            out.push(match c {
                b'"' | b'\\' | b'/' => c as char,
                b'n' => '\n',
                b't' => '\t',
                b'r' => '\r',
                b'b' => '\u{8}',
                b'f' => '\u{c}',
                b'u' => self.escape()?,
                _ => return None,
            });
        }
    }

    /// Reads the digits after `\u`, joining surrogate pairs; a lone surrogate becomes U+FFFD.
    fn escape(&mut self) -> Option<char> {
        // `from_str_radix` alone would accept a leading `+`.
        let hex = |p: &Self| {
            let digits = p.s.get(p.at..p.at + 4).filter(|d| d.bytes().all(|b| b.is_ascii_hexdigit()))?;
            u32::from_str_radix(digits, 16).ok()
        };
        let a = hex(self)?;
        self.at += 4;
        if (0xd800..0xdc00).contains(&a) && self.s[self.at..].starts_with("\\u") {
            self.at += 2;
            let b = hex(self).filter(|b| (0xdc00..0xe000).contains(b));
            if let Some(b) = b {
                self.at += 4;
                return char::from_u32(0x10000 + ((a - 0xd800) << 10) + (b - 0xdc00));
            }
            self.at -= 2;
        }
        Some(char::from_u32(a).unwrap_or('\u{fffd}'))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trips() {
        let s = r#"{"a":[1,-2.5e3,true,false,null,[]],"b":{"c":"q\"\\\n\u0001日本🎄"},"d":{}}"#;
        assert_eq!(Json::parse(s).unwrap().to_string(), s);
        assert_eq!(Json::parse(r#" "\ud83c\udf84 \u3042 \ud83c x" "#).unwrap().str(), Some("🎄 あ \u{fffd} x"));
        assert_eq!(
            Json::parse(r##"["7","#8",9.0,-1,"x",1.5,1e99]"##).map(|j| match j {
                Json::Arr(a) => a.iter().map(|x| x.u32()).collect(),
                _ => vec![],
            }),
            Some(vec![Some(7), Some(8), Some(9), None, None, None, None])
        );
    }

    #[test]
    fn rejects_malformed_input() {
        for s in [
            "",
            "{",
            "[1,]",
            "{\"a\"}",
            "tru",
            "1 2",
            "\"\\x\"",
            "\"\\u12\"",
            "\"abc",
            "--1",
            "\"\\ud83c\\u\"",
            "[1}",
            "+1",
            "1.",
            ".5",
            "01",
            "-",
            "1e",
        ] {
            assert_eq!(Json::parse(s), None, "{s}");
        }
        assert_eq!(Json::parse(&"[".repeat(100_000)), None);
    }

    #[test]
    fn unicode_escapes_need_four_hex_digits() {
        for s in [r#""\u+123""#, r#""\u-123""#, r#""\u 123""#, r#""\u12G4""#, r#""\ud83c\u+c84""#] {
            assert_eq!(Json::parse(s), None, "{s}");
        }
        assert_eq!(Json::parse(r#""\u00E9\u00e9""#).unwrap().str(), Some("éé"));
    }

    #[test]
    fn fact_ids_accept_only_unsigned_digits() {
        let id = |s: &str| Json::parse(s).unwrap().parse_fact_id();
        for (s, n) in [("0", 0), ("42", 42), (r#""007""#, 7), ("18446744073709551615", u64::MAX)] {
            assert_eq!(id(s), Some(n), "{s}");
        }
        assert_eq!(id(r#""18446744073709551615""#), Some(u64::MAX));
        for s in [
            "-1",
            "-0",
            "1.0",
            "1e3",
            "18446744073709551616",
            r#""""#,
            r#""+1""#,
            r#""-1""#,
            r#"" 1""#,
            r#""1 ""#,
            r##""#1""##,
            r#""0x1f""#,
            r#""1.5""#,
            r#""١""#,
            "true",
            "null",
            "[1]",
            "{}",
        ] {
            assert_eq!(id(s), None, "{s}");
        }
    }

    #[test]
    fn typed_accessors_match_their_own_type() {
        let j = |s: &str| Json::parse(s).unwrap();
        assert_eq!(j("18446744073709551615").u64(), Some(u64::MAX));
        assert_eq!((j("-1").u64(), j("1.0").u64(), j(r#""1""#).u64()), (None, None, None));
        assert_eq!(j("-9223372036854775808").i64(), Some(i64::MIN));
        assert_eq!((j("9223372036854775808").i64(), j("1e3").i64()), (None, None));
        assert_eq!((j("-2.5e3").f64(), j("1e999").f64(), j(r#""1""#).f64()), (Some(-2500.0), None, None));
        assert_eq!((j("false").bool(), j("0").bool()), (Some(false), None));
        assert_eq!(j("[null]").arr(), Some(&[Json::Null][..]));
        assert_eq!(j("{}").arr(), None);
    }
}
