//! Speakers, dates, query cues and passage splitting.

pub const MONTHS: [&str; 12] = [
    "january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november",
    "december",
];

/// Converts days since 1970-01-01 to `(year, month, day)`.
pub fn civil(day: i32) -> (i32, u32, u32) {
    let z = day as i64 + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    ((yoe + era * 400 + (m <= 2) as i64) as i32, m as u32, (doy - (153 * mp + 2) / 5 + 1) as u32)
}

/// Converts a civil date to days since 1970-01-01.
pub(crate) fn day_number(y: i32, m: u32, d: u32) -> i32 {
    let y = y as i64 - (m <= 2) as i64;
    let era = y.div_euclid(400);
    let doy = (153 * ((m as i64 + 9) % 12) + 2) / 5 + d as i64 - 1;
    let yoe = y.rem_euclid(400);
    (era * 146_097 + yoe * 365 + yoe / 4 - yoe / 100 + doy - 719_468) as i32
}

/// Finds the first `YYYY-MM-DD` in a string.
pub fn iso_day(name: &str) -> Option<i32> {
    let bytes = name.as_bytes();
    bytes.windows(10).enumerate().find_map(|(i, w)| {
        if (i > 0 && bytes[i - 1].is_ascii_digit()) || bytes.get(i + 10).is_some_and(u8::is_ascii_digit) {
            return None;
        }
        let num = |r: std::ops::Range<usize>| -> Option<u32> {
            w[r].iter().try_fold(0, |n, b| b.is_ascii_digit().then(|| n * 10 + (b - b'0') as u32))
        };
        let (y, m, d) = (num(0..4)?, num(5..7)?, num(8..10)?);
        (w[4] == b'-' && w[7] == b'-').then_some(())?;
        let day = (1..=12).contains(&m).then(|| day_number(y as i32, m, d))?;
        (civil(day) == (y as i32, m, d)).then_some(day)
    })
}

/// Returns the local date as days since 1970-01-01.
pub fn today() -> i32 {
    crate::sys::unix_now_secs().map_or(0, crate::sys::local_day)
}

/// U+FF61..=U+FF9F mapped to full-width equivalents.
const WIDE_KANA: [char; 63] = [
    '。', '「', '」', '、', '・', 'ヲ', 'ァ', 'ィ', 'ゥ', 'ェ', 'ォ', 'ャ', 'ュ', 'ョ', 'ッ', 'ー',
    'ア', 'イ', 'ウ', 'エ', 'オ', 'カ', 'キ', 'ク', 'ケ', 'コ', 'サ', 'シ', 'ス', 'セ', 'ソ', 'タ',
    'チ', 'ツ', 'テ', 'ト', 'ナ', 'ニ', 'ヌ', 'ネ', 'ノ', 'ハ', 'ヒ', 'フ', 'ヘ', 'ホ', 'マ', 'ミ',
    'ム', 'メ', 'モ', 'ヤ', 'ユ', 'ヨ', 'ラ', 'リ', 'ル', 'レ', 'ロ', 'ワ', 'ン', '゛', '゜',
];

/// Folds half-width katakana to full width, composing following sound marks.
///
/// Also composes U+3099 and U+309A after full-width katakana.
pub fn fold_halfwidth_kana(s: &str) -> String {
    if s.is_ascii() {
        return s.to_owned();
    }
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars().peekable();
    while let Some(c) = chars.next() {
        let c = match c {
            '\u{ff61}'..='\u{ff9f}' => WIDE_KANA[c as usize - 0xff61],
            _ => c,
        };
        match chars.peek().and_then(|&mark| compose_kana(c, mark)) {
            Some(joined) => {
                out.push(joined);
                chars.next();
            }
            None => out.push(c),
        }
    }
    out
}

fn compose_kana(base: char, mark: char) -> Option<char> {
    let h_row = "ハヒフヘホ".contains(base);
    let step = match mark {
        '\u{ff9e}' | '\u{3099}' => match base {
            'ウ' => return Some('ヴ'),
            'ワ' => return Some('ヷ'),
            'ヲ' => return Some('ヺ'),
            _ if h_row || "カキクケコサシスセソタチツテト".contains(base) => 1,
            _ => return None,
        },
        '\u{ff9f}' | '\u{309a}' if h_row => 2,
        _ => return None,
    };
    char::from_u32(base as u32 + step)
}

pub fn is_role(speaker: &str) -> bool {
    speaker.eq_ignore_ascii_case("user") || speaker.eq_ignore_ascii_case("assistant")
}

/// Splits a leading `Name: ` label of at most two words from a turn.
pub fn split_speaker(text: &str) -> (Option<&str>, &str) {
    let Some((at, c)) = text.char_indices().take(25).find(|(_, c)| matches!(c, ':' | '：')) else {
        return (None, text);
    };
    let (name, rest) = (text[..at].trim(), &text[at + c.len_utf8()..]);
    let named = name.chars().any(char::is_alphabetic)
        && name.chars().all(|c| c.is_alphanumeric() || matches!(c, '_' | '-' | ' '))
        && name.split(' ').count() <= 2;
    // Reject URLs, paths, `std::io` and `localhost:8080`.
    let in_token = c == ':' && !rest.starts_with(char::is_whitespace) && name.is_ascii();
    if named && !in_token {
        (Some(name), rest.trim_start())
    } else {
        (None, text)
    }
}

/// What the wording of a query says about the passages it wants.
#[derive(Default, Debug)]
pub struct Cues {
    pub first_person: bool,
    pub asks_assistant: bool,
}

pub fn cues(query: &str) -> Cues {
    let low = query.to_lowercase();
    let has = |set: &[&str]| set.iter().any(|w| low.contains(w));
    let you = [
        "did you ", "have you ", "you recommended", "you suggested", "you mentioned", "you gave", "you told",
        "you listed", "you shared", "you provided", "you wrote", "you named", "you made", "our previous",
        "your previous", "assistant",
    ];
    let me = ["i", "my", "me", "mine", "myself", "i'm", "i've", "i'd", "i'll"];
    Cues {
        asks_assistant: has(&you),
        first_person: low.split(|c: char| !c.is_alphanumeric() && c != '\'').any(|w| me.contains(&w))
            || has(&["私", "僕", "俺"]),
    }
}

/// Keeps the words of a chat message that can name a topic, separated by spaces.
///
/// Drops hiragana and lone kanji, which in Japanese carry inflection and small talk.
pub fn topic_words(s: &str) -> String {
    let kind = |c: char| match c {
        '\u{4e00}'..='\u{9fff}' | '々' => 1,
        '\u{30a1}'..='\u{30ff}' | '\u{ff66}'..='\u{ff9f}' => 2,
        '\u{3000}'..='\u{30a0}' => 0,
        _ if c.is_whitespace() => 0,
        _ => 3,
    };
    let mut out = String::new();
    let mut rest = s;
    while let Some(first) = rest.chars().next() {
        let k = kind(first);
        let end = rest.find(|c| kind(c) != k).unwrap_or(rest.len());
        let (run, tail) = rest.split_at(end);
        if k == 3 || (k != 0 && run.chars().nth(1).is_some()) {
            out.push_str(run);
            out.push(' ');
        }
        rest = tail;
    }
    out
}

/// An inclusive day range named by a query, and whether it is only days wide.
#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub struct Window {
    pub from: i32,
    pub to: i32,
    pub narrow: bool,
}

/// Resolves phrases such as "two weeks ago" or 先週 against `today`.
pub fn date_window(query: &str, today: i32) -> Option<Window> {
    let low = query.to_lowercase();
    let words: Vec<&str> = low.split(|c: char| !c.is_alphanumeric()).filter(|w| !w.is_empty()).collect();
    let around = |days: i32, slack: i32| {
        let at = today.saturating_sub(days);
        Some(Window { from: at.saturating_sub(slack), to: at.saturating_add(slack), narrow: slack < 10 })
    };
    let number = |w: &str| -> Option<i32> {
        let named = ["a", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"];
        match w {
            "an" => Some(1),
            "couple" => Some(2),
            "few" => Some(3),
            _ => w.parse().ok().or_else(|| named.iter().position(|n| *n == w).map(|i| i.max(1) as i32)),
        }
    };
    for i in 2..words.len() {
        if words[i] != "ago" {
            continue;
        }
        let count = if i >= 3 && words[i - 2] == "of" { words[i - 3] } else { words[i - 2] };
        let Some(n) = number(count).map(|n| n.clamp(0, 100_000)) else { continue };
        match words[i - 1].trim_end_matches('s') {
            "day" => return around(n, 2),
            "week" => return around(n * 7, 4),
            "month" => return around(n * 30, 10),
            "year" => return around(n * 365, 30),
            _ => {}
        }
    }
    // Longer phrases come first: 一昨日 contains 昨日.
    let points = [
        ("day before yesterday", 2, 2), ("一昨日", 2, 2), ("おととい", 2, 2), ("先々週", 14, 4), ("先々月", 60, 10),
        ("一昨年", 730, 30),
    ];
    if let Some(p) = points.iter().find(|p| low.contains(p.0)) {
        return around(p.1, p.2);
    }
    let spans = [
        ("yesterday", 2), ("昨日", 2), ("last two weeks", 16), ("past two weeks", 16), ("last week", 10),
        ("past week", 10), ("先週", 10), ("last month", 35), ("past month", 35), ("先月", 35),
        ("past few months", 110), ("this year", 366), ("今年", 366), ("last year", 730), ("去年", 730), ("昨年", 730),
    ];
    let s = spans.iter().find(|s| low.contains(s.0))?;
    Some(Window { from: today.saturating_sub(s.1), to: today, narrow: s.1 == 2 })
}

const PASSAGE_MAX: usize = 480;

/// Splits a document into passages of at most about 480 bytes, with 1-based line numbers.
///
/// Blank lines, headings and list items start a new passage.
pub fn passages(text: &str) -> Vec<(u32, &str)> {
    let mut out = vec![];
    let (mut start, mut start_line, mut at) = (0, 1, 0);
    for (i, line) in text.split_inclusive('\n').enumerate() {
        let no = i as u32 + 1;
        let t = line.trim();
        let heading = t.starts_with('#');
        let numbered = t.split_once(". ").is_some_and(|(n, _)| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()));
        let item = numbered || ["- ", "* ", "+ "].iter().any(|m| t.starts_with(m));
        if t.is_empty() || heading || item || at + line.len() - start > PASSAGE_MAX {
            split_long(&text[start..at], start_line, &mut out);
            (start, start_line) = (at, no);
        }
        at += line.len();
        if heading {
            split_long(&text[start..at], start_line, &mut out);
            (start, start_line) = (at, no + 1);
        }
    }
    split_long(&text[start..], start_line, &mut out);
    out
}

fn split_long<'a>(mut s: &'a str, line: u32, out: &mut Vec<(u32, &'a str)>) {
    let mut line = line + s.bytes().take_while(|b| b.is_ascii_whitespace()).filter(|&b| b == b'\n').count() as u32;
    s = s.trim();
    while !s.is_empty() {
        let mut cut = s.len();
        if cut > PASSAGE_MAX {
            cut = PASSAGE_MAX;
            while !s.is_char_boundary(cut) {
                cut -= 1;
            }
            // Prefer the last sentence end, then the last space, in the second half.
            let head = &s[..cut];
            let sentence = head.char_indices().rev().find(|&(i, c)| {
                matches!(c, '。' | '！' | '？' | '\n')
                    || (matches!(c, '.' | '!' | '?') && head[i + 1..].starts_with(' '))
            });
            let end = sentence.map(|(i, c)| i + c.len_utf8()).filter(|&e| e > cut / 2);
            cut = end.or_else(|| head.rfind(' ').filter(|&e| e > cut / 2)).unwrap_or(cut);
        }
        let (a, b) = s.split_at(cut);
        if a.chars().any(char::is_alphanumeric) {
            out.push((line, a.trim_end()));
        }
        line += a.bytes().filter(|&c| c == b'\n').count() as u32;
        s = b.trim_start();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn civil_dates() {
        assert_eq!(civil(0), (1970, 1, 1));
        assert_eq!(civil(-1), (1969, 12, 31));
        assert_eq!(civil(19_782), (2024, 2, 29));
        assert_eq!(civil(20_812), (2026, 12, 25));
        assert!((-200_000..200_000).step_by(37).all(|d| {
            let (y, m, dd) = civil(d);
            day_number(y, m, dd) == d
        }));
        assert_eq!(iso_day("log-2026-12-25.md"), Some(20_812));
        assert_eq!((iso_day("2026-02-30"), iso_day("2026-13-01"), iso_day("日本-a")), (None, None, None));
        assert_eq!((iso_day("12024-02-290"), iso_day("12024-02-29"), iso_day("2024-02-290")), (None, None, None));
        assert_eq!(iso_day("12024-02-290 2024-02-29"), Some(19_782));
    }

    #[test]
    fn halfwidth_kana_folds_with_sound_marks() {
        for (narrow, wide) in [
            ("ﾊﾞｯｸｱｯﾌﾟ", "バックアップ"),
            ("ｳﾞｧｲｵﾘﾝ", "ヴァイオリン"),
            ("ｶ\u{3099}ﾊ\u{309a}ハ\u{3099}", "ガパバ"),
            ("｢ﾃｽﾄ｣｡", "「テスト」。"),
            ("ｱﾞﾞｶﾟガ\u{3099}", "ア゛゛カ゜ガ\u{3099}"),
            ("abc 漢字", "abc 漢字"),
        ] {
            assert_eq!(fold_halfwidth_kana(narrow), wide, "{narrow}");
        }
    }

    #[test]
    fn today_reads_the_clock() {
        assert!(today() > day_number(2024, 1, 1));
    }

    #[test]
    fn speakers() {
        assert_eq!(split_speaker("Ann Lee: hi: there"), (Some("Ann Lee"), "hi: there"));
        assert_eq!(split_speaker("アリス：こんにちは"), (Some("アリス"), "こんにちは"));
        for s in ["https://x.y", "std::io is ok", "localhost:8080 up", "12:30 lunch", "a, b: c", "no label"] {
            assert_eq!(split_speaker(s), (None, s));
        }
    }

    #[test]
    fn topic_words_skip_small_talk() {
        assert_eq!(topic_words("続けて。どう？ お願いします"), "？ ");
        assert_eq!(topic_words("kotohaをmac対応に、テストも修正して"), "kotoha mac 対応 テスト 修正 ");
        assert_eq!(topic_words("fix src/main.rs please"), "fix src/main.rs please ");
    }

    #[test]
    fn windows() {
        let w = |q| date_window(q, 1000).map(|w| (w.from, w.to, w.narrow));
        assert_eq!(w("what did I buy 10 days ago?"), Some((988, 992, true)));
        assert_eq!(w("a couple of weeks ago"), Some((982, 990, true)));
        assert_eq!(w("two months ago"), Some((930, 950, false)));
        assert_eq!(w("一昨日の会議"), Some((996, 1000, true)));
        assert_eq!(w("昨日の会議"), Some((998, 1000, true)));
        assert_eq!(w("先週"), Some((990, 1000, false)));
        assert_eq!(w("999999999999 days ago"), None);
        assert_eq!(w("nothing"), None);
    }

    #[test]
    fn passages_follow_structure_and_size() {
        let p = passages("# Title\nintro one\nintro two\n\n- a\n  more\n- b\n1. c\n---\n");
        assert_eq!(p, [(1, "# Title"), (2, "intro one\nintro two"), (5, "- a\n  more"), (7, "- b"), (8, "1. c\n---")]);
        let long = "これは文です。".repeat(100);
        let parts = passages(&long);
        assert!(parts.len() > 3 && parts.iter().all(|x| x.1.len() <= PASSAGE_MAX && x.1.ends_with('。')));
        assert_eq!(parts.iter().map(|x| x.1).collect::<String>(), long);
        assert_eq!(passages("\n\n\nx")[0], (4, "x"));
    }
}
