/* Lexer, stemmer and token counter. Never reads outside [s, s+n) and never allocates. */
#include <immintrin.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#define MEMO_BITS 14 /* 256 KiB of cached stems, sized for L2. */
#define WORD_MAX 32u

typedef struct {
    uint64_t h;
    uint32_t pos, end;
} bab_term;

typedef struct {
    uint64_t stop[128], irr_key[64], irr_val[64];
    uint32_t n_stop, n_irr;
    struct {
        uint64_t key, val;
    } memo[1 << MEMO_BITS];
} bab_ctx;

enum { SEP, ALNUM, MULTI };
enum { K_SEP, K_LATIN, K_WIDE, K_KANJI, K_KATA, K_HIRA, K_OTHER };

static const uint8_t CLS[256] = {
    ['0' ... '9'] = ALNUM, ['A' ... 'Z'] = ALNUM, ['a' ... 'z'] = ALNUM, [0x80 ... 0xff] = MULTI,
};

static const char STOP[] =
    "a an the is are was were be been being have has had do does did will would could should can may "
    "might to of in for on at by with from as into about that this these those it its and or but if so "
    "not no yes what when where who whom which why how i you he she we they me him her us them my your "
    "his our their there here just very really also too some any all both each get got like know think "
    "going went go one two much many more most other out up down over after before then than now well oh "
    "hey hi yeah wow thanks thank sure okay ok ";

static const char IRREGULAR[] =
    "broke break broken break bought buy ate eat eaten eat saw see seen see took tak taken tak gave giv "
    "given giv made mak ran run swam swim swum swim wrote writ written writ drove driv driven driv flew "
    "fly flown fly found find won win met meet spent spend built build grew grow grown grow held hold "
    "kept keep left leav lost los paid pay sent send sold sell taught teach wore wear worn wear sang sing "
    "sung sing chose choos chosen choos spoke speak spoken speak fell fall fallen fall felt feel children "
    "child mice mous teeth tooth feet foot ";

static inline uint64_t mix(uint64_t a, uint64_t b) {
    unsigned __int128 r = (unsigned __int128)a * b;
    return (uint64_t)r ^ (uint64_t)(r >> 64);
}

/* `w` must be zero-filled from `len` to WORD_MAX. */
static inline uint64_t hash_word(const uint8_t *w, size_t len) {
    uint64_t a[4];
    memcpy(a, w, sizeof a);
    uint64_t h = mix(a[0] ^ 0x9e3779b97f4a7c15u, a[1] ^ 0xe7037ed1a0b428dbu ^ len);
    if (len > 16) h = mix(h ^ a[2], a[3] ^ 0x8ebc6af09c88c6e3u);
    return h | 1; /* 0 marks "no term" everywhere. */
}

static inline uint64_t hash_cp(uint32_t a, uint32_t b) {
    return mix(((uint64_t)a << 32 | b) ^ 0xa0761d6478bd642fu, 0x589965cc75374cc3u) | 1;
}

static uint64_t next_key(const char **p) {
    uint8_t b[8] = {0};
    size_t n = 0;
    while (**p != ' ') b[n++] = (uint8_t) * (*p)++;
    ++*p;
    uint64_t k;
    memcpy(&k, b, 8);
    return k;
}

size_t bab_ctx_size(void) { return sizeof(bab_ctx); }

/* `c` must be zeroed. */
void bab_ctx_init(bab_ctx *c) {
    for (const char *p = STOP; *p;) c->stop[c->n_stop++] = next_key(&p);
    for (const char *p = IRREGULAR; *p;) {
        c->irr_key[c->n_irr] = next_key(&p);
        c->irr_val[c->n_irr++] = next_key(&p);
    }
}

static const struct {
    char suf[8], rep[8];
    uint8_t n, min, dbl;
} SUFFIX[] = {
#define S(s, r, m, d) {s, r, sizeof(s) - 1, m, d}
    S("ational", "ate", 9, 0), S("tional", "tion", 8, 0), S("ization", "ize", 9, 0),
    S("fulness", "ful", 9, 0), S("iveness", "ive", 9, 0), S("ousness", "ous", 9, 0),
    S("ologist", "olog", 9, 0), S("ology", "olog", 7, 0),  S("grapher", "graph", 9, 0),
    S("graphy", "graph", 8, 0), S("ically", "ic", 8, 0),  S("ement", "", 7, 0),
    S("ation", "", 7, 0),      S("ition", "", 7, 0),      S("hood", "", 7, 0),
    S("ship", "", 7, 0),       S("ment", "", 6, 0),       S("ness", "", 6, 0),
    S("able", "", 6, 0),       S("ible", "", 6, 0),       S("ance", "", 6, 0),
    S("ence", "", 6, 0),       S("ical", "", 6, 0),       S("ious", "", 6, 0),
    S("tion", "", 6, 0),       S("sion", "", 6, 0),       S("ist", "", 5, 0),
    S("ism", "", 5, 0),        S("ity", "", 5, 0),        S("ive", "", 5, 0),
    S("ous", "", 5, 0),        S("ly", "", 5, 0),         S("er", "", 5, 1),
    S("or", "", 5, 0),         S("al", "", 5, 0),         S("ic", "", 5, 0),
#undef S
};

static inline int ends(const uint8_t *w, size_t n, const char *suf, size_t k) {
    return n >= k && memcmp(w + n - k, suf, k) == 0;
}

static size_t irregular(const bab_ctx *c, uint8_t *w, size_t n) {
    if (n > 8) return 0;
    uint64_t k;
    memcpy(&k, w, 8);
    for (uint32_t i = 0; i < c->n_irr; i++)
        if (c->irr_key[i] == k) {
            memcpy(w, &c->irr_val[i], 8);
            return strnlen((char *)w, 8);
        }
    return 0;
}

/* Stems the lowercase word in place and returns its new length. */
static __attribute__((noinline)) size_t stem(const bab_ctx *c, uint8_t *w, size_t n) {
    size_t k = irregular(c, w, n);
    if (k) return k;
    size_t full = n;
    if (n >= 5 && ends(w, n, "ies", 3)) n -= 2;
    else if (n >= 4 && ends(w, n, "es", 2)) n -= 2;
    else if (n >= 4 && w[n - 1] == 's' && w[n - 2] != 's' && w[n - 2] != 'u' && w[n - 2] != 'i') n -= 1;
    memset(w + n, 0, full - n);
    if ((k = irregular(c, w, n))) return k;

    int dbl = 0;
    if (n >= 5 && ends(w, n, "ied", 3)) n -= 2;
    else if (n >= 5 && ends(w, n, "ing", 3)) n -= 3, dbl = 1;
    else if (n >= 4 && ends(w, n, "ed", 2)) n -= 2, dbl = 1;

    for (size_t i = 0; i < sizeof SUFFIX / sizeof *SUFFIX; i++) {
        size_t sn = SUFFIX[i].n;
        if (n < SUFFIX[i].min || w[n - 1] != (uint8_t)SUFFIX[i].suf[sn - 1] || !ends(w, n, SUFFIX[i].suf, sn))
            continue;
        size_t rn = strlen(SUFFIX[i].rep);
        memcpy(w + n - sn, SUFFIX[i].rep, rn);
        n = n - sn + rn;
        dbl |= SUFFIX[i].dbl;
        break;
    }
    if (dbl && n >= 4 && w[n - 1] == w[n - 2] && memchr("bdfgmnprt", w[n - 1], 9)) n--;
    if (n >= 4 && w[n - 1] == 'e' && !memchr("eoy", w[n - 2], 3)) n--;
    if (n >= 4 && w[n - 1] == 'y') w[n - 1] = 'i';
    memset(w + n, 0, full - n);
    return n;
}

typedef struct {
    bab_ctx *c;
    bab_term *out;
    size_t n, cap;
} sink;

static inline void push(sink *k, uint64_t h, size_t pos, size_t end) {
    if (k->n < k->cap) k->out[k->n++] = (bab_term){h, (uint32_t)pos, (uint32_t)end};
}

/* Returns the stem's hash, or 0 for a stop word. */
static __attribute__((noinline)) uint64_t resolve(const bab_ctx *c, const uint8_t *w, size_t len) {
    uint8_t b[WORD_MAX];
    memcpy(b, w, WORD_MAX);
    uint64_t first;
    memcpy(&first, b, 8);
    if (len <= 8)
        for (uint32_t i = 0; i < c->n_stop; i++)
            if (c->stop[i] == first) return 0;
    return hash_word(b, stem(c, b, len));
}

/* `w` is lowercase ASCII, zero-filled to WORD_MAX. Stop words produce no term. */
static inline void word(sink *k, const uint8_t *w, size_t len, size_t pos, size_t end) {
    uint64_t key = hash_word(w, len);
    size_t slot = key >> (64 - MEMO_BITS);
    if (__builtin_expect(k->c->memo[slot].key != key, 0)) {
        k->c->memo[slot].val = resolve(k->c, w, len);
        k->c->memo[slot].key = key;
    }
    uint64_t val = k->c->memo[slot].val;
    if (k->n < k->cap) {
        /* Stored unconditionally: whether a word is a stop word is hard to predict. */
        k->out[k->n] = (bab_term){val, (uint32_t)pos, (uint32_t)end};
        k->n += val != 0;
    }
}

static inline __m256i load32(const uint8_t *s, size_t n, size_t i) {
    if (__builtin_expect(n - i >= 32, 1)) return _mm256_loadu_si256((const __m256i *)(s + i));
    uint8_t b[32] = {0};
    memcpy(b, s + i, n - i);
    return _mm256_loadu_si256((const __m256i *)b);
}

/* Kept in memory: calls clobber vector registers, and GCC would rebuild constants per word. */
#define V32(name, c) static const int8_t name[32] __attribute__((aligned(32))) = {[0 ... 31] = (c)}
V32(LO_A, 'A' - 1);
V32(HI_Z, 'Z' + 1);
V32(LO_a, 'a' - 1);
V32(HI_z, 'z' + 1);
V32(LO_0, '0' - 1);
V32(HI_9, '9' + 1);
V32(CASE, 0x20);

static inline __m256i in_range(__m256i v, const int8_t *lo, const int8_t *hi) {
    return _mm256_and_si256(_mm256_cmpgt_epi8(v, _mm256_load_si256((const __m256i *)lo)),
                            _mm256_cmpgt_epi8(_mm256_load_si256((const __m256i *)hi), v));
}

static inline int is_upper(uint8_t c) { return c >= 'A' && c <= 'Z'; }
static inline int is_digit(uint8_t c) { return c >= '0' && c <= '9'; }

static __attribute__((noinline)) void lower_word(sink *k, const uint8_t *s, size_t a, size_t b) {
    uint8_t w[WORD_MAX] = {0};
    size_t n = b - a > WORD_MAX ? WORD_MAX : b - a;
    for (size_t i = 0; i < n; i++) w[i] = s[a + i] | (is_upper(s[a + i]) ? 0x20 : 0);
    word(k, w, n, a, b);
}

/* Emits the parts of getUserById / HTTPServer; the caller emits the whole word. */
static __attribute__((noinline)) void camel(sink *k, const uint8_t *s, size_t a, size_t b) {
    size_t st = a;
    for (size_t i = a + 1; i <= b; i++) {
        int cut = i == b;
        if (!cut && is_upper(s[i]))
            cut = !is_upper(s[i - 1]) || (i + 1 < b && !is_upper(s[i + 1]) && !is_digit(s[i + 1]));
        if (!cut) continue;
        if (i == b && st == a) return;
        if (i - st > 1 || is_digit(s[st])) lower_word(k, s, st, i);
        st = i;
    }
}

/* Whether the mark at `j` sits inside one word: e-mail, don't, O'Brien, 1,000. */
static int joins(const uint8_t *s, size_t n, size_t j) {
    if (j == 0 || j + 1 >= n || CLS[s[j - 1]] != ALNUM || CLS[s[j + 1]] != ALNUM) return 0;
    if (s[j] == '-') return 1;
    /* Other contractions would collide with words: she'll, we're, it's. */
    if (s[j] == '\'')
        return ((s[j + 1] | 0x20) == 't' && (j + 2 == n || CLS[s[j + 2]] != ALNUM)) ||
               (is_upper(s[j - 1]) && (j == 1 || CLS[s[j - 2]] != ALNUM) && is_upper(s[j + 1]));
    return s[j] == ',' && is_digit(s[j - 1]) && n - j > 3 && is_digit(s[j + 1]) && is_digit(s[j + 2]) &&
           is_digit(s[j + 3]) && (j + 4 == n || !is_digit(s[j + 4]));
}

/* Emits the joined spelling of a compound that starts at `i`; its parts are emitted separately. */
static __attribute__((noinline)) void compound(sink *k, const uint8_t *s, size_t n, size_t i) {
    uint8_t w[WORD_MAX] = {0};
    size_t wn = 0, e = i;
    for (; e < n && (CLS[s[e]] == ALNUM || joins(s, n, e)); e++)
        if (CLS[s[e]] == ALNUM && wn < WORD_MAX) w[wn++] = s[e] | (is_upper(s[e]) ? 0x20 : 0);
    if (wn >= 3) word(k, w, wn, i, e);
}

/* Decodes one scalar at `i`; malformed bytes decode to 0 with length 1. */
static inline uint32_t decode(const uint8_t *s, size_t n, size_t i, size_t *len) {
    uint32_t c = s[i];
    size_t k = c >= 0xf0 ? 4 : c >= 0xe0 ? 3 : 2;
    *len = 1;
    if (c < 0x80) return c;
    if (c < 0xc2 || c > 0xf4 || n - i < k) return 0;
    uint32_t v = c & (0x7fu >> k);
    for (size_t j = 1; j < k; j++) {
        if ((s[i + j] & 0xc0) != 0x80) return 0;
        v = v << 6 | (s[i + j] & 0x3f);
    }
    *len = k;
    return v;
}

static inline int kind(uint32_t c) {
    if (c >= 0x4e00 && c <= 0x9fff) return K_KANJI;
    if (c >= 0x3041 && c <= 0x309f) return K_HIRA;
    if (c >= 0x30a1 && c <= 0x30ff && c != 0x30fb) return K_KATA;
    if (c < 0xc0) return K_SEP;
    if (c <= 0x24f || (c >= 0x1e00 && c <= 0x1eff)) return c == 0xd7 || c == 0xf7 ? K_SEP : K_LATIN;
    if ((c >= 0xff10 && c <= 0xff19) || (c >= 0xff21 && c <= 0xff3a) || (c >= 0xff41 && c <= 0xff5a)) return K_WIDE;
    if (c >= 0xff66 && c <= 0xff9f) return K_KATA;
    if ((c >= 0x3400 && c <= 0x4dbf) || (c >= 0xf900 && c <= 0xfaff) || c == 0x3005) return K_KANJI;
    if (c >= 0x20000 && c <= 0x323af) return K_KANJI;
    if ((c >= 0x2000 && c <= 0x2bff) || (c >= 0x3000 && c <= 0x303f) || c >= 0xfe00) return K_SEP;
    return K_OTHER;
}

static inline int particle(uint32_t c) {
    switch (c) {
    case 0x306e: case 0x306b: case 0x3092: case 0x306f: case 0x304c: case 0x3067: case 0x3068:
    case 0x3082: case 0x3078: case 0x3084: case 0x304b: case 0x306d: case 0x3088: case 0x306a: return 1;
    }
    return 0;
}

/* こと もの ため これ それ よう */
static inline int stop_bigram(uint32_t a, uint32_t b) {
    switch (a << 16 | b) {
    case 0x30533068: case 0x3082306e: case 0x305f3081: case 0x3053308c: case 0x305d308c: case 0x30883046: return 1;
    }
    return 0;
}

/* Base letters of U+00C0..U+00FF, so that cafe finds café. */
static const char BASE[] = "aaaaaaaceeeeiiiidnooooo ouuuuytsaaaaaaaceeeeiiiidnooooo ouuuuyty";

/* Word with accented Latin or full-width letters, starting at `i`. Returns the end offset. */
static __attribute__((noinline)) size_t mixed_word(sink *k, const uint8_t *s, size_t n, size_t i) {
    uint8_t w[WORD_MAX + 4] = {0};
    size_t len = 0, st = i, plain = 1;
    while (i < n) {
        size_t cl;
        uint32_t c = decode(s, n, i, &cl);
        if (c < 0x80) {
            if (CLS[c] != ALNUM) break;
            c |= is_upper((uint8_t)c) ? 0x20 : 0;
        } else {
            int kd = kind(c);
            if (kd == K_WIDE) {
                c -= 0xfee0;
                c |= is_upper((uint8_t)c) ? 0x20 : 0;
            } else if (kd == K_LATIN && c <= 0xff) {
                c = (uint8_t)BASE[c - 0xc0];
            } else if (kd == K_LATIN) {
                c |= 1;
                plain = 0;
            } else break;
        }
        if (len < WORD_MAX) {
            if (c < 0x80) w[len++] = (uint8_t)c;
            else if (c < 0x800) w[len++] = (uint8_t)(0xc0 | c >> 6), w[len++] = 0x80 | (c & 0x3f);
            else w[len++] = (uint8_t)(0xe0 | c >> 12), w[len++] = 0x80 | (c >> 6 & 0x3f), w[len++] = 0x80 | (c & 0x3f);
        }
        i += cl;
    }
    if (len > WORD_MAX) memset(w + WORD_MAX, 0, 4), len = WORD_MAX;
    if (plain && (len > 1 || is_digit(w[0]))) word(k, w, len, st, i);
    else if (len > 1) push(k, hash_word(w, len), st, i);
    return i;
}

/* Full-width forms of U+FF66..U+FF9D as offsets from U+3000. */
static const uint8_t WIDE_KATA[] = {
    0xf2, 0xa1, 0xa3, 0xa5, 0xa7, 0xa9, 0xe3, 0xe5, 0xe7, 0xc3, 0xfc, 0xa2, 0xa4, 0xa6, 0xa8, 0xaa, 0xab, 0xad, 0xaf,
    0xb1, 0xb3, 0xb5, 0xb7, 0xb9, 0xbb, 0xbd, 0xbf, 0xc1, 0xc4, 0xc6, 0xc8, 0xca, 0xcb, 0xcc, 0xcd, 0xce, 0xcf, 0xd2,
    0xd5, 0xd8, 0xdb, 0xde, 0xdf, 0xe0, 0xe1, 0xe2, 0xe4, 0xe6, 0xe8, 0xe9, 0xea, 0xeb, 0xec, 0xed, 0xef, 0xf3,
};

/* Decodes a scalar, folding half-width katakana and a following sound mark into one character. */
static uint32_t decode_wide(const uint8_t *s, size_t n, size_t i, size_t *len) {
    uint32_t c = decode(s, n, i, len);
    if (c < 0xff66 || c > 0xff9d) return c;
    c = 0x3000 + WIDE_KATA[c - 0xff66];
    size_t ml = 0;
    uint32_t mark = i + *len < n && s[i + *len] >= 0x80 ? decode(s, n, i + *len, &ml) : 0;
    int ha = c >= 0x30cf && c <= 0x30db;
    if (mark == 0xff9e && (ha || (c >= 0x30ab && c <= 0x30c8) || c == 0x30a6)) c = c == 0x30a6 ? 0x30f4 : c + 1;
    else if (mark == 0xff9f && ha) c += 2;
    else return c;
    *len += ml;
    return c;
}

/* Same-script run: character bigrams, plus single characters for kanji. */
static size_t cjk_run(sink *k, const uint8_t *s, size_t n, size_t i, uint32_t c, size_t cl, int kd) {
    size_t st = i, prev_at = i, count = 1;
    uint32_t prev = c;
    if (kd == K_KANJI) push(k, hash_cp(c, 0), i, i + cl);
    i += cl;
    while (i < n && s[i] >= 0x80) {
        c = decode_wide(s, n, i, &cl);
        if (kind(c) != kd) break;
        if (kd == K_KANJI) push(k, hash_cp(c, 0), i, i + cl);
        if (kd != K_HIRA || !stop_bigram(prev, c)) push(k, hash_cp(prev, c), prev_at, i + cl);
        prev = c, prev_at = i, count++;
        i += cl;
    }
    if (count == 1 && kd != K_KANJI && !(kd == K_HIRA && particle(prev))) push(k, hash_cp(prev, 0), st, i);
    return i;
}

/* Writes at most `cap` terms in text order; `cap >= n + 8` never truncates. */
size_t bab_lex(bab_ctx *ctx, const uint8_t *s, size_t n, bab_term *out, size_t cap) {
    sink k = {ctx, out, 0, cap};
    size_t i = 0;
    while (i < n) {
        if (CLS[s[i]] == SEP) {
            i++;
            continue;
        }
        if (CLS[s[i]] == MULTI) {
            size_t cl;
            uint32_t c = decode_wide(s, n, i, &cl);
            int kd = kind(c);
            if (kd == K_SEP) i += cl;
            else if (kd == K_LATIN || kd == K_WIDE) i = mixed_word(&k, s, n, i);
            else i = cjk_run(&k, s, n, i, c, cl, kd);
            continue;
        }
        __m256i v = load32(s, n, i);
        __m256i up = in_range(v, LO_A, HI_Z);
        __m256i low = _mm256_or_si256(v, _mm256_and_si256(up, _mm256_load_si256((const __m256i *)CASE)));
        __m256i al = _mm256_or_si256(in_range(low, LO_a, HI_z), in_range(v, LO_0, HI_9));
        uint32_t m = ~(uint32_t)_mm256_movemask_epi8(al);
        size_t len = m ? (size_t)__builtin_ctz(m) : 32;
        size_t j = i + len;
        if (len == 32)
            while (j < n && CLS[s[j]] == ALNUM) j++;
        if (j < n && s[j] >= 0xc3 && s[j] <= 0xe1) {
            size_t cl;
            if (kind(decode(s, n, j, &cl)) == K_LATIN) {
                i = mixed_word(&k, s, n, i);
                continue;
            }
        }
        uint8_t prev = i ? s[i - 1] : ' ', next = j < n ? s[j] : ' ';
        if ((next == '-' || next == '\'' || next == ',') && joins(s, n, j) && !(i && joins(s, n, i - 1)))
            compound(&k, s, n, i);
        if (len == 1) {
            uint8_t c = s[i];
            int alone = prev <= ' ' && next <= ' ';
            if (is_digit(c) || (prev != '\'' && next != '\'' && (alone || is_upper(c)) && (c | 0x20) != 'a' && (c | 0x20) != 'i'))
                lower_word(&k, s, i, j);
            i = j;
            continue;
        }
        uint32_t in_word = len == 32 ? ~0u : (1u << len) - 1;
        uint32_t ups = (uint32_t)_mm256_movemask_epi8(up) & in_word;
        if ((ups & ~1u) && ups != in_word) camel(&k, s, i, j);
        static const uint8_t KEEP[64] __attribute__((aligned(64))) = {[0 ... 31] = 0xff};
        uint8_t w[WORD_MAX];
        __m256i keep = _mm256_loadu_si256((const __m256i *)(KEEP + 32 - len));
        _mm256_storeu_si256((__m256i *)w, _mm256_and_si256(low, keep));
        word(&k, w, len, i, j);
        i = j;
    }
    return k.n;
}

/* Looks a hash up in the cuckoo filter written by bench/vocab.py; about 1 in 10,000 false hits. */
static inline int known(const uint8_t *vocab, uint64_t h) {
    h = (h ^ h >> 32) * 0xd6e8feb86659fd93u;
    h ^= h >> 29;
    uint64_t tag = (h & 0xffff ? h & 0xffff : 1) * 0x0001000100010001u, a, b;
    memcpy(&a, vocab + 8 * (h >> 48), 8);
    memcpy(&b, vocab + 8 * (h >> 32 & 0xffff), 8);
    a ^= tag, b ^= tag;
    /* A matching tag leaves a zero 16-bit lane. */
    return (((a - 0x0001000100010001u) & ~a) | ((b - 0x0001000100010001u) & ~b)) >> 15 & 0x0001000100010001u ? 1 : 0;
}

/* Longest vocabulary entry considered, in bytes. */
#define TOKEN_MAX 24

/*
 * Counts o200k_base tokens by longest match against its vocabulary, which tracks real BPE
 * closely. Stops at `limit` and returns the prefix length that fits; a cut never splits a
 * character or, unless the text has no earlier break, an ASCII word.
 */
size_t bab_tokens(const uint8_t *vocab, const uint8_t *s, size_t n, uint32_t limit, uint32_t *used) {
    size_t i = 0;
    uint32_t t = 0;
    while (i < n) {
        size_t end = n - i > TOKEN_MAX ? i + TOKEN_MAX : n, best = i;
        uint64_t h = 0xcbf29ce484222325u;
        int misses = 0;
        for (size_t j = i; j < end;) {
            h = (h ^ s[j++]) * 0x9e3779b97f4a7c15u;
            if (j == n || (s[j] & 0xc0) != 0x80) {
                if (known(vocab, h)) best = j, misses = 0;
                /* Non-ASCII tokens are short; each extra probe risks a long false match. */
                else if (s[j - 1] >= 0x80 && ++misses == 2) break;
            }
            /* No token has a space after another character. */
            if (j < n && s[j] == ' ' && s[j - 1] != ' ') break;
        }
        uint32_t cost = 1;
        if (best == i) {
            /* A character outside the vocabulary is spelled with byte tokens. */
            size_t cl;
            decode(s, n, i, &cl);
            best = i + cl;
            cost = cl > 2 ? (uint32_t)cl - 1 : (uint32_t)cl;
        }
        if (cost > limit - t) break;
        t += cost;
        i = best;
    }
    *used = t;
    if (i < n) {
        size_t cut = i;
        while (cut && CLS[s[cut]] == ALNUM && CLS[s[cut - 1]] == ALNUM) cut--;
        if (cut) i = cut;
        while (i && s[i - 1] == ' ') i--;
    }
    return i;
}
