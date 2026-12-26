/* Allocation-free C11 interface to babelea speculative drafting and token masks. */
#ifndef BABELEA_H
#define BABELEA_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define BABELEA_OK                     0
#define BABELEA_NO_MATCH               1
#define BABELEA_ERR_NULL_PTR         (-1)
#define BABELEA_ERR_INVALID_LEN      (-2)
#define BABELEA_ERR_BUFFER_TOO_SMALL (-3)

/* 200,000 token bits. */
#define BABELEA_VOCAB_200K_BYTES ((size_t)25000u)

/*
 * General contract
 *
 * Every function is stateless and reentrant: calls may run concurrently as long
 * as no thread writes a buffer that another call is using. Outputs must not
 * overlap inputs or each other. Nothing is allocated or retained.
 *
 * Any NULL pointer argument yields BABELEA_ERR_NULL_PTR, also when its stated
 * length is 0: (NULL, 0) is not an empty buffer.
 */

/*
 * Proposes bytes likely to follow prefix, copied from context.
 *
 * Matching: let n = min(prefix_len, 64). Suffixes of prefix are tried from n
 * bytes down to 3 bytes; a prefix shorter than 3 bytes must match whole. The
 * longest matching suffix wins, at its latest occurrence in context that has at
 * least one byte after it.
 *
 * The proposal is at most 64 bytes, ends after the first newline, and is trimmed
 * so that it does not end inside a UTF-8 sequence. It is a byte span and is NOT
 * NUL-terminated; use *out_len.
 *
 * context_len and prefix_len must be in 1..=PTRDIFF_MAX.
 * To query the length, pass a non-null out_buf with out_cap == 0.
 *
 * Returns
 *   BABELEA_OK                    *out_len bytes written to out_buf
 *   BABELEA_NO_MATCH              *out_len = 0
 *   BABELEA_ERR_BUFFER_TOO_SMALL  nothing written; *out_len = length required
 *   BABELEA_ERR_NULL_PTR          *out_len = 0, if out_len is not NULL
 *   BABELEA_ERR_INVALID_LEN       *out_len = 0
 */
int32_t babelea_draft_propose(const uint8_t *context, size_t context_len,
                              const uint8_t *prefix, size_t prefix_len,
                              uint8_t *out_buf, size_t out_cap, size_t *out_len);

/*
 * Token masks
 *
 * allowed_ascii_mask is mask_len bytes, 16 or 32: byte value c (below
 * 8 * mask_len) is allowed if allowed_ascii_mask[c / 8] & (1u << (c % 8)).
 *
 * vocab_bits uses the same LSB-first order: token id is allowed if
 * vocab_bits[id / 8] & (1u << (id % 8)). Nothing is written on error.
 */

/*
 * Byte-identity mask: token id c is allowed exactly when byte c is, which is
 * correct ONLY for tokenizers whose ids below 256 equal the byte values. For
 * others, such as o200k_base, use babelea_dfa_vocab_mask_mapped.
 *
 * vocab_bits_len must be at least BABELEA_VOCAB_200K_BYTES; exactly that many
 * bytes are written.
 */
int32_t babelea_dfa_vocab_mask(uint8_t *vocab_bits, size_t vocab_bits_len,
                               const uint8_t *allowed_ascii_mask, size_t mask_len);

/*
 * Mapped mask: allows token byte_to_token_id[c] for every allowed byte c.
 *
 * byte_to_token_id points to 256 uint32_t, suitably aligned; UINT32_MAX marks a
 * byte with no token. vocab_size must be nonzero, and vocab_bits_len at least
 * (vocab_size + 7) / 8; exactly that many bytes are written. For o200k_base,
 * vocab_size 200019 needs 25003 bytes.
 *
 * Returns BABELEA_ERR_INVALID_LEN for a bad mask_len, a zero vocab_size, or an
 * allowed byte whose id is not below vocab_size.
 */
int32_t babelea_dfa_vocab_mask_mapped(uint8_t *vocab_bits, size_t vocab_bits_len,
                                      size_t vocab_size,
                                      const uint32_t *byte_to_token_id,
                                      const uint8_t *allowed_ascii_mask, size_t mask_len);

#ifdef __cplusplus
}
#endif

#endif /* BABELEA_H */
