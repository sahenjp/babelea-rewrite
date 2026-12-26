"""Regenerate src/o200k.bin, a cuckoo filter over the o200k_base vocabulary.

Usage: vocab.py <output>     (needs `tiktoken`; keep `place` in step with `known` in src/lex.rs)

65,536 buckets of four 16-bit tags. Each token's tag sits in one of its two buckets.
"""

import random
import struct
import sys

import tiktoken

MASK = (1 << 64) - 1


def place(token):
    h = 0xCBF29CE484222325
    for b in token:
        h = ((h ^ b) * 0x9E3779B97F4A7C15) & MASK
    h = ((h ^ h >> 32) * 0xD6E8FEB86659FD93) & MASK
    h ^= h >> 29
    return (h >> 48, h >> 32 & 0xFFFF), h & 0xFFFF or 1


random.seed(0)
buckets = [[] for _ in range(1 << 16)]
for token in tiktoken.get_encoding("o200k_base").token_byte_values():
    item = place(token)
    for _ in range(10_000):
        free = [i for i in item[0] if len(buckets[i]) < 4]
        if free:
            buckets[free[0]].append(item)
            break
        i, k = random.choice(item[0]), random.randrange(4)
        buckets[i][k], item = item, buckets[i][k]
    else:
        sys.exit("filter is full")
with open(sys.argv[1], "wb") as f:
    for b in buckets:
        f.write(struct.pack("<4H", *([tag for _, tag in b] + [0] * (4 - len(b)))))
