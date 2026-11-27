"""Deterministic pseudo-random numbers that a JavaScript engine can reproduce bit for bit.

mulberry32 (the common JS one-liner) on unsigned 32-bit patterns:

    a |= 0; a = a + 0x6D2B79F5 | 0;
    t = Math.imul(a ^ a >>> 15, 1 | a);
    t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t;
    return ((t ^ t >>> 14) >>> 0) / 4294967296;

Streams: `Rng(seed, stream)` starts mulberry32 at state 16*seed + stream and discards nothing.
Normals use the polar-free Box-Muller form  z = sqrt(-2 ln(1 - u1)) cos(2 pi u2), one normal per
two uniforms (the sine partner is discarded so the draw order is trivial to port).
"""
import math

import numpy as np

M32 = 0xFFFFFFFF

# stream ids (documented in site/data/README.md)
STREAM_W = 1        # initial feedforward weights
STREAM_M = 2        # initial lateral weights (unused by the shipped inits, M0 = m0 * I)
STREAM_ORDER = 3    # online sample order (one Fisher-Yates permutation per epoch)
STREAM_DATA = 4     # synthetic datasets
STREAM_SHUFFLE = 5  # shuffled-pairing control


def _imul(a, b):
    return (a * b) & M32


class Rng:
    def __init__(self, seed, stream=0):
        self.a = (16 * int(seed) + int(stream)) & M32

    def uint32(self):
        self.a = (self.a + 0x6D2B79F5) & M32
        a = self.a
        t = _imul(a ^ (a >> 15), 1 | a)
        t = ((t + _imul(t ^ (t >> 7), 61 | t)) & M32) ^ t
        return (t ^ (t >> 14)) & M32

    def random(self):
        """Uniform on [0, 1)."""
        return self.uint32() / 4294967296.0

    def uniform(self, n):
        return np.array([self.random() for _ in range(int(n))])

    def normal(self, n):
        out = np.empty(int(n))
        for i in range(int(n)):
            u1 = self.random()
            u2 = self.random()
            out[i] = math.sqrt(-2.0 * math.log(1.0 - u1)) * math.cos(2.0 * math.pi * u2)
        return out

    def permutation(self, n):
        """Fisher-Yates, from the top: for i = n-1 .. 1, j = floor(u * (i + 1)), swap(i, j)."""
        p = list(range(int(n)))
        for i in range(int(n) - 1, 0, -1):
            j = int(self.random() * (i + 1))
            p[i], p[j] = p[j], p[i]
        return np.array(p, dtype=int)
