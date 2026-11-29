"""Tez reposundan çatallandı (domino-research f82f9c9, A-11, 2026-11-29); artık uygulamanın kendi testi."""
import unittest

from domino.engine import Round, RoundResult


class Skip(unittest.SkipTest):
    pass


def expect_raises(exc, fn):
    try:
        fn()
    except exc:
        return
    raise AssertionError(f"{exc.__name__} bekleniyordu")


def mk(hands, starter=0, forced=None):
    return Round(hands, starter, forced)


def res(w, pts, pot_add=0, last=0, reason="out"):
    return RoundResult(reason, w, pts, pot_add, (0, 0), last, None)


def tie(pot, last=0):
    return RoundResult("blocked", None, 0, pot, (0, 0), last, None)


# ── bilgi katmanı testleri için yardımcılar ──────────────────
import random as _random

from domino.engine import deal_hands as _deal_hands


def random_round_states(seed: int, n_games: int, rng: _random.Random):
    """Rastgele oyunlarda her adımda canlı Round'u verir (tüketici kopyalamalı: clone)."""
    for g in range(n_games):
        r = Round(_deal_hands(seed + g, 1), rng.randrange(4))
        while not r.is_over:
            yield r
            r.apply(rng.choice(r.legal_moves()))


def brute_assignments(unseen, caps, forbidden):
    """BAĞIMSIZ kaba kuvvet: görünmeyen taşların oyunculara tüm geçerli atamaları (küçük örnekler)."""
    unseen = list(unseen)
    out = []

    def rec(k, counts, cur):
        if k == len(unseen):
            if tuple(counts) == tuple(caps):
                out.append(tuple(cur))
            return
        t = unseen[k]
        for i in range(3):
            if t[0] in forbidden[i] or t[1] in forbidden[i] or counts[i] >= caps[i]:
                continue
            counts[i] += 1
            cur.append(i)
            rec(k + 1, counts, cur)
            cur.pop()
            counts[i] -= 1

    rec(0, [0, 0, 0], [])
    return out


def others_of(p):
    return tuple((p + i) % 4 for i in (1, 2, 3))
