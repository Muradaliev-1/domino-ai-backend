"""Tez reposundan çatallandı (domino-research f82f9c9, A-11, 2026-11-29); artık uygulamanın kendi testi."""
"""K2: kesin sayım, marjinaller, örnekleyici. T-B1, T-B2, T-L3, T-L4, T-I7"""
import math
import random

from domino.belief import Belief
from domino.engine import ALL_TILES, Round, deal_hands
from domino.info import derive
from tests.helpers import brute_assignments, others_of, random_round_states


def small_positions(n_target=60, max_unseen=8, seed=10):
    rng = random.Random(seed)
    found = []
    for r in random_round_states(seed, 400, rng):
        for p in range(4):
            if sum(r.hand_sizes()) - len(r.hand(p)) <= max_unseen and not r.is_over:
                found.append((r.clone(), p))
        if len(found) >= n_target * 4:
            break
    rng.shuffle(found)
    return found[:n_target]


def test_TB1_total_matches_21_choose_7_7_7():
    b = Belief(unseen=list(ALL_TILES)[:21], caps=(7, 7, 7), forbidden=[(), (), ()])
    assert b.total() == math.factorial(21) // math.factorial(7) ** 3 == 399072960


def test_TB1_start_of_real_round():
    for seed in range(5):
        r = Round(deal_hands(seed, 1), seed % 4)
        assert derive(r.observation(seed % 4)).belief.total() == 399072960


def test_TB2_dp_matches_brute_force():
    positions = small_positions()
    assert len(positions) >= 40
    checked_pass_constraints = 0
    for r, p in positions:
        info = derive(r.observation(p))
        b = info.belief
        others = others_of(p)
        caps = [info.exact.hand_sizes[q] for q in others]
        forb = [info.exact.missing[q] for q in others]
        if any(forb):
            checked_pass_constraints += 1
        brute = brute_assignments(b.unseen, caps, forb)
        assert b.total() == len(brute) and len(brute) > 0
        poss = b.possible()
        for ti, t in enumerate(b.unseen):
            for i in range(3):
                bj = sum(1 for a in brute if a[ti] == i)
                assert b.joint_count(t, i) == bj, (t, i)
            assert poss[t] == frozenset(others[i] for i in range(3) if any(a[ti] == i for a in brute))
    assert checked_pass_constraints > 10     # pas kısıtlı örnekler de var


def test_TL3_samples_respect_all_constraints():
    rng = random.Random(1)
    n_checked = 0
    for r in random_round_states(77, 25, random.Random(5)):
        if r.consecutive_passes == 0 and len(r.events) % 3:
            continue
        for p in range(4):
            info = derive(r.observation(p))
            for _ in range(5):
                s = info.belief.sample(rng)
                assert set(s) == set(others_of(p))
                assert set().union(*s.values()) == set(info.exact.unseen)
                assert sum(len(v) for v in s.values()) == len(info.exact.unseen)
                for q, tiles in s.items():
                    assert len(tiles) == info.exact.hand_sizes[q]
                    assert all(a not in info.exact.missing[q] and b not in info.exact.missing[q]
                               for a, b in tiles)
                n_checked += 1
    assert n_checked > 500


def test_TL4_sampler_is_uniform_chi_square():
    chosen = None
    for r, p in small_positions(n_target=80):
        info = derive(r.observation(p))
        if 24 <= info.belief.total() <= 150 and any(info.exact.missing[q] for q in others_of(p)):
            chosen = (r, p, info)
            break
    assert chosen, "uygun örnek bulunamadı"
    r, p, info = chosen
    b, others = info.belief, others_of(p)
    total = b.total()
    N = 30000
    rng = random.Random(123)
    counts = {}
    for _ in range(N):
        s = b.sample(rng)
        key = tuple(next(i for i in range(3) if t in s[others[i]]) for t in b.unseen)
        counts[key] = counts.get(key, 0) + 1
    assert len(counts) == total                      # her geçerli atama görüldü
    exp = N / total
    chi2 = sum((c - exp) ** 2 / exp for c in counts.values())
    df = total - 1
    assert chi2 < df + 6 * math.sqrt(2 * df), (chi2, df)


def test_TI7_true_owner_always_possible_and_marginals_sane():
    """Sağlamlık: gerçek sahip her zaman 'possible' içinde. Marjinaller geçerli dağılım."""
    n = 0
    for r in random_round_states(500, 40, random.Random(9)):
        if len(r.events) % 2:
            continue
        for p in range(4):
            info = derive(r.observation(p))
            poss = info.possible()
            for q in others_of(p):
                for t in r.hand(q):
                    assert q in poss[t], (p, q, t, len(r.events))
            m = info.marginals()
            for t, d in m.items():
                assert abs(sum(d.values()) - 1.0) < 1e-9
            for q in others_of(p):                   # her oyuncunun beklenen taş sayısı = el boyutu
                assert abs(sum(m[t][q] for t in m) - info.exact.hand_sizes[q]) < 1e-6
            n += 1
    assert n > 1000
