"""Tez reposundan çatallandı (domino-research f82f9c9, A-11, 2026-11-29); artık uygulamanın kendi testi."""
"""K1 (kesin), K3 (sayaç), kapatma. T-I1..T-I6, T-I8"""
import random

from domino.engine import ALL_TILES, PASS, Move, Round, deal_hands, hand_value
from domino.info import derive
from tests.helpers import brute_assignments, expect_raises, others_of, random_round_states

ZEROS = [(0, i) for i in range(7)]


def zero_deal():
    """p0 yedi tane 0'lı taşın hepsine sahip. Diğerleri 0 taşımıyor (dolu 28 taşlık dağıtım)."""
    rest = [t for t in ALL_TILES if 0 not in t]
    return [list(ZEROS), rest[0:7], rest[7:14], rest[14:21]]


def test_TI1_pass_excludes_numbers_and_forces_owner():
    r = Round(zero_deal(), 0)
    r.apply(Move((0, 0), "R"))
    for _ in range(3):
        r.apply(PASS)                                # p1, p2, p3 sırayla 0'dan pas geçti
    info = derive(r.observation(2))
    poss = info.possible()
    zeros_left = [t for t in ZEROS if t != (0, 0)]
    for t in zeros_left:
        assert poss[t] == frozenset({0}), t          # p1 ve p3 pas geçti, p2 benim: sahibi p0
    assert info.exact.missing[1] == {0} and info.exact.missing[3] == {0}
    assert info.exact.unseen_with[0] == 6


def test_TI2_counts_conserved_every_state():
    for r in random_round_states(21, 30, random.Random(3)):
        for p in range(4):
            e = derive(r.observation(p)).exact
            for n in range(7):
                assert e.played_with[n] + e.mine_with[n] + e.unseen_with[n] == 7
                assert e.dead[n] == (e.played_with[n] == 7)
                assert not (e.control[n] and e.dead[n])
            assert len(e.unseen) == sum(e.hand_sizes[q] for q in others_of(p))


def test_TI3_control_indicator():
    r = Round(zero_deal(), 0)
    e = derive(r.observation(0)).exact
    assert e.control[0] and e.unseen_with[0] == 0    # 0'ın yedi taşı da bende
    assert not any(e.control[n] for n in range(1, 7))
    r.apply(Move((0, 0), "R"))
    assert derive(r.observation(0)).exact.control[0]
    # rakip gözünden: 0'lı taşlar görünmeyen, kontrol yok
    assert not derive(r.observation(1)).exact.control[0]


def test_TI3_control_false_when_one_tile_still_unseen():
    rest = [t for t in ALL_TILES if 0 not in t]
    hands = [list(ZEROS[:6]) + [rest[0]], [(0, 6)] + rest[1:7], rest[7:14], rest[14:21]]
    r = Round(hands, 0)
    e = derive(r.observation(0)).exact
    assert e.unseen_with[0] == 1 and not e.control[0]      # (0|6) başkasında
    assert derive(r.observation(1)).exact.mine_with[0] == 1


def test_TI3_control_matches_independent_definition():
    for r in random_round_states(33, 30, random.Random(6)):
        for p in range(4):
            e = derive(r.observation(p)).exact
            mine = set(r.hand(p))
            for n in range(7):
                tiles = [t for t in ALL_TILES if n in t]
                all_accounted = all(t in e.played or t in mine for t in tiles)
                assert e.control[n] == (all_accounted and any(t in mine for t in tiles))


def test_TI4_soft_counters():
    r = Round(zero_deal(), 0)
    r.apply(Move((0, 0), "R"))                       # açılış: çift
    r.apply(PASS)
    r.apply(PASS)
    r.apply(PASS)
    r.apply(Move((0, 1), "L"))                       # 0'ın üstüne oynadı, ucu 1'e çevirdi
    s = derive(r.observation(1)).soft
    assert s.first_play_double[0] is True and s.first_play_double[1] is None
    assert s.opened[0][0] == 1 and s.opened[0][1] == 1
    assert s.covered[0][0] == 1
    assert s.plays_with[0][0] == 2 and s.plays_with[0][1] == 1
    assert s.n_passes == (0, 1, 1, 1)


def test_TI5_certain_closing_equals_actual_closing():
    n_close = n_checked = 0
    for r in random_round_states(900, 250, random.Random(11)):
        p = r.current_player
        info = derive(r.observation(p))
        certain = set(info.certain_closing_moves())
        for mv in r.legal_moves():
            if mv.is_pass or not r.board:
                continue
            r2 = r.clone()
            r2.apply(mv)
            closed = False
            if not r2.is_over or r2.result.reason == "blocked":
                while not r2.is_over:
                    if r2.legal_moves() != [PASS]:
                        break
                    r2.apply(PASS)
                closed = r2.is_over and r2.result.reason == "blocked"
            assert (mv in certain) == closed, (mv, closed)
            n_checked += 1
            if closed:
                n_close += 1
                assert r2.result.last_tile_player == p
                rest = [t for t in r.hand(p) if t != mv.tile]
                tot = [0, 0]
                for q in range(4):
                    tot[q % 2] += hand_value(rest if q == p else r.hand(q))
                assert r2.result.team_totals == tuple(tot)
    assert n_close > 20 and n_checked > 1000


def test_TI6_close_outcome_matches_brute_force():
    rng = random.Random(4)
    tested = 0
    for r in random_round_states(1200, 400, random.Random(8)):
        p = r.current_player
        info = derive(r.observation(p))
        closing = info.certain_closing_moves()
        if not closing or len(info.exact.unseen) > 8:
            continue
        mv = closing[0]
        others = others_of(p)
        caps = [info.exact.hand_sizes[q] for q in others]
        forb = [info.exact.missing[q] for q in others]
        brute = brute_assignments(info.belief.unseen, caps, forb)
        rest = [t for t in r.hand(p) if t != mv.tile]
        win = tie = loss = 0
        delta = 0.0
        for a in brute:
            hands = {q: [] for q in others}
            for t, i in zip(info.belief.unseen, a):
                hands[others[i]].append(t)
            tot = [hand_value(rest) if p % 2 == 0 else 0, hand_value(rest) if p % 2 == 1 else 0]
            tot = [0, 0]
            tot[p % 2] += hand_value(rest)
            for q in others:
                tot[q % 2] += hand_value(hands[q])
            mine, opp = tot[p % 2], tot[1 - p % 2]
            if mine < opp:
                win += 1
                delta += opp
            elif mine > opp:
                loss += 1
                delta -= mine
            else:
                tie += 1
        n = len(brute)
        out = info.close_outcome(mv, rng, n_samples=4000)
        assert abs(out.p_win - win / n) < 0.05 and abs(out.p_loss - loss / n) < 0.05
        assert abs(out.p_tie - tie / n) < 0.05
        assert abs(out.exp_delta - delta / n) < 1.5
        tested += 1
        if tested >= 12:
            break
    assert tested >= 8


def test_TI8_info_accepts_only_observation_and_ignores_hidden_hands():
    r = Round(deal_hands(1, 1), 0)
    expect_raises(TypeError, lambda: derive(r))
    rng = random.Random(0)
    checked = 0
    for r in random_round_states(60, 8, random.Random(2)):
        if len(r.events) % 4:
            continue
        for p in range(4):
            a = derive(r.observation(p))
            r2 = r.clone()
            others = others_of(p)
            pool = [t for q in others for t in r2._hands[q]]
            rng.shuffle(pool)
            i = 0
            for q in others:
                s = len(r2._hands[q])
                r2._hands[q] = set(pool[i:i + s])
                i += s
            b = derive(r2.observation(p))
            assert a.exact == b.exact and a.soft == b.soft
            assert a.marginals() == b.marginals() and a.possible() == b.possible()
            assert a.certain_closing_moves() == b.certain_closing_moves()
            checked += 1
    assert checked > 50
