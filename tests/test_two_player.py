"""Tez reposundan çatallandı (domino-research f82f9c9, A-11, 2026-11-29); artık uygulamanın kendi testi."""
"""2 kişilik mod: T-2P0..T-2P10 (R-20..R-28). T-2P0: 4 kişilik motor bit bit aynı."""
import hashlib
import random

from domino.engine import (ALL_TILES, PASS, Match, Match2, Move, Observation2, Round2, deal_hands2,
                           hand_value, opening_2p)
from tests.helpers import expect_raises, res, tie

# 2cc814b'de (2 kişilik mod eklenmeden önce) aynı fonksiyonla ölçüldü
GOLDEN_4P = "7ca1dd678695b627a6b279f6ab269082c5ede1bdd8201acb5d540cf505683b5a"


def _trace4(n=300):
    h = hashlib.sha256()
    for s in range(n):
        m = Match(f"G4:{s}")
        rng = random.Random(s)
        while m.winner is None:
            r = m.new_round()
            while not r.is_over:
                r.apply(rng.choice(r.legal_moves()))
            for e in r.events:
                h.update(repr(e).encode())
            h.update(repr(r.result).encode())
            m.apply_result(r.result)
            h.update(repr(m.public_state()).encode())
    return h.hexdigest()


def test_T2P0_four_player_trace_unchanged():
    assert _trace4() == GOLDEN_4P


def test_T2P1_deal_partition_and_determinism():
    for s in range(50):
        hands, bone = deal_hands2(s, 1)
        assert [len(h) for h in hands] == [7, 7] and len(bone) == 14
        assert sorted(hands[0] + hands[1] + bone) == sorted(ALL_TILES)
        assert deal_hands2(s, 1) == (hands, bone)
    assert deal_hands2(0, 1) != deal_hands2(0, 2) and deal_hands2(0, 1, 0) != deal_hands2(0, 1, 1)
    expect_raises(ValueError, lambda: Round2([[(0, 1)], [(0, 1)]], [], 0))
    expect_raises(ValueError, lambda: Round2([[(0, 1)], [(0, 2)]], [(0, 2)], 0))
    expect_raises(ValueError, lambda: Round2([[(0, 1)], [(0, 2)], [(0, 3)]], [], 0))


def test_T2P2_opening_ladder():
    assert opening_2p([[(1, 1), (6, 6)], [(0, 0)]]) == (0, (1, 1))
    assert opening_2p([[(0, 0), (6, 6)], [(2, 2)]]) == (1, (2, 2))
    assert opening_2p([[(0, 1)], [(5, 5), (6, 6)]]) == (1, (5, 5))
    assert opening_2p([[(0, 0), (0, 1)], [(2, 3)]]) == (0, (0, 0))
    assert opening_2p([[(0, 1)], [(2, 3)]]) is None
    m = Match2(3)
    r = m.new_round()
    assert r.legal_moves() == [Move(r.forced_opening, "R")]
    assert opening_2p(r.initial_hands) == (r.starter, r.forced_opening)


def test_T2P3_redeal_when_no_ladder_double():
    seen = 0                                           # olasılık C(21,7)/C(28,14) ~ %0,29: geniş aralık
    for s in range(3000):
        m = Match2(s)
        r = m.new_round()
        if m.last_redeals:
            seen += 1
            for a in range(m.last_redeals):           # önceki denemelerde iki elde de merdiven çifti yok
                assert opening_2p(deal_hands2(s, 1, a)[0]) is None
            assert r.initial_hands == tuple(tuple(h) for h in deal_hands2(s, 1, m.last_redeals)[0])
    assert seen > 0


def test_T2P4_draw_two_at_a_time_until_playable():
    r = Round2([[(6, 6), (1, 2)], [(0, 1), (0, 2)]], [(3, 4), (3, 5), (2, 6), (4, 4), (5, 5), (1, 1)], 0)
    r.apply(Move((6, 6), "R"))
    draws = [e for e in r.events if e.kind == "draw"]
    assert [(e.player, e.left_end, e.right_end) for e in draws] == [(1, 6, 6), (1, 6, 6)]
    assert r.hand(1) == ((0, 1), (0, 2), (2, 6), (3, 4), (3, 5), (4, 4))
    assert r.boneyard == [(5, 5), (1, 1)] and r.observation(0).boneyard_size == 2
    assert r.legal_moves() == [Move((2, 6), "L")]


def test_T2P5_no_draw_when_playable():
    r = Round2([[(6, 6), (1, 2)], [(0, 6), (0, 2)]], [(3, 4), (3, 5), (2, 4), (4, 4)], 0)
    r.apply(Move((6, 6), "R"))
    assert not any(e.kind == "draw" for e in r.events) and len(r.boneyard) == 4


def test_T2P6_last_two_never_drawn_and_out_scoring():
    r = Round2([[(6, 6), (1, 2)], [(0, 1), (0, 2)]], [(3, 4), (3, 5), (2, 6), (4, 4), (5, 5), (1, 1)], 0)
    r.apply(Move((6, 6), "R"))
    r.apply(Move((2, 6), "L"))                         # uçlar 2,6
    r.apply(Move((1, 2), "L"))                         # A bitirdi
    res_ = r.result
    assert res_.reason == "out" and res_.winner_team == 0 and res_.finisher == 0
    assert res_.points == 1 + 2 + 7 + 8 + 8            # yalnız rakibin eli, bazar (5|5, 1|1) yok (R-24)
    assert r.boneyard == [(5, 5), (1, 1)]


def test_T2P7_two_passes_block_and_boneyard_excluded():
    r = Round2([[(6, 6), (0, 1)], [(2, 3)]], [(4, 5), (4, 4)], 0)
    r.apply(Move((6, 6), "R"))
    assert r.legal_moves() == [PASS] and len(r.boneyard) == 2     # R-22: son 2 çekilmez
    r.apply(PASS)
    assert not r.is_over
    r.apply(PASS)
    assert r.is_over and len(r.events) == 3
    assert r.result.reason == "blocked" and r.result.winner_team == 0 and r.result.points == 5
    assert r.result.team_totals == (1, 5) and r.result.last_tile_player == 0


def test_T2P8_blocked_tie_and_zero_zero():
    r = Round2([[(6, 6), (0, 0)], [(1, 2), (5, 6)]], [(3, 4), (4, 4)], 0)
    r.apply(Move((6, 6), "R"))
    r.apply(Move((5, 6), "R"))                         # uçlar 6,5
    r.apply(PASS)
    r.apply(PASS)
    assert r.result.reason == "blocked" and r.result.team_totals == (10, 3) and r.result.winner_team == 1
    assert r.result.points == 10 and hand_value([(0, 0)]) == 10


def test_T2P9_match_flow_same_scoring_rules():
    m = Match2(5)
    m.apply_result(res(0, 12))                         # 13 eşiği, bekleyen (R-16, R-17) Match ile aynı
    assert m.pending == [12, 0] and m.next_start() is None
    r = m.new_round()
    assert r.forced_opening is not None                # R-27: hâlâ puan yok → merdiven
    m.apply_result(res(1, 20, last=1))
    assert m.score == [0, 20] and m.pending == [0, 0] and m.next_start() == 1
    r = m.new_round()
    assert r.forced_opening is None and r.starter == 1 # R-26: son taşı koyan, serbest
    m.apply_result(tie(9, last=0))
    assert m.pending == [9, 9] and m.next_start() == 0
    assert m.new_round().starter == 0


def test_T2P10_random_invariants_no_leak_clone():
    rng = random.Random(7)
    draws = 0
    for s in range(150):
        m = Match2(f"I:{s}")
        while m.winner is None and m.round_no < 200:
            r = m.new_round()
            while not r.is_over:
                hs = r.hand_sizes()
                assert len(hs) == 2
                assert sum(hs) + len(r.board) + len(r.boneyard) == 28
                assert len(r.boneyard) >= 2 and len(r.boneyard) % 2 == 0
                if r.board and len(r.boneyard) > 2:   # çekilebilir varken sırası gelenin oynanabilir taşı var
                    assert r.legal_moves() != [PASS]
                o = r.observation(r.current_player)
                assert isinstance(o, Observation2) and o.boneyard_size == len(r.boneyard)
                assert set(o.hand) == set(r.hand(r.current_player))
                assert not hasattr(o, "boneyard")
                c = r.clone()
                mv = rng.choice(r.legal_moves())
                c.apply(mv)
                r.apply(mv)
                assert c.events == r.events and c.boneyard == r.boneyard and c.result == r.result
            draws += sum(e.kind == "draw" for e in r.events)
            m.apply_result(r.result)
        assert m.winner in (0, 1)
    assert draws > 0


def test_T2P4b_clone_has_own_boneyard():
    r = Round2([[(6, 6), (1, 2)], [(0, 1), (0, 2)]], [(3, 4), (3, 5), (2, 6), (4, 4), (5, 5), (1, 1)], 0)
    c = r.clone()
    c.apply(Move((6, 6), "R"))                         # kopyada B çeker
    assert len(r.boneyard) == 6 and r.hand(1) == ((0, 1), (0, 2)) and not r.events
    assert isinstance(c, Round2) and len(c.boneyard) == 2
