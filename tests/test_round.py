"""Tez reposundan çatallandı (domino-research f82f9c9, A-11, 2026-11-29); artık uygulamanın kendi testi."""
"""Tur kuralları: T-01..T-14, T-17, T-18 (Domino-Tez/06 - Test Plani.md)"""
from domino.engine import (ALL_TILES, OPENING_TILE, PASS, IllegalMove, Match, Move,
                           Round, deal_hands, hand_value, missing_from_events, team_of)
from tests.helpers import expect_raises, mk


def test_T01_deal_is_complete_partition():
    for rn in range(1, 60):
        hands = deal_hands(123, rn)
        assert len(hands) == 4 and all(len(h) == 7 for h in hands)
        flat = [t for h in hands for t in h]
        assert len(set(flat)) == 28 and set(flat) == set(ALL_TILES)


def test_T01_constructor_rejects_duplicates():
    expect_raises(ValueError, lambda: mk([[(1, 2)], [(1, 2)], [(3, 3)], [(4, 4)]]))
    expect_raises(ValueError, lambda: mk([[(1, 2), (2, 1)], [], [], []]))


def test_T02_teams_and_turn_order():
    assert [team_of(p) for p in range(4)] == [0, 1, 0, 1]
    r = mk([[(0, 0), (1, 2)], [(1, 1), (1, 3)], [(2, 2), (2, 3)], [(3, 3), (3, 4)]], starter=2)
    r.apply(Move((2, 2), "R"))
    assert r.current_player == 3
    assert r.legal_moves() == [PASS]      # ends 2,2 ve p3'te 2 yok
    r.apply(PASS)
    assert r.current_player == 0


def test_T03_first_round_starts_with_11_holder():
    for seed in range(30):
        m = Match(seed)
        r = m.new_round()
        assert OPENING_TILE in r.hand(r.starter)
        assert r.legal_moves() == [Move((1, 1), "R")]
        r.apply(r.legal_moves()[0])
        assert r.board == [(1, 1)] and (r.left_end, r.right_end) == (1, 1)
        assert r.current_player == (r.starter + 1) % 4


def test_T04_legal_moves_match_ends():
    r = mk([[(1, 3), (6, 6)], [(3, 5), (2, 2)], [(1, 5), (0, 0)], [(4, 4), (0, 1)]], 0)
    r.apply(Move((1, 3), "R"))
    assert r.legal_moves() == [Move((3, 5), "R")]
    r.apply(Move((3, 5), "R"))
    assert (r.left_end, r.right_end) == (1, 5)
    assert r.legal_moves() == [Move((1, 5), "L"), Move((1, 5), "R")]   # iki uca da uyan taş
    r.apply(Move((1, 5), "L"))
    assert r.board == [(5, 1), (1, 3), (3, 5)] and (r.left_end, r.right_end) == (5, 5)
    # yönlendirme tutarlı
    assert all(a[1] == b[0] for a, b in zip(r.board, r.board[1:]))


def test_T04_equal_ends_no_duplicate_moves():
    r = mk([[(3, 3), (6, 6)], [(3, 5), (2, 2)], [(0, 0)], [(4, 4)]], 0)
    r.apply(Move((3, 3), "R"))
    assert r.legal_moves() == [Move((3, 5), "L")]


def test_T05_pass_only_when_no_move():
    r = mk([[(0, 0), (1, 2)], [(1, 1)], [(2, 2)], [(3, 3)]], 0)
    r.apply(Move((0, 0), "R"))
    assert r.legal_moves() == [PASS]
    r2 = mk([[(0, 0), (1, 2)], [(0, 1)], [(2, 2)], [(3, 3)]], 0)
    r2.apply(Move((0, 0), "R"))
    assert PASS not in r2.legal_moves()
    expect_raises(IllegalMove, lambda: r2.apply(PASS))
    expect_raises(IllegalMove, lambda: r2.apply(Move((3, 3), "R")))   # elinde olmayan/oynanamayan


def test_T06_pass_records_both_end_numbers():
    r = mk([[(0, 0), (1, 2)], [(1, 1)], [(2, 2)], [(3, 3)]], 0)
    r.apply(Move((0, 0), "R"))
    r.apply(PASS)
    e = r.events[-1]
    assert (e.kind, e.player, e.left_end, e.right_end) == ("pass", 1, 0, 0)
    assert missing_from_events(r.events)[1] == {0}
    # farklı uçlar: iki sayı da kaydedilir
    r = mk([[(0, 1), (6, 6)], [(2, 2)], [(3, 3)], [(4, 4)]], 0)
    r.apply(Move((0, 1), "R"))
    r.apply(PASS)
    assert missing_from_events(r.events)[1] == {0, 1}


def test_T07_T12_out_scores_only_opponents():
    r = mk([[(4, 4)], [(0, 0)], [(6, 6)], [(1, 2)]], 0)
    r.apply(Move((4, 4), "R"))
    res = r.result
    assert res.reason == "out" and res.finisher == 0 and res.winner_team == 0
    assert res.last_tile_player == 0
    # rakipler: p1 (0|0 tek taş = 10) + p3 (1|2 = 3); partner p2 (6|6) sayılmaz
    assert res.points == 13 and res.pot_add == 0


def test_T14_zero_zero_special_value():
    assert hand_value([(0, 0)]) == 10
    assert hand_value([(0, 0), (1, 1)]) == 2      # tek taş değil
    assert hand_value([(1, 0)]) == 1
    assert hand_value([]) == 0
    r = mk([[(4, 4)], [(0, 0), (1, 1)], [(6, 6)], [(1, 2)]], 0)
    r.apply(Move((4, 4), "R"))
    assert r.result.points == 2 + 3


def test_T08_T13_T17_blocked_lower_team_wins_and_gets_higher_total():
    r = mk([[(0, 0), (1, 2)], [(1, 1)], [(2, 2)], [(3, 3)]], 0)
    r.apply(Move((0, 0), "R"))
    for _ in range(4):
        assert not r.is_over
        r.apply(PASS)
    res = r.result
    assert res.reason == "blocked"
    assert res.team_totals == (3 + 4, 2 + 6)
    assert res.winner_team == 0 and res.points == 8 and res.pot_add == 0
    assert res.last_tile_player == 0 and res.finisher is None   # kapatan = son taşı koyan


def test_T13_blocked_team1_lower():
    r = mk([[(0, 0), (5, 6)], [(1, 1)], [(4, 4)], [(2, 2)]], 0)
    r.apply(Move((0, 0), "R"))
    for _ in range(4):
        r.apply(PASS)
    res = r.result
    assert res.team_totals == (11 + 8, 2 + 4)
    assert res.winner_team == 1 and res.points == 19


def test_T13_blocked_tie_goes_to_pot():
    r = mk([[(0, 0), (1, 2)], [(1, 1)], [(2, 2)], [(2, 3)]], 0)
    r.apply(Move((0, 0), "R"))
    for _ in range(4):
        r.apply(PASS)
    res = r.result
    assert res.team_totals == (7, 7)
    assert res.winner_team is None and res.points == 0 and res.pot_add == 14


def test_T17_three_passes_do_not_close():
    r = mk([[(0, 0), (1, 2)], [(1, 1)], [(2, 2)], [(3, 3)]], 0)
    r.apply(Move((0, 0), "R"))
    for _ in range(3):
        r.apply(PASS)
    assert not r.is_over and r.consecutive_passes == 3


def test_T18_free_first_tile_when_no_forced_opening():
    hands = deal_hands(5, 2)
    r = Round(hands, 3)
    moves = r.legal_moves()
    assert len(moves) == 7 and {m.tile for m in moves} == set(hands[3])
