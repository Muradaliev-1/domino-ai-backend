"""Tez reposundan çatallandı (domino-research f82f9c9, A-11, 2026-11-29); artık uygulamanın kendi testi."""
"""Maç kuralları: T-15, T-16, T-19..T-25"""
import random

from domino.engine import OPENING_TILE, Match, deal_hands
from domino.sim import play_match_random
from tests.helpers import res, tie


def test_T16_match_ends_at_101_or_more():
    m = Match(1)
    m.score, m.unlocked = [90, 0], [True, False]
    m.apply_result(res(0, 10))
    assert m.winner is None and m.score[0] == 100
    m.apply_result(res(0, 1))
    assert m.winner == 0
    m = Match(1)
    m.score, m.unlocked = [99, 0], [True, False]
    m.apply_result(res(0, 20))
    assert m.winner == 0 and m.score[0] == 119


def test_T21_first_score_needs_threshold_in_single_round():
    m = Match(1)
    m.apply_result(res(0, 12))
    assert m.score == [0, 0] and m.pending == [12, 0] and m.unlocked == [False, False]
    m = Match(1)
    m.apply_result(res(0, 13))
    assert m.score == [13, 0] and m.unlocked[0] and m.pending == [0, 0]
    m.apply_result(res(0, 2))                  # eşik açıldıktan sonra küçük puan direkt yazılır
    assert m.score[0] == 15


def test_T21_threshold_is_per_team_midgame():
    m = Match(1)
    m.score, m.unlocked = [56, 0], [True, False]
    m.apply_result(res(1, 5))
    assert m.score == [56, 0] and m.pending == [0, 5]
    m.apply_result(res(1, 14))
    assert m.score == [56, 5 + 14] and m.unlocked[1] and m.pending == [0, 0]


def test_T22_pending_accumulates_even_past_13():
    m = Match(1)
    m.apply_result(res(0, 8))
    m.apply_result(res(0, 9))                  # Q-16: tek tur 9 < 13, toplam 17 olsa da bekler
    assert m.pending == [17, 0] and m.score == [0, 0] and not m.unlocked[0]
    m.apply_result(res(0, 3))
    assert m.pending[0] == 20


def test_T22_q17_example_8_plus_3_waits_as_11():
    m = Match(1)
    m.apply_result(res(0, 8))
    m.apply_result(res(0, 3))
    assert m.pending == [11, 0] and m.score == [0, 0]


def test_T22_pending_vanishes_when_team_loses_round():
    m = Match(1)
    m.apply_result(res(0, 8))
    m.apply_result(res(1, 5))
    assert m.pending == [0, 5]


def test_T22_pending_released_with_big_round():
    m = Match(1)
    m.apply_result(res(0, 8))
    m.apply_result(res(0, 14))
    assert m.score == [22, 0] and m.pending == [0, 0] and m.unlocked[0]


def test_T24_pending_never_ends_match():
    m = Match(1)
    for _ in range(12):
        m.apply_result(res(0, 12))
    assert m.pending[0] == 144 and m.score == [0, 0] and m.winner is None


def test_T20_tie_gives_pending_to_both_teams():
    m = Match(1)
    m.apply_result(res(0, 8))                  # A takımı 8 bekletiyor
    m.apply_result(tie(14))
    assert m.pending == [8 + 14, 14]           # Q-21: A'da kendi + eşitlik, B'de yalnız eşitlik


def test_T20_ties_accumulate():
    m = Match(1)
    m.apply_result(tie(14))
    m.apply_result(tie(6))
    assert m.pending == [20, 20] and m.score == [0, 0]


def test_T20_q18_example_tie14_then_5_stays_pending_19():
    m = Match(1)
    m.apply_result(tie(14))
    m.apply_result(res(0, 5))                  # takımın önceki puanı yok, 5 < 13
    assert m.score == [0, 0] and m.pending == [19, 0] and not m.unlocked[0]


def test_T20_tie_then_unlocked_winner_gets_share_directly():
    m = Match(1)
    m.score, m.unlocked = [30, 10], [True, True]
    m.apply_result(tie(14))
    m.apply_result(tie(6))
    m.apply_result(res(1, 7))
    assert m.score == [30, 10 + 20 + 7] and m.pending == [0, 0]   # kaybeden payı yok olur


def test_T20_tie_then_locked_winner_with_big_round_unlocks():
    m = Match(1)
    m.apply_result(res(0, 8))
    m.apply_result(tie(14))                    # A: 22, B: 14
    m.apply_result(res(0, 13))                 # tur puanı tek başına >= 13
    assert m.score == [8 + 14 + 13, 0] and m.pending == [0, 0] and m.unlocked[0]


def test_T20_threshold_applies_only_to_team_that_has_not_unlocked():
    m = Match(1)
    m.score, m.unlocked = [50, 0], [True, False]
    m.apply_result(tie(14))
    m.apply_result(res(1, 4))                  # B kilitli: 4 < 13 -> 14 + 4 = 18 bekler
    assert m.pending == [0, 18] and m.score == [50, 0]
    m.apply_result(tie(10))                    # B: 28, A: 10
    m.apply_result(res(0, 3))                  # A kilidi açık: doğrudan yazılır, B'nin bekleyeni yok olur
    assert m.score == [50 + 10 + 3, 0] and m.pending == [0, 0]


def test_T22_tie_keeps_pending():
    m = Match(1)
    m.apply_result(res(0, 8))
    m.apply_result(tie(10))
    assert m.pending[0] == 18                  # kendi 8 korunur, eşitlik payı eklenir


def test_T15_T23_next_starter_rules():
    m = Match(7)
    m.new_round()
    m.apply_result(res(0, 12, last=2))         # maç başı, bekleyen puan -> 1|1 yeniden başlama
    r2 = m.new_round()
    assert r2.forced_opening == OPENING_TILE and OPENING_TILE in r2.hand(r2.starter)
    m.apply_result(res(0, 15, last=3))         # puan yazıldı -> son taşı koyan başlar, serbest
    r3 = m.new_round()
    assert r3.starter == 3 and r3.forced_opening is None and len(r3.legal_moves()) == 7


def test_T23_midmatch_pending_last_tile_player_starts():
    m = Match(7)
    m.score, m.unlocked = [56, 0], [True, False]
    m.apply_result(res(1, 5, last=1))          # sıfırdaki takım 5 aldı, bekliyor
    r = m.new_round()
    assert r.starter == 1 and r.forced_opening is None


def test_T15_tie_starter_is_last_tile_player():
    m = Match(7)
    m.apply_result(tie(14, last=2))
    r = m.new_round()
    assert r.starter == 2 and r.forced_opening is None


def test_T19_deals_deterministic_by_seed_and_round():
    assert deal_hands(1, 1) == deal_hands(1, 1)
    assert deal_hands(1, 1) != deal_hands(1, 2)
    assert deal_hands(1, 1) != deal_hands(2, 1)


def test_T25_public_state_has_no_hands():
    s = Match(3).public_state()
    assert set(s) == {"score", "pending", "unlocked", "round_no", "target"}


def test_T26_random_matches_terminate_with_valid_scores():
    rng = random.Random(0)
    lengths = []
    for seed in range(150):
        m = play_match_random(seed, rng)
        assert m.winner is not None, f"maç bitmedi (seed={seed})"
        assert m.score[m.winner] >= 101 and m.score[1 - m.winner] < 101
        assert min(m.score) >= 0 and min(m.pending) >= 0
        lengths.append(m.round_no)
    assert sum(lengths) / len(lengths) > 1
