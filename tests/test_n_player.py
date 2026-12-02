"""Takımsız 101 (F-08): 3 kişilik bazarlı ve 4 kişilik herkes kendine. Kurallar: docs/04 - Oyun Kuralları.md.

T-N1  Dağıtım: kişi başı 7, kalan bazar (3 kişide 7, 4 kişide 0); deterministik; taşlar ayrık.
T-N2  Tek-tek çekiş: oynanabilir taş gelene kadar birer çeker; son 1 taş çekilmez.
T-N3  Cüt-cüt çekiş: 2'şer çeker; son 2 taş çekilmez (3 taş kalınca da çekilmez).
T-N4  Bitirme: bitirene bütün rakiplerin el toplamı; bazar sayılmaz; R-12 (tek 0|0 = 10).
T-N5  Kapanma: en düşük el kazanır, ötekilerin toplamını alır; en düşük eşitse bütün eller havuza, kazanan yok.
T-N6  Maç: havuz herkesin bekleyenine; kazanan alır, kaybedenlerin bekleyeni silinir; 13 eşiği; 101'e ilk ulaşan.
T-N7  Açılış: ilk tur çift merdiveni (1|1 ...) zorunlu; kilit açılınca son taşı koyan serbest açar (R-14, R-19).
T-N8  Değişmezler (rastgele maçlar, 3 ve 4 kişi, iki çekiş modu): taş korunumu, oynanabilirken çekiş yok, kapanma
      yalnız n art arda pasla, çekiş sonrası bazar en az `draw` taş (başta azsa hiç çekiş yok), gözlem yalnız kendi eli.
T-N9  clone bağımsız; 2 ve 4 kişilik sınıflar ayrı (RoundN Round2'nin alt sınıfı ama 4 kişilik Round değişmedi).
"""
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from domino.engine import (ALL_TILES, PASS, IllegalMove, MatchN, Move, RoundN, RoundResult,  # noqa: E402
                           deal_hands_n, hand_value, norm)

SIXES = [t for t in ALL_TILES if 6 in t]
NON6 = [t for t in ALL_TILES if 6 not in t]


def _draw_setup(bone):
    """3 kişi: P0 (6|6) ile açar, P1'de hiç 6 yok, P2'de dört 6'lı; bazar sırası `bone`."""
    rest6 = [t for t in SIXES if t != (6, 6) and t not in bone]
    rest = [t for t in NON6 if t not in bone]
    p0 = [(6, 6)] + rest[:6]
    p1 = rest[6:13]
    p2 = rest6 + rest[13:13 + 7 - len(rest6)]
    assert len(p0) == len(p1) == len(p2) == 7
    assert sorted(p0 + p1 + p2 + list(bone)) == sorted(ALL_TILES)
    return [p0, p1, p2]


def test_N1_deal():
    for n, bone_n in ((3, 7), (4, 0)):
        hands, bone = deal_hands_n("s", 1, n)
        assert len(hands) == n and all(len(h) == 7 for h in hands) and len(bone) == bone_n
        assert sorted([t for h in hands for t in h] + bone) == sorted(ALL_TILES)
        assert deal_hands_n("s", 1, n) == (hands, bone)
        assert deal_hands_n("s", 2, n) != (hands, bone)


def test_N2_single_draw_until_playable_and_reserve():
    n6 = [t for t in NON6]
    bone = [n6[-1], n6[-2], (5, 6), n6[-3], n6[-4], n6[-5], (4, 6)]
    r = RoundN(_draw_setup(bone), bone, 0, draw=1)
    r.apply(Move((6, 6), "R"))
    assert [e.kind for e in r.events].count("draw") == 3          # n, n, 5|6: birer
    assert (5, 6) in r.hand(1) and len(r.hand(1)) == 10 and len(r.boneyard) == 4
    assert r.current_player == 1 and Move((5, 6), "L") in r.legal_moves()
    # son taş çekilmez: tek 6'lı bazarın sonunda
    bone = [n6[-1], n6[-2], n6[-3], n6[-4], n6[-5], n6[-6], (4, 6)]
    r = RoundN(_draw_setup(bone), bone, 0, draw=1)
    r.apply(Move((6, 6), "R"))
    assert r.boneyard == [(4, 6)] and len(r.hand(1)) == 13 and r.legal_moves() == [PASS]


def test_N3_double_draw_and_reserve():
    n6 = [t for t in NON6]
    bone = [n6[-1], n6[-2], (5, 6), n6[-3], n6[-4], n6[-5], (4, 6)]
    r = RoundN(_draw_setup(bone), bone, 0, draw=2)
    r.apply(Move((6, 6), "R"))
    assert [e.kind for e in r.events].count("draw") == 2           # [n, n], [5|6, n]
    assert (5, 6) in r.hand(1) and len(r.hand(1)) == 11 and len(r.boneyard) == 3
    bone = [n6[-1], n6[-2], n6[-3], n6[-4], n6[-5], n6[-6], (4, 6)]
    r = RoundN(_draw_setup(bone), bone, 0, draw=2)
    r.apply(Move((6, 6), "R"))
    assert len(r.boneyard) == 3 and len(r.hand(1)) == 11 and r.legal_moves() == [PASS]   # 3 kalınca çekmez


def test_N4_out_scoring_counts_all_opponents_not_boneyard():
    rng = random.Random(4)
    seen = 0
    for s in range(400):
        n = 3 + s % 2
        hands, bone = deal_hands_n(s, 1, n)
        r = RoundN(hands, bone, 0, draw=1 + s % 2)
        while not r.is_over:
            r.apply(rng.choice(r.legal_moves()))
        res = r.result
        v = [hand_value(r.hand(i)) for i in range(n)]
        assert res.team_totals == tuple(v)
        if res.reason == "out":
            seen += 1
            assert res.winner_team == res.finisher and v[res.finisher] == 0
            assert res.points == sum(v) and res.pot_add == 0
    assert seen > 100
    # R-12: tek kalan 0|0 = 10
    r = RoundN(deal_hands_n(1, 1, 3)[0], deal_hands_n(1, 1, 3)[1], 0)
    r._hands = [{(2, 3)}, {(0, 0)}, {(1, 1), (0, 1)}]
    r._finish("out", finisher=0)
    assert r.result.points == 10 + 3 and r.result.team_totals == (5, 10, 3)


def test_N5_blocked_lowest_wins_tie_goes_to_pot():
    hands, bone = deal_hands_n(1, 1, 4)
    r = RoundN(hands, bone, 0)
    r._hands = [{(2, 3)}, {(1, 1)}, {(4, 5)}, {(0, 6)}]           # 5, 2, 9, 6
    r._finish("blocked", None)
    assert r.result.winner_team == 1 and r.result.points == 5 + 9 + 6 and r.result.pot_add == 0
    r._hands = [{(1, 1)}, {(0, 2)}, {(4, 5)}, {(0, 6)}]           # 2, 2, 9, 6: en düşük eşit
    r._finish("blocked", None)
    assert r.result.winner_team is None and r.result.points == 0 and r.result.pot_add == 2 + 2 + 9 + 6
    r._hands = [{(1, 1)}, {(4, 5)}, {(0, 2)}]                     # 3 kişi: 2, 9, 2
    r.n = 3
    r._finish("blocked", None)
    assert r.result.winner_team is None and r.result.pot_add == 13


def _res(w, pts, pot=0, last=0, n=3):
    return RoundResult("out" if pot == 0 else "blocked", w, pts, pot, tuple([0] * n), last, w)


def test_N6_match_scoring():
    m = MatchN("t", 3)
    m.apply_result(_res(None, 0, pot=20, last=2))                 # eşitlik: herkes 20 bekler
    assert m.pending == [20, 20, 20] and m.score == [0, 0, 0] and m.next_start() == 2
    m.apply_result(_res(1, 8))                                    # 13 altı: 20 + 8 bekler, ötekiler silinir
    assert m.pending == [0, 28, 0] and m.score == [0, 0, 0] and not any(m.unlocked)
    m.apply_result(_res(1, 15))                                   # eşik geçti: bekleyen + tur yazılır
    assert m.score == [0, 43, 0] and m.pending == [0, 0, 0] and m.unlocked == [False, True, False]
    m.apply_result(_res(2, 5))                                    # P2 kilidi kapalı: bekler
    assert m.score == [0, 43, 0] and m.pending == [0, 0, 5]
    m.apply_result(_res(1, 3))                                    # kilidi açık: doğrudan yazılır
    assert m.score == [0, 46, 0] and m.pending == [0, 0, 0]
    m.apply_result(_res(1, 60))
    assert m.winner == 1 and m.score[1] == 106
    m4 = MatchN("t", 4)
    for _ in range(4):
        m4.apply_result(_res(3, 30, n=4))
    assert m4.winner == 3 and m4.score == [0, 0, 0, 120]


def test_N7_opening_ladder_and_restart():
    for n in (3, 4):
        m = MatchN("o", n)
        r = m.new_round()
        assert r.forced_opening is not None and r.legal_moves() == [Move(r.forced_opening, "R")]
        assert r.forced_opening in r.hand(r.starter)
        if n == 4:
            assert r.forced_opening == (1, 1)                    # bazar yok: 1|1 hep elde (R-04)
        m.apply_result(_res(None, 0, pot=10, last=1, n=n))         # eşitlik, kilit kapalı: sonraki son taşı koyan
        r = m.new_round()
        assert r.forced_opening is None and r.starter == 1
        m.apply_result(_res(2, 8, last=2, n=n))                   # bekleyenle bitti, kilit kapalı: R-19 merdiven
        r = m.new_round()
        assert r.forced_opening is not None
        m.apply_result(_res(0, 20, last=0, n=n))                  # kilit açıldı: son taşı koyan, serbest
        r = m.new_round()
        assert r.forced_opening is None and r.starter == 0 and len(r.legal_moves()) == 7
    # 3 kişide çift yoksa yeniden dağıtım. Yedi çiftin hepsinin bazarda olması ~1/C(28,7) ≈ 8e-7: ilk denemeyi zorla
    import domino.engine as eng
    real = eng.deal_hands_n
    doubles = [(i, i) for i in range(7)]
    others = [t for t in ALL_TILES if t not in doubles]

    def fake(seed, rn, n, attempt=0):
        if attempt == 0:
            return [others[0:7], others[7:14], others[14:21]], doubles
        return real(seed, rn, n, attempt)
    eng.deal_hands_n = fake
    try:
        m = MatchN("redeal", 3)
        r = m.new_round()
        assert m.last_redeals >= 1 and r.forced_opening is not None
        assert r.initial_hands == tuple(tuple(h) for h in real("redeal", 1, 3, m.last_redeals)[0])
    finally:
        eng.deal_hands_n = real


def test_N8_invariants_random_matches():
    rng = random.Random(8)
    for s in range(300):
        n = 3 + s % 2
        d = 1 + (s // 2) % 2
        m = MatchN(f"inv{s}", n, d)
        while m.winner is None and m.round_no < 60:
            r = m.new_round()
            start_bone = len(r.boneyard)
            while not r.is_over:
                p = r.current_player
                legal = r.legal_moves()
                if r.board and legal != [PASS] and any(e.kind == "draw" for e in r.events[-1:]):
                    assert r.events[-1].player == p              # çekiş yalnız sırası gelene
                if legal == [PASS]:
                    assert len(r.boneyard) < 2 * d or start_bone < 2 * d   # çekebilecekken pas yok
                assert len(r.boneyard) >= min(d, start_bone)
                obs = r.observation(p)
                assert obs.hand == r.hand(p) and obs.boneyard_size == len(r.boneyard)
                assert len(obs.hand_sizes) == n
                before = sum(len(h) for h in r._hands) + len(r.board) + len(r.boneyard)
                mv = rng.choice(legal)
                r.apply(mv)
                assert sum(len(h) for h in r._hands) + len(r.board) + len(r.boneyard) == before == 28
            ev = r.events
            if r.result.reason == "blocked":
                assert all(e.kind == "pass" for e in ev[-n:]) and ev[-n - 1].kind != "pass"
            if n == 4:
                assert not any(e.kind == "draw" for e in ev)
            m.apply_result(r.result)
        assert m.winner is not None and m.score[m.winner] >= 101


def test_N9_clone_and_bad_input():
    hands, bone = deal_hands_n(9, 1, 3)
    r = RoundN(hands, bone, 0)
    r.apply(r.legal_moves()[0])
    c = r.clone()
    c.apply(c.legal_moves()[0])
    assert len(r.board) == 1 and len(c.board) == 2 and r.boneyard is not c.boneyard
    for bad in (lambda: RoundN(hands[:2], bone, 0), lambda: RoundN(hands, bone, 0, draw=3),
                lambda: RoundN(hands, bone, 5), lambda: RoundN(hands, bone + [bone[0]], 0),
                lambda: MatchN(1, 2), lambda: MatchN(1, 3, draw=0)):
        try:
            bad()
        except ValueError:
            continue
        raise AssertionError("geçersiz girdi kabul edildi")
    try:
        RoundN(hands, bone, 0).apply(Move((9, 9), "R"))
    except IllegalMove:
        pass
    else:
        raise AssertionError("yasadışı hamle kabul edildi")
    assert norm((3, 1)) == (1, 3)
