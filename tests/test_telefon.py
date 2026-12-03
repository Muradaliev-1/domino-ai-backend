"""Telefon (365) motoru (F-07). Kurallar: docs/04 - Oyun Kuralları.md, Telefon.

T-T1  Tahta: açılış puanı (yalnız 5|5 = 10, 5|0 = 5); kol ucundaki çift iki kez; ilk çift çatal (sonradan gelse de);
      çatal iki yanı kapanınca U/D açılır, boş kol 0; sonraki çiftler açılmaz.
T-T2  Oynayış puanı: toplam 5'in katıysa oynayanın tarafına (takımlıda takıma), değilse 0.
T-T3  Bazar: tek-tek / cüt-cüt, son 1 / 2 taş çekilmez; dağıtım 2 kişide 14, 3'te 7, 4'te 0 bazar.
T-T4  Tur sonu: bitirene rakiplerin eli (takımlıda yalnız rakip takım) 5'e yukarı; kapanmada düşük el; eşitlikte
      bütün eller havuza (5'e yukarı), sonraki turu kazanan alır.
T-T5  Maç: 365'e tur sonunda bakılır; tek taraf geçtiyse kazanır; birden çok geçtiyse ek tur, sonra en yüksek;
      dominant (< eşik → 2, = eşik → 1); 35 nokaut açıkken maç hemen biter (1), kapalıyken yalnız puan.
T-T6  Açılış: ilk tur çift merdiveni zorunlu; sonra son taşı koyan serbest (eşitlikten sonra da, R-19 yok).
T-T7  Değişmezler (rastgele maçlar, 2/3/4 kişi, takımlı/takımsız, iki çekiş): tek oynayış ≤ 35 ve 5'in katı,
      taş korunumu, kapanma yalnız n art arda pasla, gözlemde yalnız kendi eli.
T-T8  Bot: en çok puanlı yasal hamle (eşitlikte büyük taş); yalnız gözlemi kullanır.
"""
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from domino.engine import ALL_TILES, PASS, IllegalMove, Move  # noqa: E402
from domino.telefon import (KNOCKOUT, MultiMove, TelBoard, TelefonGreedy, TelefonMatch, TelefonRound, TelResult,  # noqa: E402
                            deal_telefon, opening_points, round_up5, tel_hand_value)


def board(*moves):
    b = TelBoard()
    for t, s in moves:
        b.place(Move(t, s))
    return b


def test_T1_board_spinner_and_ends():
    assert [opening_points(t) for t in ((5, 5), (0, 5), (5, 0), (2, 3), (4, 6), (0, 0), (1, 4))] == [10, 5, 5, 0, 0, 0, 0]
    assert board(((2, 3), "R")).ends_sum() == 0                     # 5'in katı ama açılış: puansız
    b = board(((6, 6), "R"))
    assert b.spin is None and not b.spinner_open and b.open_sides() == ("L", "R")
    b.place(Move((3, 6), "L"))                                      # 3 | 6-6 : çift kol ucunda iki kez
    assert b.ends_sum() == 3 + 12 and not b.spinner_open and b.spin is None
    b.place(Move((4, 6), "R"))                                      # iki yan kapandı: telefon, 4 yön
    assert b.spinner_open and b.spin == 1 and b.open_sides() == ("L", "R", "U", "D") and b.end("U") == 6
    assert b.ends_sum() == 3 + 4                                    # boş U/D kolu 0
    b.place(Move((6, 1), "U"))
    assert b.ends_sum() == 3 + 4 + 1 and b.up == [(6, 1)]
    b.place(Move((1, 1), "U"))                                      # kol ucunda çift: iki kez
    assert b.ends_sum() == 3 + 4 + 2 and b.spin == 1
    # açılış çift değil, çift sonradan gelir: iki yanı kapanınca telefon olur
    b = board(((2, 3), "R"), ((3, 3), "R"))
    assert b.spin is None and b.ends_sum() == 2 + 6
    b.place(Move((2, 2), "L"))                                      # ikinci çift, o da yalnız bir yanı kapalı
    assert b.spin is None and b.ends_sum() == 4 + 6
    b.place(Move((3, 5), "R"))
    assert b.spinner_open and b.spin == 2 and b.end("U") == 3
    # kullanıcının gördüğü hata (2026-12-03): masaya ilk gelen 1|1 ama iki yanı ilk kapanan 6|6: telefon 6|6
    b = board(((1, 1), "R"), ((1, 6), "R"), ((6, 6), "R"))
    assert b.spin is None
    b.place(Move((6, 3), "R"))                                      # 6|6 iki yanı kapandı (1|1'in solu açık)
    assert b.spin == 2 and b.line[b.spin] == (6, 6) and b.end("U") == 6
    b.place(Move((4, 1), "L"))                                      # 1|1 de kapandı ama telefon değişmez
    assert b.spin == 3 and b.line[b.spin] == (6, 6) and b.open_sides() == ("L", "R", "U", "D")
    b2 = board(((1, 2), "R"), ((2, 2), "R"), ((2, 4), "R"))          # 1|2 - 2|2 - 2|4: iki yanı kapalı
    assert b2.spinner_open and b2.spin == 1 and b2.ends_sum() == 1 + 4
    b3 = board(((2, 2), "R"), ((2, 4), "R"))
    assert not b3.spinner_open and b3.spin is None and b3.ends_sum() == 4 + 4    # sol uç çift: 2+2
    b3.place(Move((4, 4), "R"))
    assert b3.spin is None and b3.ends_sum() == 4 + 8
    b3.place(Move((5, 2), "L"))                                     # 2|2 iki yanı kapandı: telefon
    assert b3.spin == 1 and b3.ends_sum() == 5 + 8
    b3.place(Move((4, 0), "R"))                                     # 4|4 da kapandı: açılmaz
    assert b3.spin == 1 and b3.line[1] == (2, 2)
    # sola eklemede uçtaki tek çift (masada yalnız o) bir yanı kapanır, telefon olmaz
    b4 = board(((5, 5), "R"), ((5, 1), "L"))
    assert b4.spin is None and not b4.spinner_open


def _round(hands, bone=(), starter=0, **kw):
    return TelefonRound(hands, list(bone), starter, **kw)


def _rest(used):
    return [t for t in ALL_TILES if t not in used]


def test_T2_play_points_to_side():
    # 4 kişi takımlı: P0 5|5 açar (10), P1 5|0 sağa (5 + 0... uçlar 5 ve 0 → 5), P2 0|5 → 5+5=10
    hands = [[(5, 5), (0, 1), (1, 2), (2, 2), (3, 3), (3, 4), (4, 4)],
             [(0, 5), (0, 0), (1, 1), (1, 3), (2, 3), (2, 4), (6, 6)],
             [(0, 2), (0, 3), (0, 4), (1, 4), (1, 5), (1, 6), (2, 5)],
             [(0, 6), (2, 6), (3, 5), (3, 6), (4, 5), (4, 6), (5, 6)]]
    r = _round(hands, teams=True)
    r.apply(Move((5, 5), "R"))
    assert r.plays == [(0, 10)] and r.side_points == [10, 0]
    r.apply(Move((0, 5), "R"))                                      # 5|5 solda çatal: 10 + 0 = 10
    assert r.plays[-1] == (1, 10) and r.side_points == [10, 10]
    r.apply(Move((0, 2), "R"))                                      # 10 + 2 = 12: puan yok
    assert r.side_points == [10, 10] and len(r.plays) == 2
    r.apply(Move((2, 6), "R"))                                      # 10 + 6 = 16: yok
    r.apply(Move((6, 6), "L")) if Move((6, 6), "L") in r.legal_moves() else None
    # takımsız 3 kişi: puan oyuncuya
    h3 = [[(5, 5), (1, 2), (1, 3), (1, 4), (1, 6), (2, 3), (2, 4)], [(0, 5), (0, 1), (0, 2), (0, 3), (0, 4), (0, 6), (1, 1)],
          [(2, 2), (3, 3), (4, 4), (6, 6), (2, 5), (3, 5), (4, 5)]]
    r3 = _round(h3, _rest(sum(h3, [])), teams=False)
    r3.apply(Move((5, 5), "R"))
    r3.apply(Move((0, 5), "L"))
    assert r3.side_points == [10, 10, 0]


def test_T3_draw_reserve_and_deal():
    for n, bn in ((2, 14), (3, 7), (4, 0)):
        hands, bone = deal_telefon("s", 1, n)
        assert len(bone) == bn and all(len(h) == 7 for h in hands)
        assert sorted(sum(hands, []) + bone) == sorted(ALL_TILES)
    sixes = [t for t in ALL_TILES if 6 in t]
    non6 = [t for t in ALL_TILES if 6 not in t]
    p0 = [(6, 6)] + non6[:6]
    p1 = non6[6:13]
    rest = [t for t in ALL_TILES if t not in p0 + p1]
    bone_order = [t for t in rest if 6 not in t] + [t for t in rest if 6 in t and t != (6, 6)]
    for draw, got_bone in ((1, 1), (2, 2)):
        r = _round([p0, p1], bone_order, draw=draw)
        r.apply(Move((6, 6), "R"))
        # P1'de 6 yok: önce 6'sız taşları çeker; 6'lı gelince durur. Son draw kadar taş çekilmez.
        assert any(6 in t for t in r.hand(1)) or len(r.boneyard) == got_bone
        assert len(r.boneyard) >= draw
        assert all(e.player == 1 for e in r.events if e.kind == "draw")
    r = _round([p0, p1], [t for t in bone_order if 6 not in t][:3] + [(5, 6)], draw=2)  # 4 taş: 1 çekiş, 2 kalır
    r.apply(Move((6, 6), "R"))
    assert len(r.boneyard) == 2 and r.legal_moves() == [PASS]


def test_T4_round_end_scoring():
    assert [round_up5(x) for x in (0, 1, 12, 15, 16)] == [0, 5, 15, 15, 20]
    hands, bone = deal_telefon(1, 1, 4)
    r = TelefonRound(hands, bone, 0, teams=True)
    r._hands = [set(), {(1, 2)}, {(6, 6)}, {(0, 4)}]                # P0 bitirdi; partner P2'nin 12'si sayılmaz
    r._finish("out", 0)
    assert r.result.winner == 0 and r.result.points == round_up5(3 + 4) == 10
    r._hands = [{(1, 1)}, {(1, 2)}, {(0, 1)}, {(0, 4)}]              # takımlar 3 ve 7: A kazanır, 7 → 10
    r._finish("blocked", None)
    assert r.result.winner == 0 and r.result.points == 10
    r._hands = [{(1, 1)}, {(1, 2)}, {(1, 2)}, {(0, 1)}]              # 4 ve 4: eşitlik, 8 → havuza 10
    r._hands[2] = {(0, 2)}
    r._finish("blocked", None)
    assert r.result.winner is None and r.result.pot_add == 10
    h3, b3 = deal_telefon(2, 1, 3)
    r3 = TelefonRound(h3, b3, 0)
    r3._hands = [{(1, 2)}, set(), {(4, 6)}]
    r3._finish("out", 1)
    assert r3.result.winner == 1 and r3.result.points == 15        # 3 + 10 = 13 → 15
    assert tel_hand_value([(0, 0)]) == 10                          # tek kalan 0|0 = 10 (kullanıcı, 2026-12-03)
    assert tel_hand_value([(0, 0), (1, 2)]) == 3                   # yanında taş varsa 0


def _res(reason, w, pts=0, pot=0, sp=(0, 0), last=0):
    return TelResult(reason, w, pts, pot, (0,) * len(sp), tuple(sp), last, None)


def test_T5_match_target_extra_round_dominant_knockout():
    m = TelefonMatch("t", 4, teams=True)
    m.apply_result(_res("blocked", None, pot=20, sp=(100, 50)))
    assert m.score == [100, 50] and m.pot == 20 and m.winner is None
    m.apply_result(_res("out", 1, pts=30, sp=(0, 0)))              # havuz kazanana
    assert m.score == [100, 100] and m.pot == 0
    m.apply_result(_res("out", 0, pts=10, sp=(250, 0)))            # 360: tur sonunda 365 yok
    assert m.winner is None and m.score == [360, 100]
    m.apply_result(_res("out", 0, pts=5, sp=(0, 124)))             # 365 ve 224 < 225 → 2
    assert m.winner == 0 and m.series_points == 2
    m = TelefonMatch("t", 4, teams=True)
    m.score = [300, 225]
    m.apply_result(_res("out", 0, pts=65))
    assert m.winner == 0 and m.series_points == 1                  # tam 225: 1
    m = TelefonMatch("t", 4, teams=True)
    m.score = [360, 350]
    m.apply_result(_res("out", 0, pts=5, sp=(0, 20)))              # ikisi de geçti: ek tur
    assert m.winner is None and m.extra_round and m.score == [365, 370]
    m.apply_result(_res("blocked", None, pot=10))                  # ek turdan sonra en yüksek kazanır
    assert m.winner == 1
    m = TelefonMatch("t", 3, teams=False)
    m.score = [360, 362, 0]
    m.apply_result(_res("out", 0, pts=5, sp=(0, 3, 0)))            # 365, 365 eşit: ek tur
    assert m.extra_round and m.winner is None
    m.apply_result(_res("out", 2, pts=5, sp=(0, 0, 0)))            # hâlâ eşit: bir tur daha
    assert m.winner is None
    m.apply_result(_res("out", 1, pts=5, sp=(0, 0, 0)))
    assert m.winner == 1
    m = TelefonMatch("t", 2, teams=False)
    m.apply_result(_res("knockout", 1, sp=(10, 35)))
    assert m.winner == 1 and m.series_points == 1
    # 35'lik oynayış: 6-6 (12) + 5-5 (10) + 4-4 (8) + D kolu 2 → 2|5 ile 5 = 35
    for knock in (True, False):
        hands, bone = deal_telefon(5, 1, 2)
        r = TelefonRound(hands, bone, 0, knockout=knock)
        r.board = TelBoard(line=[(6, 6), (6, 0), (0, 0), (0, 5), (5, 5)], up=[(0, 4), (4, 4)], down=[(0, 2)], spin=2)
        r._hands = [{(2, 5), (1, 1)}, {(1, 3)}]
        assert r.board.ends_sum() == 32
        r.apply(Move((2, 5), "D"))
        assert r.plays == [(0, KNOCKOUT)]
        if knock:
            assert r.result.reason == "knockout" and r.result.winner == 0
            mk = TelefonMatch("k", 2, teams=False)
            mk.apply_result(r.result)
            assert mk.winner == 0 and mk.series_points == 1 and mk.score[0] == 35
        else:
            assert not r.is_over and r.side_points == [35, 0]       # yalnız puan, tur sürer
    # takımlıda P3'ün puanı takım 1'e (P1 ile aynı)
    h4, b4 = deal_telefon(6, 1, 4)
    r = TelefonRound(h4, b4, 3, teams=True, knockout=False)
    assert [r.side_of(p) for p in range(4)] == [0, 1, 0, 1]
    r.board = TelBoard(line=[(6, 6), (6, 0), (0, 0), (0, 5), (5, 5)], up=[(0, 4), (4, 4)], down=[(0, 2)], spin=2)
    r._hands[3] = {(2, 5), (1, 1)}
    r.apply(Move((2, 5), "D"))
    assert r.side_points == [0, 35]


def test_T6_opening_then_last_tile_player():
    for n, teams in ((2, False), (3, False), (4, True), (4, False)):
        m = TelefonMatch("o", n, teams=teams)
        r = m.new_round()
        assert r.forced_opening is not None and r.legal_moves() == [Move(r.forced_opening, "R")]
        m.apply_result(_res("blocked", None, pot=10, sp=(0,) * m.nsides, last=1))
        r = m.new_round()
        assert r.forced_opening is None and r.starter == 1 and len(r.legal_moves()) == 7
        m.apply_result(_res("out", 0, pts=5, sp=(0,) * m.nsides, last=n - 1))
        r = m.new_round()
        assert r.forced_opening is None and r.starter == n - 1


def test_T7_invariants_random():
    rng = random.Random(7)
    for s in range(240):
        n = [2, 3, 4, 4][s % 4]
        teams = s % 4 == 3
        m = TelefonMatch(f"i{s}", n, teams=teams, draw=1 + (s // 4) % 2, knockout=s % 2 == 0)
        while m.winner is None and m.round_no < 300:
            r = m.new_round()
            while not r.is_over:
                p = r.current_player
                o = r.observation(p)
                assert o.hand == r.hand(p) and len(o.hand_sizes) == n and o.boneyard_size == len(r.boneyard)
                before = len(r.plays)
                r.apply(rng.choice(r.legal_moves()))
                if len(r.plays) > before:
                    pts = r.plays[-1][1]
                    assert 0 < pts <= KNOCKOUT and pts % 5 == 0
                assert sum(len(h) for h in r._hands) + len(r.board.tiles()) + len(r.boneyard) == 28
            if r.result.reason == "blocked":
                assert all(e.kind == "pass" for e in r.events[-n:])
            assert sum(r.result.side_points) == sum(x for _, x in r.plays)
            m.apply_result(r.result)
        assert m.winner is not None and m.series_points in (1, 2)


def test_T9_play_doubles_together():
    # kullanıcının örneği (2026-12-03): uçlar 4 ve 1; 1|1 sağa + 4|4 sola: 8 + 2 = 10 (tek tek 9 ve 6, puansız)
    b = TelBoard(line=[(4, 3), (3, 6), (6, 0), (0, 5), (5, 6), (6, 1)])
    hand = [(1, 1), (1, 2), (2, 5), (4, 4), (4, 5), (6, 6)]
    assert b.points_after(Move((1, 1), "R")) == 0 and b.points_after(Move((4, 4), "L")) == 0
    mm = b.multi_moves_for(hand)
    assert mm == [MultiMove((Move((4, 4), "L"), Move((1, 1), "R")))] and b.points_after(mm[0]) == 10
    # puan yazdırmıyorsa birlikte atılamaz; çift olmayan taş birlikte atılamaz
    b2 = TelBoard(line=[(4, 3), (3, 2)])
    assert b2.multi_moves_for([(2, 2), (4, 4)]) == []                 # 8 + 4 = 12: puansız, birlikte atılamaz
    
    r = _round([[(1, 1), (4, 4), (2, 3)], [(0, 6), (2, 5), (3, 5)]], starter=0)
    r.board = TelBoard(line=[(4, 3), (3, 6), (6, 0), (0, 5), (5, 6), (6, 1)])
    legal = r.legal_moves()
    multi = [m for m in legal if isinstance(m, MultiMove)]
    assert len(multi) == 1 and Move((1, 1), "R") in legal and Move((4, 4), "L") in legal
    r.apply(multi[0])
    assert r.plays == [(0, 10)] and r.side_points == [10, 0] and r.hand(0) == ((2, 3),)
    assert [e.tile for e in r.events] == [(4, 4), (1, 1)] and r.joined == {0} and r.current_player == 1
    assert r.board.line[0] == (4, 4) and r.board.line[-1] == (1, 1)
    try:
        r.apply(MultiMove((Move((0, 6), "L"), Move((2, 5), "R"))))
    except IllegalMove:
        pass
    else:
        raise AssertionError("çift olmayan birlikte atma kabul edildi")
    # telefon açık, kollar boş (0 sayılır): 2|2 sola + 3|3 sağa = 4 + 6 = 10
    b3 = TelBoard(line=[(2, 6), (6, 6), (6, 3)], spin=1)
    assert [b3.points_after(x) for x in b3.multi_moves_for([(2, 2), (3, 3), (6, 1)])] == [10]
    b4 = TelBoard(line=[(2, 6), (6, 6), (6, 3)], up=[(6, 4)], down=[(6, 5)], spin=1)
    mm4 = b4.multi_moves_for([(2, 2), (3, 3), (4, 4), (5, 5)])
    sums = {tuple(x.tile for x in m.parts): b4.points_after(m) for m in mm4}
    # uçlar L=2, R=3, U=4, D=5: yalnız toplamı 5'in katı olanlar (2|2+4|4 = 20, 2|2+4|4+5|5 = 25)
    assert sums == {((2, 2), (4, 4)): 4 + 3 + 8 + 5, ((2, 2), (4, 4), (5, 5)): 4 + 3 + 8 + 10}
    # bot birlikte atmayı puana göre seçer
    best = TelefonGreedy().act(type("O", (), {"board": b})(), b.moves_for(hand) + mm)
    assert best == mm[0]
    # tek taş 15 yazarken (5|6 aşağı: 2+3+4+6) birlikte atma 25 yazar (2|2, 4|4, 5|5): bot 25'i seçer
    hand4 = [(2, 2), (4, 4), (5, 5), (5, 6)]
    legal4 = b4.moves_for(hand4) + b4.multi_moves_for(hand4)
    assert b4.points_after(Move((5, 6), "D")) == 15
    best4 = TelefonGreedy().act(type("O", (), {"board": b4})(), legal4)
    assert isinstance(best4, MultiMove) and b4.points_after(best4) == 25


def test_T8_greedy_bot_and_bad_input():
    b = board(((6, 6), "R"), ((3, 6), "L"))                         # 3 | 6-6 (12): 15 şimdi
    obs_hand = [(2, 6), (5, 6), (3, 4)]                            # 2|6 → 5 puan; en büyük taş 5|6 puansız
    legal = b.moves_for(obs_hand)
    pts = {m: b.points_after(m) for m in legal}
    best = TelefonGreedy().act(type("O", (), {"board": b})(), legal)
    assert pts[best] == max(pts.values()) == 5 and best.tile == (2, 6)
    assert b.points_after(Move((2, 6), "R")) == 3 + 2 and b.points_after(Move((0, 3), "L")) == 0          # 0 + 12 = 12: puan yok
    hands, bone = deal_telefon(3, 1, 3)
    for bad in (lambda: TelefonRound(hands, bone, 0, teams=True), lambda: TelefonRound(hands, bone, 0, draw=3),
                lambda: TelefonMatch(1, 5), lambda: TelefonMatch(1, 3, teams=True)):
        try:
            bad()
        except ValueError:
            continue
        raise AssertionError("geçersiz girdi kabul edildi")
    r = TelefonRound(hands, bone, 0)
    try:
        r.apply(Move((9, 9), "R"))
    except IllegalMove:
        pass
    else:
        raise AssertionError
