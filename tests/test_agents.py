"""Tez reposundan çatallandı (domino-research f82f9c9, A-11, 2026-11-29); artık uygulamanın kendi testi."""
"""Baseline ajanlar ve değerlendirme düzeneği. T-A*, T-L1, T-E1..T-E5"""
import random

from domino.agents import GreedyAgent, RandomAgent, make_agent
from domino.arena import (factory, l1_deal, paired_l1, paired_l2, play_match, play_round, seat_agents,
                          stat)
from domino.engine import PASS, IllegalMove, Move, Observation, Round, deal_hands
from tests.helpers import expect_raises


# ── ajanlar ──────────────────────────────────────────────────

def test_TA1_greedy_plays_highest_pip():
    legal = [Move((1, 2), "L"), Move((5, 6), "R"), Move((3, 3), "L"), Move((4, 6), "L")]
    assert GreedyAgent().act(None, legal) == Move((5, 6), "R")
    # eşit pip (2|6 ve 3|5 = 8, 4|4 = 8): deterministik, sıralamaya göre en büyük taş
    legal = [Move((2, 6), "L"), Move((4, 4), "R"), Move((3, 5), "L")]
    assert GreedyAgent().act(None, legal) == Move((4, 4), "R")
    assert GreedyAgent().act(None, [PASS]) == PASS


def test_TA2_greedy_max_pip_in_real_games():
    rng = random.Random(5)
    for g in range(40):
        r = Round(deal_hands(g, 1), rng.randrange(4))
        while not r.is_over:
            legal = r.legal_moves()
            mv = GreedyAgent().act(r.observation(r.current_player), legal)
            assert mv in legal
            if not mv.is_pass:
                assert sum(mv.tile) == max(sum(m.tile) for m in legal)
            r.apply(mv)


def test_TA3_random_agent_legal_and_reproducible():
    def run(seed):
        r = Round(deal_hands(7, 1), 0)
        agents = [RandomAgent(f"{seed}:{s}") for s in range(4)]
        play_round(r, agents)
        return [(e.player, e.kind, e.tile, e.side) for e in r.events]

    assert run(1) == run(1)
    assert run(1) != run(2)
    # tekdüze: yasal hamlelerin hepsi seçilebiliyor
    legal = [Move((0, i), "L") for i in range(5)]
    a = RandomAgent(0)
    assert {a.act(None, legal) for _ in range(300)} == set(legal)


def test_TA4_make_agent_rejects_unknown():
    expect_raises(ValueError, lambda: make_agent("uzman", 0))


# ── arena ────────────────────────────────────────────────────

class Spy:
    """Arenanın ajana ne verdiğini kaydeder; rastgele oynar."""
    def __init__(self, seat, log):
        self.seat, self.log, self.rng = seat, log, random.Random(seat)

    def act(self, obs, legal, match=None):
        self.log.append((self.seat, obs, list(legal), match))
        return self.rng.choice(legal)


def test_TA5_arena_gives_only_own_observation():
    for g in range(30):
        log = []
        r = Round(deal_hands(g, 1), g % 4)
        ref = r.clone()
        play_round(r, [Spy(s, log) for s in range(4)], {"score": (0, 0)})
        assert len(log) == len(r.events)
        for (seat, obs, legal, match), ev in zip(log, r.events):
            assert type(obs) is Observation
            assert obs.player == seat == obs.current_player == ev.player
            assert obs == ref.observation(seat)        # aynı noktadaki gerçek gözlem
            assert legal == ref.legal_moves()
            assert match == {"score": (0, 0)}
            ref.apply(Move(ev.tile, ev.side) if ev.kind == "play" else PASS)


def test_TA6_arena_rejects_illegal_agent_move():
    class Cheater:
        def act(self, obs, legal, match=None):
            return Move((6, 6), "L") if Move((6, 6), "L") not in legal else PASS
    r = l1_deal(0, 0)
    expect_raises(IllegalMove, lambda: play_round(r, [Cheater()] * 4))


def test_TA6b_arena_rejects_mirror_move_not_in_legal_list():
    """Motor eşit uçlarda ayna 'R' hamlesini kayıtlar için kabul eder (D-18), ama ajanlara yalnız kanonik 'L'
    sunulur. Arena, listede olmayan bu hamleyi reddetmeli (motorun kontrolüne bırakmamalı)."""
    class Mirror:
        def __init__(self, seed):
            self.rng = random.Random(seed)

        def act(self, obs, legal, match=None):
            for m in legal:
                if not m.is_pass and obs.left_end == obs.right_end >= 0 and m.side == "L":
                    return Move(m.tile, "R")
            return self.rng.choice(legal)
    caught = 0
    for g in range(40):
        r = l1_deal("mir", g)
        try:
            play_round(r, [Mirror(f"{g}:{s}") for s in range(4)])
        except IllegalMove:
            caught += 1
    assert caught >= 10, caught


def test_TA7_seat_agents_team_assignment():
    made = []

    def fa(seed):
        made.append(("A", seed))
        return GreedyAgent()

    def fb(seed):
        made.append(("B", seed))
        return GreedyAgent()

    seat_agents(fa, fb, 0, "x")
    assert [k for k, _ in made] == ["A", "B", "A", "B"]
    made.clear()
    seat_agents(fa, fb, 1, "x")
    assert [k for k, _ in made] == ["B", "A", "B", "A"]
    assert len({s for _, s in made}) == 4                 # her koltuk kendi tohumu


def test_TA8_mixed_team_seating():
    """Karışık takım 'X+Y' (E-04x): takımın ilk koltuğuna X, ikincisine Y; yer değiştirmede de aynı."""
    made = []

    def mk(tag):
        def f(seed):
            made.append((tag, seed))
            return GreedyAgent()
        return f

    seat_agents((mk("X"), mk("Y")), mk("B"), 0, "x")
    assert [k for k, _ in made] == ["X", "B", "Y", "B"]
    made.clear()
    seat_agents((mk("X"), mk("Y")), mk("B"), 1, "x")
    assert [k for k, _ in made] == ["B", "X", "B", "Y"]
    made.clear()
    seat_agents(mk("A"), (mk("P"), mk("Q")), 0, "x")
    assert [k for k, _ in made] == ["A", "P", "A", "Q"]
    fx = factory("random+greedy")
    assert isinstance(fx, tuple) and isinstance(fx[0]("s"), RandomAgent) and isinstance(fx[1]("s"), GreedyAgent)
    # 'greedy+greedy' tam açgözlü takımla birebir aynı sonucu verir (aynı tohumlar)
    r1 = paired_l1(factory("greedy+greedy"), factory("random"), 30, seed="ta8")
    r2 = paired_l1(factory("greedy"), factory("random"), 30, seed="ta8")
    assert r1.games == r2.games
    # 'random+greedy' karışık takım, tam rastgele ve tam açgözlü takımlardan farklı oynar
    r3 = paired_l1(factory("random+greedy"), factory("random"), 30, seed="ta8")
    r4 = paired_l1(factory("greedy+random"), factory("random"), 30, seed="ta8")
    assert r3.games != r2.games and r3.games != r4.games


# ── T-L1: karar değişmezliği ─────────────────────────────────

def test_TL1_agent_decision_invariant_to_hidden_hands():
    """Gözlemle uyumlu farklı gizli dağılımlarda (aynı tohumla) ajan aynı hamleyi seçer."""
    rng = random.Random(11)
    changed = 0
    for name in ("random", "greedy"):
        for g in range(40):
            r = Round(deal_hands(100 + g, 1), rng.randrange(4))
            k = 0
            while not r.is_over:
                p = r.current_player
                r2 = r.clone()
                others = [q for q in range(4) if q != p]
                pool = [t for q in others for t in r2._hands[q]]
                rng.shuffle(pool)
                i = 0
                for q in others:
                    s = len(r2._hands[q])
                    r2._hands[q] = set(pool[i:i + s])
                    i += s
                changed += any(r2.hand(q) != r.hand(q) for q in others)
                seed = f"{g}:{k}"
                m1 = make_agent(name, seed).act(r.observation(p), r.legal_moves())
                m2 = make_agent(name, seed).act(r2.observation(p), r2.legal_moves())
                assert m1 == m2
                r.apply(m1)
                k += 1
    assert changed > 500


# ── T-E: eşleştirme ve istatistik ────────────────────────────

def test_TE3_paired_same_deal_seats_swapped():
    res = paired_l1(factory("random"), factory("greedy"), 20, seed=3)
    assert len(res.games) == 40
    for i in range(20):
        g = [x for x in res.games if x[0] == i]
        assert [x[1] for x in g] == [0, 1]                # A önce takım 0, sonra takım 1
    # aynı dağıtım ve başlayan: l1_deal deterministik
    a, b = l1_deal(3, 4), l1_deal(3, 4)
    assert a.initial_hands == b.initial_hands and a.starter == b.starter
    assert l1_deal(3, 4).initial_hands != l1_deal(3, 5).initial_hands


def test_TE3b_paired_deterministic_mirror_is_exact_zero():
    """Deterministik ve özdeş ajanlar: takım değişince sonuç tam ters, her çift 0. Eşleştirmenin kanıtı."""
    res = paired_l1(factory("greedy"), factory("greedy"), 50, seed=1)
    for i in range(50):
        (_, _, d0, w0), (_, _, d1, w1) = [x for x in res.games if x[0] == i]
        assert d0 == -d1 and w0 + w1 == 1.0
    assert res.diff.mean == 0 and res.win.mean == 0.5
    assert any(x[2] != 0 for x in res.games)              # test boş değil


def test_TE1_TE4_self_play_near_half():
    res = paired_l1(factory("random"), factory("random"), 400, seed=2)
    lo, hi = res.win.ci95
    assert lo - 0.02 <= 0.5 <= hi + 0.02, res.win
    lo, hi = res.diff.ci95
    assert lo - 1 <= 0 <= hi + 1, res.diff


def test_TE2_greedy_beats_random():
    res = paired_l1(factory("greedy"), factory("random"), 400, seed=4)
    assert res.diff.ci95[0] > 0, res.diff
    assert res.win.ci95[0] > 0.5, res.win
    rev = paired_l1(factory("random"), factory("greedy"), 400, seed=4)
    assert rev.diff.ci95[1] < 0, rev.diff               # yön simetrik


def test_TE5_stat_known_values():
    s = stat([2, 4, 4, 4, 5, 5, 7, 9])
    assert s.n == 8 and s.mean == 5
    # örneklem varyansı 32/7, se = sqrt(32/7/8)
    assert abs(s.se - (32 / 7 / 8) ** 0.5) < 1e-12
    lo, hi = s.ci95
    assert abs((hi - lo) - 2 * 1.96 * s.se) < 1e-12
    assert stat([3, 3, 3]).se == 0
    expect_raises(ValueError, lambda: stat([]))


def test_TE6_l2_matches_finish_and_pair():
    m = play_match("x", [GreedyAgent()] * 4)
    assert m.winner in (0, 1) and max(m.score) >= 101
    res = paired_l2(factory("greedy"), factory("random"), 6, seed=0)
    assert len(res.games) == 12 and [g[1] for g in res.games[:2]] == [0, 1]
    assert res.unfinished == 0
    mirror = paired_l2(factory("greedy"), factory("greedy"), 6, seed=0)
    assert mirror.win.mean == 0.5 and mirror.win.se == 0


def test_TE7_match_passes_public_match_state():
    log = []
    m = play_match("y", [Spy(s, log) for s in range(4)])
    states = [x[3] for x in log]
    assert all(isinstance(s, dict) and "score" in s and "pending" in s for s in states)
    assert states[-1]["round_no"] == m.round_no
    assert len({s["round_no"] for s in states}) == m.round_no > 1


def test_TE8_parallel_equals_serial_exactly():
    """Çok süreçli koşu (arena.paired_parallel, evaluate --workers) tek süreçliyle BİREBİR aynı: her oyunun
    sonucu, sırası ve istatistikler. Rastgele ve arama ajanları (kendi rng'leri) dahil; birden çok parça."""
    from domino.arena import chunks, paired_parallel
    assert chunks(10, 3) == [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7), (7, 8), (8, 9), (9, 10)]
    for n, w in [(7, 2), (100, 3), (1, 5), (37, 20)]:
        cs = chunks(n, w)
        assert cs[0][0] == 0 and cs[-1][1] == n and all(a[1] == b[0] for a, b in zip(cs, cs[1:]))
    for a, b, n, seed in [("random", "greedy", 24, 7), ("pimc@12", "ismcts@12", 6, "p")]:
        ser = paired_l1(factory(a), factory(b), n, seed=seed)
        par = paired_parallel("L1", a, b, n, seed=seed, workers=3)
        assert par.games == ser.games, (a, b)
        assert (par.diff, par.win) == (ser.diff, ser.win)
        assert paired_parallel("L1", a, b, n, seed=seed, workers=1).games == ser.games
    ser = paired_l2(factory("random"), factory("greedy"), 4, seed=2)
    par = paired_parallel("L2", "random", "greedy", 4, seed=2, workers=2)
    assert par.games == ser.games and par.win == ser.win and par.unfinished == ser.unfinished
