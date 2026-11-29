"""Tez reposundan çatallandı (domino-research f82f9c9, A-11, 2026-11-29); artık uygulamanın kendi testi."""
"""Oracle MCTS (tam bilgili, bilinçli istisna) ve hızlı clone. T-S1..T-S4, T-O*, T-C1"""
import copy
import random

from domino.agents import GreedyAgent, make_agent
from domino.arena import factory, paired_l1, play_round
from domino.engine import Round, deal_hands, team_of
from domino.oracle import MAX_POINTS, OracleMCTS, reward, team_diff
from tests.helpers import expect_raises


def endgames(n, max_tiles, seed):
    """Rastgele oyunları, ellerde toplam <= max_tiles taş kalana kadar oynar; bitmemiş durumları verir."""
    rng = random.Random(seed)
    g = 0
    out = []
    while len(out) < n:
        r = Round(deal_hands(f"eg{seed}", g), rng.randrange(4))
        g += 1
        while not r.is_over and sum(r.hand_sizes()) > max_tiles:
            r.apply(rng.choice(r.legal_moves()))
        if not r.is_over and len(r.legal_moves()) > 1:
            out.append(r)
    return out


def minimax(r: Round) -> int:
    """BAĞIMSIZ tam arama: sırası gelen oyuncu kendi takımının puan farkını maksimize eder. Değer: takım 0 açısından."""
    if r.is_over:
        return team_diff(r.result, 0)
    vals = []
    for m in r.legal_moves():
        c = r.clone()
        c.apply(m)
        vals.append(minimax(c))
    return max(vals) if team_of(r.current_player) == 0 else min(vals)


def move_values(r: Round):
    """Her kök hamlesinin minimax değeri, sırası gelen takım açısından."""
    sign = 1 if team_of(r.current_player) == 0 else -1
    out = {}
    for m in r.legal_moves():
        c = r.clone()
        c.apply(m)
        out[m] = sign * minimax(c)
    return out


# ── T-C1: hızlı clone ────────────────────────────────────────

def test_TC1_fast_clone_equivalent_and_independent():
    rng = random.Random(9)
    for g in range(40):
        r = Round(deal_hands(g, 2), g % 4)
        while not r.is_over:
            c, d = r.clone(), r.deepclone()
            assert c.__dict__.keys() == d.__dict__.keys()
            for k in d.__dict__:
                assert getattr(c, k) == getattr(d, k), k
            m = rng.choice(r.legal_moves())
            c.apply(m)                                    # kopyada oyna: asıl değişmemeli
            assert r.hand_sizes() == d.hand_sizes() and r.board == d.board and r.events == d.events
            assert r.current_player == d.current_player and r.result == d.result
            r.apply(m)


# ── ödül ─────────────────────────────────────────────────────

def test_TO1_reward_from_team_perspective():
    from tests.helpers import res, tie
    assert MAX_POINTS == 168
    assert reward(res(0, 20), 0, "win") == 1.0 and reward(res(0, 20), 1, "win") == 0.0
    assert reward(tie(30), 0, "win") == 0.5 == reward(tie(30), 1, "points")
    assert reward(res(1, 42), 1, "points") == 0.5 + 42 / 336
    assert reward(res(1, 42), 0, "points") == 0.5 - 42 / 336
    assert reward(res(0, 10), 0, "points") > reward(res(0, 5), 0, "points")
    expect_raises(ValueError, lambda: OracleMCTS(0, mode="x"))


# ── T-S3, T-S4 ───────────────────────────────────────────────

def test_TS3_single_legal_move_returns_immediately():
    a = OracleMCTS(0, iterations=500)
    r = Round(deal_hands(1, 1), 0)
    r2 = r.clone()
    only = r.legal_moves()[:1]
    assert a.act_oracle(r2, only) == only[0] and a.last_iterations == 0


def test_TS4_same_seed_same_move():
    for r in endgames(15, 12, 4):
        m1 = OracleMCTS("s", iterations=150).act_oracle(r.clone(), r.legal_moves())
        m2 = OracleMCTS("s", iterations=150).act_oracle(r.clone(), r.legal_moves())
        assert m1 == m2


# ── T-S2 / T-S1: minimax'e karşı ─────────────────────────────

def test_TS2_oracle_finds_minimax_optimal_move_in_endgames():
    n_nontrivial = 0
    for k, r in enumerate(endgames(40, 7, 1)):
        vals = move_values(r)
        if len(set(vals.values())) > 1:
            n_nontrivial += 1
        m = OracleMCTS(f"t{k}", iterations=1500).act_oracle(r.clone(), r.legal_moves())
        assert vals[m] == max(vals.values()), (k, vals, m)
    assert n_nontrivial >= 10                              # test boş değil: hamle seçimi gerçekten önemli


def test_TS1_opponents_play_for_their_own_team():
    """Dört koltukta da oracle: oyun sonucu, başlangıcın minimax değerine eşit olmalı (her takım kendi lehine oynar).
    Notlar (2026-11-20 ölçüm): 7 taşlık kapanışlarda B-02 mutantı burada sapma üretmedi, onu T-S2 yakalar; 8 taşta
    40 durumun 4'ünde sapar. Doğru oracle 1500-4000 iterasyonda 40 durumun 2'sinde sapıyordu: değerleri çok yakın
    iki hamlede (-16 / -18) UCT'nin rollout ortalaması minimax'tan ayrılır (hata değil, UCT'nin bilinen yanlılığı);
    10000 iterasyonda sapma 0."""
    checked = 0
    for k, r in enumerate(endgames(40, 8, 3)):
        target = minimax(r)
        g = r.clone()
        seats = [OracleMCTS(f"p{k}:{s}", iterations=10000) for s in range(4)]
        play_round(g, seats)
        assert team_diff(g.result, 0) == target, (k, target, g.result)
        checked += 1
    assert checked == 40


# ── arena entegrasyonu ve etiket ─────────────────────────────

def test_TO2_oracle_never_plays_from_observation():
    a = OracleMCTS(0)
    r = Round(deal_hands(0, 1), 0)
    expect_raises(TypeError, lambda: a.act(r.observation(0), r.legal_moves()))
    assert a.is_oracle and not getattr(GreedyAgent(), "is_oracle", False)


def test_TO3_arena_gives_oracle_a_copy_not_the_live_round():
    class Vandal:
        is_oracle = True

        def act_oracle(self, rnd, legal, match=None):
            mv = legal[0]
            for h in rnd._hands:                      # kopyayı boz
                h.clear()
            rnd.board.clear()
            return mv
    r = Round(deal_hands(3, 1), 0)
    play_round(r, [Vandal(), GreedyAgent(), Vandal(), GreedyAgent()])
    assert r.is_over and len(r.board) + sum(r.hand_sizes()) == 28


def test_TO4_make_agent_oracle_names():
    a = make_agent("oracle@37", 1)
    assert isinstance(a, OracleMCTS) and a.iterations == 37
    assert make_agent("oracle", 1).iterations == 200


def test_TO5_oracle_beats_greedy():
    res = paired_l1(factory("oracle@60"), factory("greedy"), 25, seed=5)
    assert res.diff.mean > 0 and res.win.mean > 0.5, (res.diff, res.win)
