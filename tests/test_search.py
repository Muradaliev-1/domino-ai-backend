"""Tez reposundan çatallandı (domino-research f82f9c9, A-11, 2026-11-29); artık uygulamanın kendi testi."""
"""Gizli bilgisiz arama: determinizasyon, PIMC, SO-ISMCTS. T-DZ*, T-L1 (arama), T-S1..T-S4 (uyarlanmış), T-P*"""
import random

from domino.agents import make_agent
from domino.arena import factory, paired_l1, play_round
from domino.belief import Belief
from domino.engine import Move, Observation, Round, deal_hands, team_of
from domino.info import Info
from domino.search import ISMCTSAgent, PIMCAgent, determinize
from tests.helpers import expect_raises
from tests.test_oracle import minimax, move_values

SEARCHERS = (PIMCAgent, ISMCTSAgent)


def random_states(n_games, seed, max_tiles=28):
    """Rastgele oyunlardan, sırası gelen oyuncunun birden çok yasal hamlesi olan durumlar."""
    rng = random.Random(seed)
    for g in range(n_games):
        r = Round(deal_hands(f"st{seed}", g), rng.randrange(4))
        while not r.is_over:
            if sum(r.hand_sizes()) <= max_tiles and len(r.legal_moves()) > 1:
                yield r
            r.apply(rng.choice(r.legal_moves()))


def determined_endgames(n, max_tiles, seed):
    """Gözlemi gizli elleri TEK biçimde belirleyen (belief.total() == 1) kapanışlar: tam bilgiye düşen durumlar.
    Bu durumlarda gizli bilgisiz arama, tam bilgili aramayla aynı problemi çözer ve minimax ile karşılaştırılabilir."""
    out, seen = [], set()
    for r in random_states(10 ** 6, seed, max_tiles):
        key = (r.initial_hands, len(r.events))
        if key in seen:
            continue
        seen.add(key)
        if Info(r.observation(r.current_player)).belief.total() == 1:
            vals = move_values(r)
            out.append((r.clone(), vals))
            if len(out) == n:
                return out


# ── T-DZ: determinizasyon ────────────────────────────────────

def test_TDZ1_determinization_consistent_with_observation():
    """Örneklenen tur: aynı gözlemi verir, el boyutları ve pas kanıtı tutar, 28 taş bir kez, aynı yasal hamleler."""
    rng = random.Random(3)
    n = 0
    for r in random_states(60, 1):
        p = r.current_player
        obs = r.observation(p)
        d = determinize(obs, rng)
        assert d.observation(p) == obs
        assert d.legal_moves() == r.legal_moves()
        assert d.hand_sizes() == r.hand_sizes()
        missing = Info(obs).exact.missing
        tiles = list(d.board)
        for q in range(4):
            tiles += list(d.hand(q))
            for t in d.hand(q):
                assert not (set(t) & missing[q]), (q, t, missing[q])
        assert len({tuple(sorted(t)) for t in tiles}) == 28 == len(tiles)
        assert d.initial_hands is not r.initial_hands and sum(len(h) for h in d.initial_hands) == 28
        assert d.last_tile_player == r.last_tile_player and d.starter == r.starter
        n += 1
    assert n > 500


def test_TDZ2_determinization_continues_like_real_round():
    """Determinize tur sonuna kadar oynanabilir ve sonuç tutarlı (motor invariantları bozulmuyor)."""
    rng = random.Random(4)
    for k, r in enumerate(random_states(30, 2)):
        if k % 7:
            continue
        d = determinize(r.observation(r.current_player), rng)
        while not d.is_over:
            d.apply(rng.choice(d.legal_moves()))
        assert sum(d.result.team_totals) >= 0 and len(d.board) + sum(d.hand_sizes()) == 28


def test_TDZ3_determinization_is_uniform_over_consistent_deals():
    """Küçük bir durumda örnek frekansları tekdüze (her tutarlı dağılım ~eşit sıklıkta)."""
    for r in random_states(200, 5, max_tiles=7):
        obs = r.observation(r.current_player)
        tot = Info(obs).belief.total()
        if 4 <= tot <= 12:
            break
    assert 4 <= tot <= 12
    rng = random.Random(0)
    counts = {}
    n = 400 * tot
    for _ in range(n):
        d = determinize(obs, rng)
        key = tuple(d.hand(q) for q in range(4))
        counts[key] = counts.get(key, 0) + 1
    assert len(counts) == tot
    for c in counts.values():
        assert abs(c - 400) < 5 * 20, counts           # binom: std ~ sqrt(400) = 20


def test_TDZ4_determinize_only_accepts_observation():
    r = Round(deal_hands(0, 1), 0)
    expect_raises(TypeError, lambda: determinize(r, random.Random(0)))


# ── T-L1: karar değişmezliği (arama ajanları) ────────────────

def test_TL1_search_agents_invariant_to_hidden_hands():
    """Aynı gözlem, farklı (tutarlı olmayabilir) gizli eller, aynı tohum: aynı hamle. Gerçek ellere erişim yok."""
    rng = random.Random(12)
    changed = 0
    for name in ("pimc@30", "ismcts@30"):
        for g in range(6):
            r = Round(deal_hands(300 + g, 1), rng.randrange(4))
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
                seed = f"{name}:{g}:{k}"
                m1 = make_agent(name, seed).act(r.observation(p), r.legal_moves())
                m2 = make_agent(name, seed).act(r2.observation(p), r2.legal_moves())
                assert m1 == m2
                r.apply(m1)
                k += 1
    assert changed > 100


def test_TL1b_search_agents_never_receive_round():
    """Ajan Round alırsa (sızıntı yolu) hata verir: Info/determinize yalnız Observation kabul eder."""
    r = Round(deal_hands(5, 1), 0)
    r.apply(r.legal_moves()[0])
    for cls in SEARCHERS:
        legal = r.legal_moves()
        if len(legal) > 1:
            expect_raises(TypeError, lambda: cls(0, iterations=10).act(r, legal))


# ── T-S3, T-S4 ───────────────────────────────────────────────

def test_TS3_search_single_legal_move_returns_immediately():
    r = Round(deal_hands(1, 1), 0)
    only = r.legal_moves()[:1]
    for cls in SEARCHERS:
        a = cls(0, iterations=500)
        assert a.act(r.observation(r.current_player), only) == only[0] and a.last_iterations == 0


def test_TS4_search_same_seed_same_move():
    states = [r.clone() for k, r in enumerate(random_states(20, 6)) if k % 9 == 0][:15]
    assert len(states) == 15
    diff = 0
    for cls in SEARCHERS:
        for r in states:
            o, legal = r.observation(r.current_player), r.legal_moves()
            m1 = cls("s", iterations=80).act(o, legal)
            m2 = cls("s", iterations=80).act(o, legal)
            assert m1 == m2
            diff += m1 != cls("t", iterations=3).act(o, legal)
    assert diff > 0                                     # tohum gerçekten kullanılıyor (test boş değil)


def test_TS5_search_uses_requested_iterations():
    r = next(iter(random_states(5, 7)))
    o, legal = r.observation(r.current_player), r.legal_moves()
    p = PIMCAgent(0, iterations=103, determinizations=10)
    p.act(o, legal)
    assert p.last_iterations == 103 and sum(v[0] for v in p.last_stats.values()) == 103
    i = ISMCTSAgent(0, iterations=77)
    i.act(o, legal)
    assert i.last_iterations == 77 == i.last_root.visits == sum(ch.visits for ch in i.last_root.children.values())


def test_TS6_ismcts_availability_counts():
    """Kullanılabilirlik sayımı: kökte tüm yasal hamleler her iterasyonda aday, k. oluşturulan çocuk N-k kez aday
    oldu. Her düğümde aday sayısı >= ziyaret; derinde (determinizasyona bağlı hamleler) kesin büyüktür de olur."""
    strict = wide = 0
    for k, r in enumerate(random_states(10, 8, max_tiles=20)):
        if k % 5:
            continue
        legal = r.legal_moves()
        a = ISMCTSAgent(k, iterations=120)
        a.act(r.observation(r.current_player), legal)
        root = a.last_root
        nxt = (r.current_player + 1) % 4
        for ch in root.children.values():                # her iterasyonda yeni determinizasyon: sonraki oyuncunun
            tiles = {m.tile for m in ch.children if not m.is_pass}   # denenen taşları tek elinden fazla
            wide += len(tiles) > r.hand_sizes()[nxt]
        assert [ch.avail for ch in root.children.values()] == [120 - i for i in range(len(legal))]
        stack = list(root.children.values())
        while stack:
            n = stack.pop()
            assert n.avail >= n.visits >= 1
            strict += n.avail > n.visits
            stack.extend(n.children.values())
    assert strict > 0 and wide > 0, (strict, wide)


def test_TS7_ismcts_ucb_uses_availability_not_parent_visits():
    """SO-ISMCTS UCB: değer/ziyaret + c·sqrt(ln(kullanılabilirlik)/ziyaret). Ebeveyn ziyareti kullanılmaz."""
    import math
    from domino.search import _ISNode
    a = ISMCTSAgent(0, iterations=10, c=0.7)
    parent = _ISNode(None, None, None)
    parent.visits = 1000
    ch = _ISNode(Move((1, 2), "L"), parent, 0)
    ch.visits, ch.value, ch.avail = 10, 6.0, 50
    assert abs(a._ucb(ch) - (0.6 + 0.7 * math.sqrt(math.log(50) / 10))) < 1e-12


# ── T-S2 / T-S1 (uyarlanmış): tam bilgiye düşen kapanışlarda minimax ─────────

DETERMINED = None


def _determined():
    global DETERMINED
    if DETERMINED is None:
        DETERMINED = determined_endgames(30, 8, 11)
    return DETERMINED


def test_TS2_search_finds_minimax_move_when_observation_determines_hands():
    states = _determined()
    nontrivial = sum(len(set(v.values())) > 1 for _, v in states)
    assert len(states) == 30 and nontrivial >= 8, nontrivial
    for cls in SEARCHERS:
        for k, (r, vals) in enumerate(states):
            m = cls(f"t{k}", iterations=3000).act(r.observation(r.current_player), r.legal_moves())
            assert vals[m] == max(vals.values()), (cls.name, k, vals, m)


def test_TS1_search_ismcts_tree_values_from_movers_perspective():
    """Tam bilgiye düşen durumda ISMCTS ağacı oracle UCT ile aynı: kökün en iyi çocuğunun ortalama ödülü, minimax
    değerine karşılık gelen ödüle yakın olmalı (değer sırası gelen takım açısından). Ters perspektif bunu bozar."""
    from domino.oracle import MAX_POINTS
    for k, (r, vals) in enumerate(_determined()):
        if len(set(vals.values())) == 1:
            continue
        a = ISMCTSAgent(f"v{k}", iterations=3000)
        a.act(r.observation(r.current_player), r.legal_moves())
        for ch in a.last_root.children.values():
            assert ch.team == team_of(r.current_player)
        best = max(a.last_root.children.values(), key=lambda ch: ch.visits)
        assert best.value / best.visits > 0.5 + max(vals.values()) / (2 * MAX_POINTS) - 0.08, (k, vals)


# ── T-P: güç ve arayüz ───────────────────────────────────────

def test_TP1_make_agent_search_names():
    a = make_agent("pimc@37", 1)
    assert isinstance(a, PIMCAgent) and a.iterations == 37
    b = make_agent("ismcts@41", 1)
    assert isinstance(b, ISMCTSAgent) and b.iterations == 41
    assert make_agent("pimc", 0).iterations == 200 == make_agent("ismcts", 0).iterations
    assert make_agent("ismcts", 0).c == 0.7 == make_agent("pimc@10", 0).c          # D-23 varsayılanı
    cr = make_agent("ismcts-rand@50:c=0.5", 0)
    assert isinstance(cr, ISMCTSAgent) and cr.c == 0.5 and cr.iterations == 50 and cr.model == "rand"
    assert make_agent("pimc:c=1.0", 0).c == 1.0
    expect_raises(ValueError, lambda: make_agent("greedy:c=0.5", 0))
    for x in (a, b):
        assert not getattr(x, "is_oracle", False)
    expect_raises(ValueError, lambda: PIMCAgent(0, mode="x"))
    expect_raises(ValueError, lambda: ISMCTSAgent(0, mode="x"))


def test_TP2_search_agents_play_full_rounds_legally():
    for name in ("pimc@20", "ismcts@20"):
        for g in range(3):
            r = Round(deal_hands(g, 9), g)
            play_round(r, [make_agent(name, f"{g}:{s}") for s in range(4)])
            assert r.is_over


def test_TP3_search_agents_beat_greedy():
    for name in ("pimc@100", "ismcts@100"):
        res = paired_l1(factory(name), factory("greedy"), 40, seed=21)
        assert res.diff.mean > 0 and res.win.mean > 0.5, (name, res.diff, res.win)
