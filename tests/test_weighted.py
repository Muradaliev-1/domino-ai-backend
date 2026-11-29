"""Tez reposundan çatallandı (domino-research f82f9c9, A-11, 2026-11-29); artık uygulamanın kendi testi."""
"""K3/Bayes ağırlıklı determinizasyon (RQ3, D-25). T-W1..T-W7.

Doğruluk testleri belief.py ve search.py'den BAĞIMSIZ bir kaba kuvvet referansına dayanır: diğer üç elin el
boyutuna uyan TÜM atamaları sayılır, her biri için başlangıç elleri kurulup tur motorla (Round) baştan oynatılır;
olabilirlik = Π(pas: yasal hamle yoksa 1, yoksa 0) · Π(diğer oyuncunun hamlesi: π(hamle | o andaki yasal hamleler)).
"""
import itertools
import math
import random

from domino.agents import make_agent
from domino.arena import factory, paired_l1
from domino.engine import ALL_TILES, PASS, Move, Round, deal_hands, norm
from domino.info import Info
from domino.search import (PIP_TAU, ISMCTSAgent, PIMCAgent, WeightedDeterminizer, deal_loglik,
                           determinize, move_logprob)
from tests.helpers import expect_raises
from tests.test_search import random_states

MODELS = ("rand", "pip")


# ── bağımsız kaba kuvvet referansı ───────────────────────────

def ref_logprob(model, legal, move):
    if model == "rand":
        return -math.log(len(legal))
    xs = [(m.tile[0] + m.tile[1]) / PIP_TAU for m in legal]
    z = sum(math.exp(x) for x in xs)
    return (move.tile[0] + move.tile[1]) / PIP_TAU - math.log(z)


def ref_loglik(obs, deal, model):
    """Başlangıç ellerini kur, turu motorla baştan oynat. Tutarsız (yasal hamlesi varken pas) ise None."""
    me = obs.player
    played = {q: [] for q in range(4)}
    for e in obs.events:
        if e.kind == "play":
            played[e.player].append(norm(e.tile))
    hands = []
    for q in range(4):
        cur = list(obs.hand) if q == me else list(deal[q])
        hands.append(sorted(set(cur) | set(played[q])))
    r = Round(hands, obs.events[0].player)
    ll = 0.0
    for e in obs.events:
        legal = r.legal_moves()
        if e.kind == "pass":
            if legal != [PASS]:
                return None
            r.apply(PASS)
            continue
        mv = Move(norm(e.tile), e.side)
        if e.player != me and r.board:
            canon = Move(mv.tile, "L") if r.left_end == r.right_end else mv
            ll += ref_logprob(model, legal, canon)
        r.apply(mv)
    return ll


def all_deals(obs):
    """El boyutlarına uyan tüm atamalar (pas kısıtı UYGULANMADAN: tutarlılığı replay belirler)."""
    me = obs.player
    seen = set(norm(t) for t in obs.board) | set(obs.hand)
    unseen = sorted(set(ALL_TILES) - seen)
    others = [(me + i) % 4 for i in (1, 2, 3)]
    a, b, _ = (obs.hand_sizes[q] for q in others)
    for ha in itertools.combinations(unseen, a):
        rest = [t for t in unseen if t not in ha]
        for hb in itertools.combinations(rest, b):
            hc = [t for t in rest if t not in hb]
            yield {others[0]: frozenset(ha), others[1]: frozenset(hb), others[2]: frozenset(hc)}


def exact_posterior(obs, model):
    out = {}
    for d in all_deals(obs):
        ll = ref_loglik(obs, d, model)
        if ll is not None:
            out[_key(d)] = (d, ll)
    mx = max(ll for _, ll in out.values())
    z = sum(math.exp(ll - mx) for _, ll in out.values())
    return {k: (d, ll, math.exp(ll - mx) / z) for k, (d, ll) in out.items()}


def _key(deal):
    return tuple(sorted((q, tuple(sorted(h))) for q, h in deal.items()))


def small_states(n, seed, max_unseen=9, min_other_plays=3):
    """Gizli taş sayısı küçük, diğer oyuncuların (açılış dışı) en az birkaç hamlesi olan durumlar."""
    out = []
    for r in random_states(400, seed, max_tiles=max_unseen + 7):
        o = r.observation(r.current_player)
        hidden = sum(o.hand_sizes) - len(o.hand)
        plays = sum(1 for e in o.events if e.kind == "play" and e.player != o.player and e.left_end >= 0)
        if 3 <= hidden <= max_unseen and plays >= min_other_plays:
            out.append(o)
            if len(out) == n:
                break
    return out


def tv(p, q):
    keys = set(p) | set(q)
    return 0.5 * sum(abs(p.get(k, 0.0) - q.get(k, 0.0)) for k in keys)


# ── T-W1: olabilirlik kaba kuvvetle birebir ──────────────────

def test_TW1_deal_loglik_matches_brute_force_replay():
    """Her tutarlı atama için deal_loglik = motorla baştan oynatılarak hesaplanan log-olabilirlik (iki model).
    Ayrıca tutarlı atama sayısı K2 sayımına (belief.total) eşit: pas kanıtı = sert kısıt."""
    states = small_states(25, 31)
    assert len(states) == 25
    nonconst = 0
    for o in states:
        tot = Info(o).belief.total()
        for model in MODELS:
            post = exact_posterior(o, model)
            assert len(post) == tot, (len(post), tot)
            lls = set()
            for d, ll, _ in post.values():
                got = deal_loglik(o, d, model)
                assert abs(got - ll) < 1e-9, (model, got, ll)
                lls.add(round(ll, 9))
            nonconst += len(lls) > 1
    assert nonconst >= 10, nonconst                      # ağırlıklar gerçekten ayırt ediyor (test boş değil)


# ── T-W2: SIR dağılımı = posterior ───────────────────────────

def test_TW2_weighted_sampler_matches_exact_posterior():
    """Küçük kapanışlarda ağırlıklı örnekleyicinin çektiği ellerin dağılımı, kaba kuvvet posterioruna yakın
    (TV < 0.04); tekdüze örnekleyici ise posteriordan belirgin uzak (test ayırt edici)."""
    checked = 0
    for o in small_states(40, 32, max_unseen=7):
        for model in MODELS:
            post = exact_posterior(o, model)
            pp = {k: p for k, (_, _, p) in post.items()}
            uni = {k: 1 / len(pp) for k in pp}
            if not (2 <= len(pp) <= 40) or tv(pp, uni) < 0.15:
                continue
            rng = random.Random(f"w2:{checked}")
            wd = WeightedDeterminizer(o, Info(o), model, 20000, rng)
            n = 20000
            freq = {}
            for _ in range(n):
                k = _key(wd.draw_sample(rng))
                freq[k] = freq.get(k, 0) + 1
            freq = {k: c / n for k, c in freq.items()}
            assert set(freq) <= set(pp)
            assert tv(freq, pp) < 0.04, (model, tv(freq, pp), tv(uni, pp))
            # draw() da aynı ellerle tur kuruyor
            d = wd.draw(rng)
            assert _key({q: frozenset(d.hand(q)) for q in pp_players(o)}) in pp
            checked += 1
        if checked >= 6:
            break
    assert checked >= 6, checked


def pp_players(o):
    return [(o.player + i) % 4 for i in (1, 2, 3)]


# ── T-W3: eşit uçlarda aynalı (R) kayıt ──────────────────────

def test_TW3_mirrored_move_at_equal_ends_is_canonical():
    """Uçlar eşitken kayıtlı 'R' (D-18) kanonik 'L' hamlesi olarak değerlendirilir, hata vermez."""
    hands = [[(1, 1), (0, 0), (0, 2), (2, 2), (3, 3), (5, 5), (6, 6)],
             [(1, 4), (1, 2), (0, 3), (3, 4), (4, 4), (4, 5), (4, 6)],
             [(0, 1), (2, 3), (2, 4), (2, 5), (2, 6), (3, 5), (3, 6)],
             [(1, 3), (1, 5), (1, 6), (0, 4), (0, 5), (0, 6), (5, 6)]]
    r = Round(hands, 0, (1, 1))
    r.apply(Move((1, 1), "R"))
    assert r.left_end == r.right_end == 1
    r.apply(Move((1, 4), "R"))                          # aynalı yerleşim (oyuncu 1'in 2 yasal hamlesi var)
    o = r.observation(0)
    true = {q: frozenset(r.hand(q)) for q in (1, 2, 3)}
    assert abs(deal_loglik(o, true, "rand") - (-math.log(2))) < 1e-12
    assert abs(deal_loglik(o, true, "rand") - ref_loglik(o, true, "rand")) < 1e-12
    assert abs(deal_loglik(o, true, "pip") - ref_loglik(o, true, "pip")) < 1e-12


def test_TW3b_move_logprob_is_a_distribution():
    legal = [Move((1, 4), "L"), Move((1, 2), "L"), Move((6, 1), "R")]
    for model in MODELS:
        assert abs(sum(math.exp(move_logprob(model, legal, m)) for m in legal) - 1) < 1e-12
    expect_raises(ValueError, lambda: move_logprob("rand", legal, Move((3, 3), "L")))
    expect_raises(ValueError, lambda: move_logprob("x", legal, legal[0]))
    # pip: büyük taş daha olası
    assert move_logprob("pip", legal, legal[0]) > move_logprob("pip", legal, legal[1])


# ── T-W4: sızıntı (T-L1 tarzı) ───────────────────────────────

def _shuffle_hidden(r, p, rng):
    r2 = r.clone()
    others = [q for q in range(4) if q != p]
    pool = [t for q in others for t in r2._hands[q]]
    rng.shuffle(pool)
    i = 0
    for q in others:
        s = len(r2._hands[q])
        r2._hands[q] = set(pool[i:i + s])
        i += s
    return r2


def test_TW4_weights_and_decisions_invariant_to_hidden_hands():
    """Aynı gözlem, farklı gizli eller, aynı tohum: aynı ağırlıklar (log w), aynı ESS, aynı hamle."""
    rng = random.Random(41)
    changed = 0
    for name in ("ismcts-rand@30", "ismcts-pip@30", "pimc-rand@30"):
        for g in range(4):
            r = Round(deal_hands(700 + g, 1), rng.randrange(4))
            k = 0
            while not r.is_over:
                p = r.current_player
                r2 = _shuffle_hidden(r, p, rng)
                changed += any(r2.hand(q) != r.hand(q) for q in range(4) if q != p)
                o1, o2 = r.observation(p), r2.observation(p)
                assert o1 == o2
                w1 = WeightedDeterminizer(o1, Info(o1), "pip", 25, random.Random(k))
                w2 = WeightedDeterminizer(o2, Info(o2), "pip", 25, random.Random(k))
                assert w1.logw == w2.logw and w1.samples == w2.samples
                seed = f"{name}:{g}:{k}"
                a1, a2 = make_agent(name, seed), make_agent(name, seed)
                m1 = a1.act(o1, r.legal_moves())
                m2 = a2.act(o2, r2.legal_moves())
                assert m1 == m2 and a1.last_ess == a2.last_ess
                r.apply(m1)
                k += 1
    assert changed > 100


def test_TW4b_weighting_only_accepts_observation():
    r = Round(deal_hands(5, 1), 0)
    r.apply(r.legal_moves()[0])
    expect_raises(TypeError, lambda: deal_loglik(r, {}, "rand"))
    for cls in (PIMCAgent, ISMCTSAgent):
        legal = r.legal_moves()
        if len(legal) > 1:
            expect_raises(TypeError, lambda: cls(0, iterations=10, model="rand").act(r, legal))


# ── T-W5: arayüz ─────────────────────────────────────────────

def test_TW5_make_agent_weighted_names():
    a = make_agent("ismcts-rand@33", 0)
    assert isinstance(a, ISMCTSAgent) and a.model == "rand" and a.iterations == 33
    b = make_agent("pimc-pip@40", 0)
    assert isinstance(b, PIMCAgent) and b.model == "pip" and b.iterations == 40
    assert make_agent("ismcts-pip", 0).model == "pip"
    assert make_agent("ismcts@50", 0).model is None and make_agent("pimc", 0).model is None
    expect_raises(ValueError, lambda: make_agent("ismcts-xyz@10", 0))
    expect_raises(ValueError, lambda: ISMCTSAgent(0, model="xyz"))
    expect_raises(ValueError, lambda: PIMCAgent(0, model="xyz"))


def test_TW5b_unweighted_path_unchanged():
    """model=None: tekdüze yol (D-23) birebir: her iterasyon determinize(obs, rng) ile aynı RNG akışı."""
    r = next(iter(random_states(5, 7)))
    o, legal = r.observation(r.current_player), r.legal_moves()
    a = ISMCTSAgent("u", iterations=60)
    a.act(o, legal)
    assert a.last_ess is None
    # aynı tohumla elle aynı determinizasyon dizisi: ilk iterasyonun determinizasyonu ilk RNG çekimidir
    rng = random.Random("u")
    d = determinize(o, rng)
    assert d.observation(o.player) == o


def test_TW6_weighted_agents_same_seed_same_move_and_iterations():
    states = [r.clone() for k, r in enumerate(random_states(20, 6)) if k % 9 == 0][:10]
    for name in ("ismcts-rand@60", "pimc-pip@60"):
        for r in states:
            o, legal = r.observation(r.current_player), r.legal_moves()
            a1, a2 = make_agent(name, "s"), make_agent(name, "s")
            assert a1.act(o, legal) == a2.act(o, legal)
            assert a1.last_iterations == 60
            assert 1 <= a1.last_ess <= 60 + 1e-9
    i = ISMCTSAgent(0, iterations=77, model="rand")
    r = states[0]
    i.act(r.observation(r.current_player), r.legal_moves())
    assert i.last_root.visits == 77


def test_TW7_weighted_ismcts_beats_greedy():
    res = paired_l1(factory("ismcts-rand@100"), factory("greedy"), 40, seed=21)
    assert res.diff.mean > 0 and res.win.mean > 0.5, (res.diff, res.win)


def test_TW6b_agents_draw_determinizations_from_weighted_pool():
    """Ağırlıklı ajan her determinizasyonu havuzdan (WeightedDeterminizer.draw) çeker: ISMCTS iterasyon başına bir,
    PIMC determinizasyon başına bir; tekdüze ajan hiç çekmez."""
    import domino.search as S
    calls = [0]
    orig = S.WeightedDeterminizer.draw

    def counting(self, rng):
        calls[0] += 1
        return orig(self, rng)

    S.WeightedDeterminizer.draw = counting
    try:
        r = next(iter(random_states(5, 7)))
        o, legal = r.observation(r.current_player), r.legal_moves()
        for agent, expected in ((ISMCTSAgent(0, iterations=50, model="rand"), 50),
                                (PIMCAgent(0, iterations=50, determinizations=10, model="pip"), 10),
                                (ISMCTSAgent(0, iterations=50), 0), (PIMCAgent(0, iterations=50), 0)):
            calls[0] = 0
            agent.act(o, legal)
            assert calls[0] == expected, (agent, calls[0])
    finally:
        S.WeightedDeterminizer.draw = orig
