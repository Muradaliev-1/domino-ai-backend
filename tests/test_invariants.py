"""Tez reposundan çatallandı (domino-research f82f9c9, A-11, 2026-11-29); artık uygulamanın kendi testi."""
"""T-11 (property/invariant) ve T-L2-lite (gözlem gizli eli içermez)."""
import os
import random

from domino.engine import ALL_TILES, Match, Round, deal_hands, hand_value, norm, team_of

N_ROUNDS = int(os.environ.get("DOMINO_N", "3000"))


def check_state(r: Round):
    flat = [norm(t) for t in r.board] + [t for p in range(4) for t in r.hand(p)]
    assert len(flat) == 28 and set(flat) == set(ALL_TILES)
    assert all(a[1] == b[0] for a, b in zip(r.board, r.board[1:]))
    assert sum(r.hand_sizes()) + len(r.board) == 28


def test_T11_random_rounds_invariants():
    rng = random.Random(42)
    for g in range(N_ROUNDS):
        hands = deal_hands(g, 1)
        forced = None
        starter = rng.randrange(4)
        if g % 2 == 0:
            starter = next(i for i, h in enumerate(hands) if (1, 1) in h)
            forced = (1, 1)
        r = Round(hands, starter, forced)
        steps = 0
        while not r.is_over:
            moves = r.legal_moves()
            assert moves
            r.apply(rng.choice(moves))
            check_state(r)
            steps += 1
            assert steps <= 28 + 4 * 28
        res = r.result
        empties = [p for p in range(4) if not r.hand(p)]
        if res.reason == "out":
            assert len(empties) == 1 and res.finisher == empties[0]
            assert res.last_tile_player == res.finisher
            opp = 1 - team_of(res.finisher)
            assert res.points == sum(hand_value(r.hand(p)) for p in range(4) if team_of(p) == opp)
        else:
            assert r.consecutive_passes == 4 and not empties
            assert res.last_tile_player is not None
            assert res.points == max(res.team_totals) if res.winner_team is not None else res.points == 0
        assert res.last_tile_player is not None


def test_TL2_observation_ignores_hidden_hands():
    rng = random.Random(0)
    changed = 0
    for g in range(60):
        r = Round(deal_hands(g, 1), rng.randrange(4))
        while not r.is_over:
            for p in range(4):
                obs = r.observation(p)
                r2 = r.clone()
                others = [q for q in range(4) if q != p]
                pool = [t for q in others for t in r2._hands[q]]
                rng.shuffle(pool)
                i = 0
                for q in others:
                    s = len(r2._hands[q])
                    r2._hands[q] = set(pool[i:i + s])
                    i += s
                if any(r2.hand(q) != r.hand(q) for q in others):
                    changed += 1
                assert r2.observation(p) == obs
            r.apply(rng.choice(r.legal_moves()))
    assert changed > 1000   # test boş değil: gizli eller gerçekten değişti
