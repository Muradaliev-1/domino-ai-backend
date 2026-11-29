"""Tez reposundan çatallandı (domino-research f82f9c9, A-11, 2026-11-29); artık uygulamanın kendi testi."""
"""Kayıt, yeniden oynatma, kayıt araçları (play.py, log_game.py). T-10 altyapısı: T-R? (kayıt)"""
import json
import os
import random
import tempfile

from domino.engine import Match, Move, Round, deal_hands
from domino.record import RoundRecord, from_round, load_records, replay, save_records
from domino.sim import play_round_random
from tests.helpers import expect_raises


def random_record(g, rng):
    hands = deal_hands(g, 1)
    if g % 2 == 0:
        st = next(i for i, h in enumerate(hands) if (1, 1) in h)
        r = Round(hands, st, (1, 1))
    else:
        r = Round(hands, rng.randrange(4))
    play_round_random(r, rng)
    return r, from_round(r, "test", {"g": g})


def test_TR1_roundtrip_random_rounds():
    rng = random.Random(1)
    for g in range(300):
        r, rec = random_record(g, rng)
        rec2 = RoundRecord.from_json(json.loads(json.dumps(rec.to_json())))
        rep = replay(rec2)
        assert rep.ok, (g, rep.errors, rep.mismatches)
        assert rep.finished and rep.result == r.result and rep.round.board == r.board


def test_TR2_replay_detects_errors():
    rng = random.Random(2)
    r, rec = random_record(8, rng)
    base = rec.to_json()

    def variant(mutate):
        d = json.loads(json.dumps(base))
        mutate(d)
        return replay(RoundRecord.from_json(d))

    rep = variant(lambda d: d["events"][3].update(player=(d["events"][3]["player"] + 1) % 4))
    assert not rep.ok and any("sıra" in e for e in rep.errors)

    def bad_tile(d):
        ev = next(e for e in d["events"][2:] if not e.get("pass"))
        used = {tuple(x["tile"]) for x in d["events"] if not x.get("pass")}
        ev["tile"] = list(next(t for t in [(6, 6), (5, 6), (0, 6)] if t not in used) )
    rep = variant(bad_tile)
    assert not rep.ok and rep.errors

    rep = variant(lambda d: d["result_claimed"].update(points=d["result_claimed"]["points"] + 1))
    assert not rep.ok and any("points" in m for m in rep.mismatches)

    rep = variant(lambda d: d["hands"][1].__setitem__(0, d["hands"][0][0]))
    assert not rep.ok and any("başlangıç" in e for e in rep.errors)

    rep = variant(lambda d: d["events"].append({"player": 0, "pass": True}))
    assert not rep.ok and any("bitmişti" in e for e in rep.errors)


def test_TR3_side_can_be_omitted_when_unambiguous():
    rng = random.Random(3)
    omitted = 0
    for g in range(100):
        r, rec = random_record(g, rng)
        rr = Round(rec.hands, rec.starter, rec.forced_opening)
        for ev in rec.events:
            mv = _event_move(rr, ev)                       # taraf hâlâ kayıtlıyken hamleyi çöz
            if not ev.get("pass") and rr.board and rr.left_end != rr.right_end:
                cands = [m for m in rr.legal_moves() if m.tile == tuple(ev["tile"])]
                if len(cands) == 1:
                    ev.pop("side", None)
                    omitted += 1
            rr.apply(mv)
        assert replay(rec).ok
    assert omitted > 500


def test_TR3_ambiguous_side_is_an_error():
    hands = [[(1, 3), (6, 6)], [(3, 5), (2, 2)], [(1, 5), (0, 0)], [(4, 4), (0, 1)]]
    events = [{"player": 0, "tile": [1, 3], "side": "R"}, {"player": 1, "tile": [3, 5], "side": "R"},
              {"player": 2, "tile": [1, 5]}]
    rep = replay(RoundRecord(hands, 0, None, events))
    assert not rep.ok and "taraf" in rep.errors[0]
    events[2]["side"] = "L"
    assert replay(RoundRecord(hands, 0, None, events)).errors == []


def test_TR4_equal_ends_any_side_is_accepted():
    hands = [[(3, 3), (6, 6)], [(3, 5), (2, 2)], [(0, 0)], [(4, 4)]]
    for side in ("L", "R"):
        events = [{"player": 0, "tile": [3, 3], "side": "R"}, {"player": 1, "tile": [3, 5], "side": side}]
        assert replay(RoundRecord(hands, 0, None, events)).errors == []


def test_TR4_recorded_side_preserved_so_later_moves_keep_physical_orientation():
    """Eşit uçlarda 'R' kayıtlıysa tahta sağa uzar: sonraki 'R' hamle o uca göre geçerli olmalı."""
    hands = [[(3, 3), (6, 6)], [(3, 5), (2, 2)], [(5, 6), (0, 0)], [(4, 4), (0, 1)]]
    events = [{"player": 0, "tile": [3, 3], "side": "R"}, {"player": 1, "tile": [3, 5], "side": "R"},
              {"player": 2, "tile": [5, 6], "side": "R"}]
    rep = replay(RoundRecord(hands, 0, None, events))
    assert rep.errors == [] and rep.round.board == [(3, 3), (3, 5), (5, 6)]
    events[1]["side"] = "L"                              # aynı hamle sola: sağ uç 3, (5,6) artık sağa gitmez
    assert replay(RoundRecord(hands, 0, None, events)).errors != []


def test_TR5_save_load_jsonl_and_json():
    rng = random.Random(5)
    recs = [random_record(g, rng)[1] for g in range(5)]
    d = tempfile.mkdtemp()
    p = os.path.join(d, "x.jsonl")
    save_records(p, recs)
    save_records(p, recs)
    loaded = load_records(p)
    assert len(loaded) == 10 and all(replay(x).ok for x in loaded)
    pj = os.path.join(d, "x.json")
    open(pj, "w", encoding="utf-8").write(json.dumps([x.to_json() for x in recs]))
    assert len(load_records(pj)) == 5
    pj1 = os.path.join(d, "one.json")
    open(pj1, "w", encoding="utf-8").write(json.dumps(recs[0].to_json(), indent=2))
    assert len(load_records(pj1)) == 1












def _event_move(rr, ev):
    from domino.record import _to_move
    return _to_move(ev, rr)
