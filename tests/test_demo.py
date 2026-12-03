"""Demo backend testleri (D-26). Çalıştırma (backend klasöründen):  python tests/run.py

T-DM1  Demo üzerinden oynanan maçlar referans motorla birebir: her tur kaydı domino.record.replay ile TAMAM,
       dağıtım deal_hands(tohum, tur) ile aynı, maç skoru kayıtlardan bağımsız Match ile yeniden hesaplanınca aynı.
T-DM2  Sızıntı (T-L1 tarzı): bot kararı gizli ellerden bağımsız. Aynı gözlem, karıştırılmış gizli eller,
       aynı tohum → aynı hamle; ajana giden argümanlar yalnız Observation / Move listesi / public maç durumu.
T-DM3  Protokol: move_to_dict / move_from_dict gidiş-dönüş, aynalı 'R' (D-18), açılış, pas.
T-DM4  İnsana giden durum mesajında başka elin taşı yok (yalnız your_hand), tur sonunda eller açılır.
T-DM5  WebSocket uçtan uca: gerçek uvicorn sunucusu + iki websockets istemcisi, birkaç tur, kayıtlar replay ile TAMAM,
       ekrana gelen maç skoru referansla aynı, 'Tekrar Oyna' tur ortasında yeni tur başlatmaz.
T-DM7  Aynı ad iki sekmeden → kayıt meta'sında team_full_info True (farklı ad → False); adın kendisi kayda yazılmaz.
T-DM6  (kalktı, A-11: motor çatallandı; motor testleri tests/test_*.py içinde)
T-DM14 Yapay zekâ seviyesi (A-12): kolay/orta/zor/usta → ajan adı; eğitilmiş ağ (models/E-04r_l1.npz) yüklenir,
       her seviye yasal hamleyle tam tur oynar; özel masada level=orta kayda DMC ajanı olarak yazılır, lobide görünür;
       2 kişide ve bilinmeyen seviyede varsayılan bot.
T-DM15 Otomatik 4 kişilik oda seviyeye göre eşleşir (A-12): aynı seviyeyi seçen iki kişi aynı odada, farklı seviye
       ayrı bekler; joined mesajında level; oyun o seviyenin botuyla oynanır; çıkan bekleyen kuyruktan düşer.
T-DM16 Dil bağımsız alanlar (Ü1): hatada reason kodu, tur başında round_no/starter, tur sonunda round_no/points/
       pot_add/waiting13 (arayüz metni kendi dilinde kurar).
"""
import asyncio
import copy
import json
import os
import random
import socket
import sys
import tempfile
import threading
import time
import unittest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

from domino.engine import (PASS, IllegalMove, Match, Move, Observation, Round, deal_hands,  # noqa: E402
                           ALL_TILES)
from domino.record import RoundRecord, load_records, replay  # noqa: E402
from domino.agents import make_agent  # noqa: E402
import game  # noqa: E402
from game import BOT_SEATS, HUMAN_SEATS, DemoGame, bot_decide, move_from_dict, move_to_dict  # noqa: E402



def human_choice(g: DemoGame, rng: random.Random) -> dict:
    """Frontend'in göndereceği gibi bir hamle sözlüğü: yasal listeden rastgele, uçlar eşitse bazen aynalı 'R'."""
    r = g.round
    while g.must_draw(r.current_player):           # elle çekiş: önce bekleyen taşlar çekilir
        g.draw_one(r.current_player)
    legal = r.legal_moves()
    d = move_to_dict(rng.choice(legal))
    if not d["is_pass"] and r.board and r.left_end == r.right_end and rng.random() < 0.5:
        d["to_left"] = False                       # aynalı yerleşim (D-18): motor kabul etmeli
    return d


def play_full_match(seed, bot, rng, record_to="", max_rounds=60):
    g = DemoGame(seed=seed, bot=bot, record_to=record_to)
    while True:
        g.start_round()
        while not g.round_over:
            p = g.round.current_player
            if p in BOT_SEATS:
                g.bot_step()
            else:
                g.human_move(p, human_choice(g, rng))
        if g.match.winner is not None or g.match.round_no >= max_rounds:
            return g


def reference_match(seed, records):
    """Kayıtları referans motorda yeniden oynat, sonuçları bağımsız bir Match'e uygula."""
    m = Match(seed)
    for rec_json in records:
        rec = RoundRecord.from_json(rec_json)
        r_ref = m.new_round()
        assert [list(h) for h in r_ref.initial_hands] == [sorted(h) for h in rec.hands], "dağıtım farklı"
        assert [sorted(h) for h in rec.hands] == deal_hands(seed, m.round_no)
        assert r_ref.starter == rec.starter and r_ref.forced_opening == rec.forced_opening
        rep = replay(rec)
        assert rep.ok, (rep.errors, rep.mismatches)
        m.apply_result(rep.result)
    return m


# ── T-DM1 ────────────────────────────────────────────────────

def test_DM1_demo_matches_equal_reference_engine():
    rng = random.Random(1)
    n_rounds = 0
    for i in range(12):
        bot = "random" if i < 10 else "ismcts@10"
        g = play_full_match(f"test{i}", bot, rng)
        assert g.match.winner is not None
        ref = reference_match(g.seed, g.records)
        assert ref.score == g.match.score and ref.pending == g.match.pending
        assert ref.unlocked == g.match.unlocked and ref.winner == g.match.winner
        assert ref.round_no == g.match.round_no == len(g.records)
        for rec in g.records:
            assert rec["source"] == "demo" and rec["meta"]["match_seed"] == g.seed
            assert rec["meta"]["bots"] == bot and rec["meta"]["human_seats"] == [0, 2]
            assert rec["result_claimed"] is not None
        n_rounds += len(g.records)
    assert n_rounds >= 30


def test_DM1b_jsonl_file_replays():
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "demo.jsonl")
        g = play_full_match("testfile", "random", random.Random(5), record_to=path)
        recs = load_records(path)
        assert len(recs) == len(g.records) > 0
        assert all(replay(r).ok for r in recs)


def test_DM1c_rules_first_round_forced_and_threshold():
    g = DemoGame(seed="testrules", bot="random", record_to="")
    r = g.start_round()
    assert r.forced_opening == (1, 1) and (1, 1) in r.hand(r.starter)      # R-04
    assert g.match.cfg.target == 101 and g.match.cfg.threshold == 13      # R-03, R-16
    # maç bitince yeni maç
    g2 = play_full_match("testnew", "random", random.Random(2))
    old_seed = g2.seed
    g2.start_round()
    assert g2.seed != old_seed and g2.match.round_no == 1 and g2.match.score == [0, 0]


# ── T-DM2 sızıntı ────────────────────────────────────────────

def shuffled_hidden(r: Round, p: int, rng) -> Round:
    """Aynı public geçmiş ve p'nin eli; diğer üç elin kalan taşları karıştırılmış (tutarlı olmayabilir)."""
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


def test_DM2_bot_decision_invariant_to_hidden_hands():
    rng = random.Random(7)
    changed = decisions = 0
    for bot in ("ismcts@20", "ismcts-rand@20"):
        for gi in range(3):
            g = DemoGame(seed=f"testleak{gi}", bot=bot, record_to="")
            g.start_round()
            while not g.round_over:
                r = g.round
                p = r.current_player
                if p in BOT_SEATS:
                    r2 = shuffled_hidden(r, p, rng)
                    changed += any(r2.hand(q) != r.hand(q) for q in range(4) if q != p)
                    seed = f"{g.seed}:{g.match.round_no}:s{p}"
                    ms = g.match.public_state()
                    m1 = bot_decide(make_agent(bot, seed), r.observation(p), r.legal_moves(), ms)
                    m2 = bot_decide(make_agent(bot, seed), r2.observation(p), r2.legal_moves(), ms)
                    assert m1 == m2
                    # demonun KENDİ ajanı (o ana kadarki iç durumu ve RNG'siyle): karıştırılmış gizli ellerle aynı karar
                    twin = copy.deepcopy(g.agents[p])
                    m3 = bot_decide(twin, r2.observation(p), r2.legal_moves(), ms)
                    assert g.bot_step()[1] == m3
                    decisions += 1
                else:
                    g.human_move(p, human_choice(g, rng))
    assert decisions > 20 and changed > 10


class _Spy:
    def __init__(self, inner):
        self.inner, self.calls = inner, []

    def act(self, obs, legal, match=None):
        self.calls.append((obs, legal, match))
        return self.inner.act(obs, legal, match)


def test_DM2b_agent_receives_only_observation():
    g = DemoGame(seed="testspy", bot="ismcts@10", record_to="")
    rng = random.Random(3)
    allowed_match_keys = set(Match().public_state())
    n = 0
    for _ in range(3):
        g.start_round()
        g.agents = {s: _Spy(a) for s, a in g.agents.items()}
        while not g.round_over:
            p = g.round.current_player
            if p in BOT_SEATS:
                before = len(g.agents[p].calls)
                g.bot_step()
                obs, legal, ms = g.agents[p].calls[before]
                assert type(obs) is Observation and obs.player == p
                assert all(type(m) is Move for m in legal)
                assert isinstance(ms, dict) and set(ms) == allowed_match_keys
                # gözlemdeki taşlar: kendi eli + masa; başka elin taşı yok
                hidden = set(ALL_TILES) - set(obs.hand) - {tuple(sorted(t)) for t in obs.board}
                for q in range(4):
                    if q != p:
                        assert not (set(g.round.initial_hands[q]) & set(obs.hand))
                assert len(hidden) == sum(obs.hand_sizes) - len(obs.hand)
                n += 1
            else:
                g.human_move(p, human_choice(g, rng))
        if g.match.winner is not None:
            break
    assert n > 10


def test_DM2c_bot_step_does_not_pass_round_object():
    """bot_decide'a giden argümanlarda Round/Match nesnesi yok (yapısal kontrol)."""
    seen = []
    orig = game.bot_decide

    def wrapped(agent, obs, legal, ms):
        seen.append((obs, legal, ms))
        return orig(agent, obs, legal, ms)
    game.bot_decide = wrapped
    try:
        g = play_full_match("testwrap", "random", random.Random(9), max_rounds=2)
    finally:
        game.bot_decide = orig
    assert seen
    for obs, legal, ms in seen:
        for x in (obs, ms, *legal):
            assert not isinstance(x, (Round, Match))
        assert all(not isinstance(v, (Round, Match)) for v in vars(obs).values())


# ── T-DM3 protokol ───────────────────────────────────────────

def test_DM3_protocol_roundtrip():
    assert move_from_dict(move_to_dict(PASS), False) == PASS
    assert move_from_dict({"tile": [3, 1], "to_left": True, "is_pass": False}, True) == Move((1, 3), "R")
    for side in ("L", "R"):
        m = Move((2, 5), side)
        assert move_from_dict(move_to_dict(m), False) == m
    # aynalı R: uçlar eşitken frontend sağa bırakırsa motor kabul eder ve sağa koyar (D-18)
    g = DemoGame(seed="testmirror", bot="random", record_to="")
    found = False
    for k in range(200):
        g.start_round()
        rng = random.Random(k)
        while not g.round_over:
            r = g.round
            p = r.current_player
            if p in HUMAN_SEATS and r.board and r.left_end == r.right_end:
                legal = [m for m in r.legal_moves() if not m.is_pass]
                if legal:
                    m = legal[0]
                    right_before = r.board[-1]
                    g.human_move(p, {"tile": list(m.tile), "to_left": False, "is_pass": False})
                    assert r.board[-1] != right_before and r.board[-1][0] == right_before[1]
                    found = True
                    break
            if p in BOT_SEATS:
                g.bot_step()
            else:
                g.human_move(p, human_choice(g, rng))
        if found:
            break
    assert found


def test_DM3b_illegal_and_wrong_turn_rejected():
    g = DemoGame(seed="testillegal", bot="random", record_to="")
    g.start_round()
    r = g.round
    p = r.current_player
    other_human = next(h for h in HUMAN_SEATS if h != p) if p in HUMAN_SEATS else HUMAN_SEATS[0]
    try:
        g.human_move(other_human, {"is_pass": True})
        raise AssertionError("sıra dışı hamle kabul edildi")
    except IllegalMove:
        pass
    if p in HUMAN_SEATS:
        bad = next(t for t in r.hand(p) if t != (1, 1))
        try:
            g.human_move(p, {"tile": list(bad), "to_left": False, "is_pass": False})   # R-04: yalnız 1|1
            raise AssertionError("zorunlu açılış atlandı")
        except IllegalMove:
            pass


# ── T-DM4 insana giden durum ─────────────────────────────────

def test_DM4_state_message_hides_other_hands():
    g = DemoGame(seed="teststate", bot="random", record_to="")
    rng = random.Random(4)
    g.start_round()
    while not g.round_over:
        for h in HUMAN_SEATS:
            st = g.state_for(h, {})
            text = json.dumps({k: v for k, v in st.items() if k != "your_hand"})
            assert st["your_hand"] == [list(t) for t in g.round.hand(h)]
            assert "hands" not in st
            for q in range(4):
                if q != h:
                    assert json.dumps([list(t) for t in g.round.hand(q)]) not in text or not g.round.hand(q)
            assert st["team_scores"] == list(g.match.score)
            legal = st["legal_moves"]
            assert bool(legal) == (g.round.current_player == h)
        p = g.round.current_player
        if p in BOT_SEATS:
            g.bot_step()
        else:
            g.human_move(p, human_choice(g, rng))
    msg = g.round_over_message()
    res = g.last_result
    assert len(msg["hands"]) == 4
    a, b = msg["team_a_score"], msg["team_b_score"]
    if res.winner_team == 0:
        assert a < b
    elif res.winner_team == 1:
        assert b < a
    else:
        assert a == b


# ── T-DM5 WebSocket uçtan uca ────────────────────────────────

def _free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def test_DM5_websocket_end_to_end():
    try:
        import uvicorn
        import websockets
    except ImportError as ex:
        raise unittest.SkipTest(f"uvicorn/websockets yok: {ex}")
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "ws.jsonl")
        os.environ["DOMINO_RECORD_PATH"] = path
        os.environ["DOMINO_BOT"] = "ismcts@10"
        import main
        main.domino_session.BOT_DELAY = 0.0
        main.roomhub.ROOM_SEED = "testws"
        main.rooms.clear()
        main.waiting_rooms.clear()
        port = _free_port()
        server = uvicorn.Server(uvicorn.Config(main.app, host="127.0.0.1", port=port, log_level="warning"))
        th = threading.Thread(target=server.run, daemon=True)
        th.start()
        t0 = time.time()
        while not server.started:
            assert time.time() - t0 < 20, "sunucu başlamadı"
            time.sleep(0.05)
        try:
            log = asyncio.run(_ws_session(port, rounds=4))
        finally:
            server.should_exit = True
            th.join(10)
            os.environ.pop("DOMINO_RECORD_PATH", None)
            os.environ.pop("DOMINO_BOT", None)
        recs = load_records(path)
        assert len(recs) == 4
        assert all(replay(r).ok for r in recs)
        ref = reference_match("testws:m1", [r.to_json() for r in recs])
        assert log["last_scores"] == ref.score
        assert log["game_overs"] == 4
        for rec, final_board in zip(recs, log["final_boards"]):
            rep = replay(rec)
            assert [list(t) for t in rep.round.board] == final_board
        # yayınlanan her hamle (kim, ne, insan/bot) kayıttaki olayla birebir (B-09: hamleyi yapan doğru etiketli)
        for rec, moves in zip(recs, log["moves"]):
            assert len(moves) == len(rec.events)
            for (kind, player, mv), ev in zip(moves, rec.events):
                assert player == ev["player"]
                assert kind == ("agent_move" if player in BOT_SEATS else "human_move")
                if ev.get("pass"):
                    assert mv["is_pass"]
                else:
                    assert sorted(mv["tile"]) == sorted(ev["tile"]) and mv["to_left"] == (ev["side"] == "L")
        assert log["starts"] == 4                      # ara/ikinci 'Tekrar Oyna' yeni tur başlatmadı
        assert log["mid_rematch_sent"]
        assert log["leak_free"]


async def _ws_session(port, rounds):
    import websockets
    uri = f"ws://127.0.0.1:{port}/ws/"
    log = {"game_overs": 0, "final_boards": [], "last_scores": None, "starts": 0, "mid_rematch_sent": False,
           "leak_free": True, "moves": []}
    rng = random.Random(11)
    done = asyncio.Event()

    async def human(name, slot_expected):
        async with websockets.connect(uri + name) as ws:
            joined = json.loads(await ws.recv())
            assert joined["type"] == "joined" and joined["slot"] == slot_expected
            last_board = None
            sent_mid_rematch = False
            my_overs = 0
            acted = None
            while not done.is_set():
                try:
                    raw = await asyncio.wait_for(ws.recv(), timeout=60)
                except asyncio.TimeoutError:
                    raise AssertionError(f"{name}: mesaj gelmedi")
                msg = json.loads(raw)
                t = msg["type"]
                if t == "game_started" and slot_expected == 0:
                    log["starts"] += 1
                    log["moves"].append([])
                elif t in ("human_move", "agent_move"):
                    last_board = msg["board"]
                    if slot_expected == 0:
                        log["moves"][-1].append((t, msg["player"], msg["move"]))
                elif t == "game_state":
                    if "hands" in msg:
                        log["leak_free"] = False
                    log["last_scores"] = msg["team_scores"]
                    key = (json.dumps(msg["board"]), msg["hand_sizes"], msg["pass_count"], msg["match"]["round_no"])
                    if msg["is_your_turn"] and key != acted:      # aynı durum iki kez gelirse bir kez oyna
                        acted = key
                        legal = msg["legal_moves"]
                        mv = rng.choice(legal)
                        await ws.send(json.dumps({"type": "move", **mv}))
                        # bir kez: tur ortasında 'Tekrar Oyna' yeni tur başlatmamalı
                        if slot_expected == 1 and not sent_mid_rematch:
                            sent_mid_rematch = True
                            await ws.send(json.dumps({"type": "rematch"}))
                            log["mid_rematch_sent"] = True
                elif t == "game_over":
                    if slot_expected == 0:
                        log["game_overs"] += 1
                        log["final_boards"].append(last_board)
                        if log["game_overs"] >= rounds:
                            done.set()
                            break
                        await ws.send(json.dumps({"type": "rematch"}))
                    else:
                        my_overs += 1
                        if my_overs < rounds:
                            await ws.send(json.dumps({"type": "rematch"}))   # ikinci basış: biri yok sayılmalı
                elif t == "error":
                    raise AssertionError(f"{name}: hata {msg}")

    await asyncio.gather(human("A", 0), _delayed(human("B", 1)))
    return log


async def _delayed(coro):
    await asyncio.sleep(0.3)
    return await coro


def test_DM7_same_name_marks_team_full_info():
    import main
    # koltuk → ad; takım = (0, 2) ve (1, 3). Rakip koltuklarda aynı ad takım bilgisi değildir (F-02 özel masa).
    assert main.same_player({0: "Murad", 2: " murad "}) and not main.same_player({0: "Murad", 2: "Ali"})
    assert main.same_player({1: "Ali", 3: "ALI"}) and not main.same_player({0: "Murad", 1: "murad"})
    assert not main.same_player({0: "", 2: ""}) and not main.same_player({0: "Murad"})

    class FakeWS:
        async def send_text(self, _):
            pass

    old = main.domino_session.START_DELAY
    main.domino_session.START_DELAY = 0
    try:
        for names, expect in (({0: "Murad", 1: "MURAD"}, True), ({0: "Murad", 1: "Ali"}, False)):
            with tempfile.TemporaryDirectory() as d:
                room = main.GameRoom("t", seed="dm7")
                room.human_slots = {0: FakeWS(), 1: FakeWS()}
                room.human_names = dict(names)
                asyncio.run(room.start_game())
                g = room.game
                g.record_to = os.path.join(d, "x.jsonl")
                rng = random.Random(7)
                while not g.round_over:
                    r = g.round
                    if r.current_player in (0, 2):
                        g.human_move(r.current_player, move_to_dict(rng.choice(r.legal_moves())))
                    else:
                        g.bot_step()
                rec = g.records[-1]
                assert rec["meta"]["team_full_info"] is expect
                text = json.dumps(rec, ensure_ascii=False).casefold()
                assert "murad" not in text and "ali\"" not in text
    finally:
        main.domino_session.START_DELAY = old


# ── T-DM8 yeniden bağlanma (D-32) ────────────────────────────

def test_DM8_reconnect_with_token_keeps_seat():
    try:
        import uvicorn
        import websockets  # noqa: F401
    except ImportError as ex:
        raise unittest.SkipTest(f"uvicorn/websockets yok: {ex}")
    with tempfile.TemporaryDirectory() as d:
        os.environ["DOMINO_RECORD_PATH"] = os.path.join(d, "rc.jsonl")
        os.environ["DOMINO_BOT"] = "ismcts@10"
        import main
        main.domino_session.BOT_DELAY = 0.0
        main.roomhub.ROOM_SEED = "testrc"
        main.roomhub.RECONNECT_GRACE = 30.0
        main.rooms.clear()
        main.waiting_rooms.clear()
        port = _free_port()
        server = uvicorn.Server(uvicorn.Config(main.app, host="127.0.0.1", port=port, log_level="warning"))
        th = threading.Thread(target=server.run, daemon=True)
        th.start()
        t0 = time.time()
        while not server.started:
            assert time.time() - t0 < 20, "sunucu başlamadı"
            time.sleep(0.05)
        try:
            asyncio.run(_reconnect_session(port, main))
        finally:
            server.should_exit = True
            th.join(10)
            os.environ.pop("DOMINO_RECORD_PATH", None)
            os.environ.pop("DOMINO_BOT", None)
            main.roomhub.RECONNECT_GRACE = 60.0
        recs = load_records(os.path.join(d, "rc.jsonl"))
        assert len(recs) == 2 and all(replay(r).ok for r in recs)   # 2. tur: bir koltukta devralan bot (Ü2)


async def _recv_type(ws, types, timeout=30):
    """`types` türünden ilk mesaja kadar oku (arada gelenler atlanır)."""
    while True:
        msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=timeout))
        if msg["type"] in types:
            return msg


async def _reconnect_session(port, main):
    import websockets
    uri = f"ws://127.0.0.1:{port}/ws/"
    a1 = await websockets.connect(uri + "A")
    ja = json.loads(await a1.recv())
    assert ja["slot"] == 0 and ja["resumed"] is False and ja["token"]
    b = await websockets.connect(uri + "B")
    jb = json.loads(await b.recv())
    assert jb["slot"] == 1 and jb["room_id"] == ja["room_id"] and jb["token"] != ja["token"]
    st = await _recv_type(a1, ("game_state",))
    hand_before = st["your_hand"]

    # 1) kopma: koltuk tutulur, diğer oyuncu haber alır; jetonla dönünce aynı koltuk ve aynı el
    await a1.close()
    left = await _recv_type(b, ("player_left",))
    assert left["slot"] == 0
    assert 0 in main.rooms[ja["room_id"]].tokens
    a2 = await websockets.connect(uri + "A?token=" + ja["token"])
    j2 = json.loads(await a2.recv())
    assert j2["resumed"] is True and j2["slot"] == 0 and j2["room_id"] == ja["room_id"]
    st2 = await _recv_type(a2, ("game_state",))
    assert st2["your_index"] == 0 and st2["your_hand"] == hand_before   # sıra A'da değilken eli değişmez
    back = await _recv_type(b, ("player_back",))
    assert back["slot"] == 0

    # 2) eski bağlantı açıkken (sayfa yenileme) aynı jetonla yeni bağlantı: eskisi kapanır, yenisi koltukta kalır
    a3 = await websockets.connect(uri + "A?token=" + ja["token"])
    j3 = json.loads(await a3.recv())
    assert j3["resumed"] is True and j3["slot"] == 0
    st3 = await _recv_type(a3, ("game_state",))
    try:
        while True:
            await asyncio.wait_for(a2.recv(), timeout=5)
    except websockets.ConnectionClosed:
        pass
    await asyncio.sleep(0.2)
    room = main.rooms[ja["room_id"]]
    assert room.human_slots.get(0) is not None and 0 not in room.gone   # eski bağlantının kapanışı koltuğu düşürmedi

    # 3) yeni bağlantıyla turu bitir (iki taraf rastgele yasal hamle)
    rng = random.Random(5)

    async def play(ws, first=None):
        msg = first
        while True:
            if msg is None:
                msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=60))
            if msg["type"] == "game_over":
                return msg
            if msg["type"] == "game_state" and msg["is_your_turn"]:
                await ws.send(json.dumps({"type": "move", **rng.choice(msg["legal_moves"])}))
            elif msg["type"] == "error":
                raise AssertionError(msg)
            msg = None

    await b.send(json.dumps({"type": "rematch"}))      # tur ortasında: durumu yeniden gönderir (atlanan mesajlar)
    over_a, over_b = await asyncio.gather(play(a3, st3), play(b))
    assert over_a["hands"] == over_b["hands"]

    # 4) tur bittikten sonra dönen oyuncu tur sonu mesajını da alır
    await a3.close()
    await _recv_type(b, ("player_left",))
    a4 = await websockets.connect(uri + "A?token=" + ja["token"])
    assert json.loads(await a4.recv())["resumed"] is True
    await _recv_type(a4, ("game_state",))
    assert (await _recv_type(a4, ("game_over",)))["hands"] == over_a["hands"]

    # 5) geçersiz jeton: yeni oda (önce oyun başlamadan bekleme odasından çıkan: koltuk tutulmaz, sonraki ikili eşleşir)
    w = await websockets.connect(uri + "W")
    jw = json.loads(await w.recv())
    assert jw["slot"] == 0 and jw["waiting"]
    await w.close()
    await asyncio.sleep(0.3)
    assert jw["room_id"] not in main.rooms and not main.waiting_rooms
    p1 = await websockets.connect(uri + "P")
    p2 = await websockets.connect(uri + "Q")
    jp1, jp2 = json.loads(await p1.recv()), json.loads(await p2.recv())
    assert jp1["slot"] == 0 and jp2["slot"] == 1 and jp1["room_id"] == jp2["room_id"] != jw["room_id"]
    await _recv_type(p2, ("game_state",))
    await p1.close()
    await p2.close()
    c = await websockets.connect(uri + "C?token=yanlis")
    jc = json.loads(await c.recv())
    assert jc["resumed"] is False and jc["room_id"] != ja["room_id"]
    await c.close()

    # 6) süre dolunca (Ü2) otomatik odada da yerine bot oynar; jeton kalır, aynı jetonla dönen koltuğunu geri alır
    main.roomhub.RECONNECT_GRACE = 0.3
    await a4.close()
    await _recv_type(b, ("player_left",))
    left = await _recv_type(b, ("player_left",))
    assert left.get("bot") is True and left["seat"] == 0
    room = main.rooms[ja["room_id"]]
    assert 0 in room.tokens and room.seat_taken_over(0)
    a5 = await websockets.connect(uri + "A?token=" + ja["token"])
    j5 = json.loads(await a5.recv())
    assert j5["resumed"] is True and j5["room_id"] == ja["room_id"]
    await _recv_type(a5, ("game_state",))
    assert not room.seat_taken_over(0)
    await _recv_type(b, ("player_back",))
    # 7) bilerek çıkan: yerine hemen bot; kalan insan yeni turu botlarla sonuna kadar oynar
    await a5.send(json.dumps({"type": "leave"}))
    assert (await _recv_type(b, ("player_left",))).get("bot") is True
    assert room.seat_taken_over(0)
    await b.send(json.dumps({"type": "rematch"}))
    over_b2 = await play(b)
    assert over_b2["round_no"] == over_b["round_no"] + 1
    # 8) son insan da bilerek çıkınca oda silinir
    await b.send(json.dumps({"type": "leave"}))
    await asyncio.sleep(0.3)
    assert ja["room_id"] not in main.rooms
    await a5.close()
    await b.close()


# ── T-DM9: 2 kişilik mod (R-20..R-28, domino.engine.Match2) ──────────

from domino.engine import Match2, Observation2, Round2, norm  # noqa: E402


def replay_2p(rec: dict) -> Round2:
    """2 kişilik kaydı Round2'de yeniden oynat: çekişler motorda kendiliğinden, kayıttakiyle aynı olmalı."""
    r = Round2([[tuple(t) for t in h] for h in rec["initial_hands"]], [tuple(t) for t in rec["initial_boneyard"]],
               rec["starter"], tuple(rec["forced_opening"]) if rec["forced_opening"] else None)
    plays = [e for e in rec["events"] if not e.get("draw")]
    for e in plays:
        if e.get("pass"):
            r.apply(PASS)
        else:
            r.apply(Move(norm(tuple(e["tile"])), e["side"] if r.board else "R"))
    got = [({"player": e.player, "tile": list(e.tile), "side": e.side} if e.kind == "play"
            else {"player": e.player, e.kind: True}) for e in r.events]
    assert got == rec["events"], "olay dizisi (çekişler dahil) kayıtla aynı değil"
    res = r.result
    assert res is not None and res.points == rec["result"]["points"] and res.winner_team == rec["result"]["winner_team"]
    return r


def play_full_match_2p(seed, rng, record_to="", max_rounds=80):
    g = DemoGame(seed=seed, record_to=record_to, players=2)
    draws_seen = 0
    while True:
        g.start_round()
        while not g.round_over:
            p = g.round.current_player
            if p in g.bot_seats:
                g.bot_step()
            else:
                draws_seen += len(g.pending.get(p, ()))
                g.human_move(p, human_choice(g, rng))
            draws_seen += len(g.draws)
        if g.match.winner is not None or g.match.round_no >= max_rounds:
            return g, draws_seen


def test_DM9_two_player_match_replays_and_equals_match2():
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "2p.jsonl")
        total_draws = 0
        for s in range(6):
            g, nd = play_full_match_2p(f"t2p{s}", random.Random(s), record_to=path)
            assert g.match.winner in (0, 1) and isinstance(g.match, Match2)
            assert g.human_seats == (0,) and g.bot_seats == (1,) and g.bot == game.DEFAULT_BOT_2P
            m = Match2(g.seed)                                   # bağımsız referans maç
            for rec in g.records:
                assert rec["mode"] == "2p"
                r_ref = m.new_round()
                assert [list(map(list, h)) for h in r_ref.initial_hands] == rec["initial_hands"]
                assert [list(t) for t in r_ref.initial_boneyard] == rec["initial_boneyard"]
                r = replay_2p(rec)
                m.apply_result(r.result)
            assert m.score == g.match.score and m.winner == g.match.winner
            total_draws += nd
        assert total_draws > 0
        lines = [json.loads(x) for x in open(path, encoding="utf-8")]
        assert lines and all(x["mode"] == "2p" for x in lines)


def test_DM9b_two_player_state_hides_opponent_and_boneyard():
    g = DemoGame(seed="t2pstate", record_to="", players=2)
    g.start_round()
    rng = random.Random(3)
    seen_obs = []

    class Spy:
        def act(self, obs, legal, match):
            seen_obs.append(obs)
            return legal[0]
    g.agents = {1: Spy()}
    while not g.round_over:
        st = g.state_for(0, {0: "A"})
        assert st["num_players"] == 2 and len(st["hand_sizes"]) == 2 and len(st["missing_numbers"]) == 2
        wait = g.pending.get(0, [])
        assert st["boneyard_size"] == len(g.round.boneyard) + len(wait)
        assert not any(any(row) for row in st["missing_numbers"])          # R-28: kalıcı yokluk gösterilmez
        assert "boneyard" not in st and "hands" not in st
        assert sorted(map(tuple, st["your_hand"])) == sorted(set(g.round.hand(0)) - set(wait))
        assert st["hand_sizes"][0] == len(st["your_hand"]) and st["must_draw"] == bool(wait)
        if g.round.current_player == 1:
            g.bot_step()
        else:
            g.human_move(0, human_choice(g, rng))
    assert seen_obs and all(isinstance(o, Observation2) and not hasattr(o, "boneyard") for o in seen_obs)
    over = g.round_over_message()
    assert over["num_players"] == 2 and len(over["hands"]) == 2
    assert "Sen " in over["winner"].splitlines()[1] and " A " not in over["winner"]


def test_DM9c_two_player_websocket():
    try:
        import uvicorn
        import websockets
    except ImportError as ex:
        raise unittest.SkipTest(f"uvicorn/websockets yok: {ex}")
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "ws2p.jsonl")
        os.environ["DOMINO_RECORD_PATH_2P"] = path
        import main
        main.domino_session.BOT_DELAY = 0.0
        main.roomhub.ROOM_SEED = "testws2p"
        main.rooms.clear()
        main.waiting_rooms.clear()
        port = _free_port()
        server = uvicorn.Server(uvicorn.Config(main.app, host="127.0.0.1", port=port, log_level="warning"))
        th = threading.Thread(target=server.run, daemon=True)
        th.start()
        t0 = time.time()
        while not server.started:
            assert time.time() - t0 < 20, "sunucu başlamadı"
            time.sleep(0.05)

        async def session():
            log = {"overs": 0, "drew": [], "bone": []}
            rng = random.Random(5)
            async with websockets.connect(f"ws://127.0.0.1:{port}/ws/Solo?mode=2") as ws:
                joined = json.loads(await ws.recv())
                assert joined["type"] == "joined" and joined["slot"] == 0 and not joined["waiting"]
                assert joined["num_players"] == 2
                assert not main.waiting_rooms                    # 4 kişilik bekleme odası etkilenmez
                acted = None
                while log["overs"] < 3:
                    msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=60))
                    t = msg["type"]
                    if t == "drew":
                        log["drew"].append((msg["player"], msg["count"]))
                    elif t == "game_state":
                        assert msg["num_players"] == 2 and "hands" not in msg
                        log["bone"].append(msg["boneyard_size"])
                        key = (json.dumps(msg["board"]), msg["hand_sizes"], msg["pass_count"], msg["match"]["round_no"])
                        if msg["must_draw"] and key != acted:            # elle çekiş: bazara dokun
                            assert not msg["is_your_turn"] and msg["legal_moves"] == []
                            acted = key
                            await ws.send(json.dumps({"type": "draw"}))
                        elif msg["is_your_turn"] and key != acted:
                            acted = key
                            await ws.send(json.dumps({"type": "move", **rng.choice(msg["legal_moves"])}))
                    elif t == "game_over":
                        assert len(msg["hands"]) == 2
                        log["overs"] += 1
                        if log["overs"] < 3:
                            await ws.send(json.dumps({"type": "rematch"}))
                    elif t == "error":
                        raise AssertionError(msg)
            return log
        try:
            log = asyncio.run(session())
        finally:
            server.should_exit = True
            th.join(10)
            os.environ.pop("DOMINO_RECORD_PATH_2P", None)
        recs = [json.loads(x) for x in open(path, encoding="utf-8")]
        assert len(recs) == 3
        for rec in recs:
            replay_2p(rec)
        # her çekiş yayınlandı, kim çektiği doğru: bot 2'şer (motor), insan elle tek tek (2 dokunuş = 1 çekiş olayı)
        rec_draws = [x for rec in recs for e in rec["events"] if e.get("draw")
                     for x in ([(1, 2)] if e["player"] == 1 else [(0, 1), (0, 1)])]
        assert log["drew"] == rec_draws and (0, 1) in rec_draws
        assert all(b >= 2 for b in log["bone"])


# ── T-DM10..12: özel masa (F-02): oyun yaratma, davet kodu, koltuk seçimi, boş koltuğa bot, bot devralma ──────────

def test_DM10_custom_human_seats_and_takeover_unit():
    """İnsanlar herhangi bir koltukta (ör. 0 ve 1 rakip); kayıt TAMAM, meta human_seats doğru. Devralınan insan
    koltuğunu bot oynar, o koltuktan insan hamlesi reddedilir, durumda yasal hamle yok; bırakılınca insanın."""
    rng = random.Random(3)
    g = DemoGame(seed="dm10", bot="greedy", record_to="", human_seats=[1, 0])
    assert g.human_seats == (0, 1) and g.bot_seats == (2, 3)
    took = False
    for _ in range(3):
        g.start_round()
        while not g.round_over:
            p = g.round.current_player
            if p == 1 and not took and g.round.board:
                took = True
                g.take_over(1)
                assert g.is_bot_turn() and 1 in g.bot_controlled()
                st = g.state_for(1, {}, {1: "B"})
                assert st["legal_moves"] == [] and not st["is_your_turn"] and 1 in st["bot_seats"]
                try:
                    g.human_move(1, move_to_dict(g.round.legal_moves()[0]))
                    raise AssertionError("devralınan koltuktan insan hamlesi kabul edildi")
                except IllegalMove:
                    pass
                g.bot_step()
                g.release(1)
                assert 1 not in g.bot_controlled()
                continue
            if p in g.bot_controlled():
                g.bot_step()
            else:
                g.human_move(p, human_choice(g, rng))
    assert took
    recs = g.records
    assert all(r["meta"]["human_seats"] == [0, 1] for r in recs)
    assert [r["meta"]["bot_takeover"] for r in recs] == [[1], [], []]
    reference_match("dm10:m1", recs)                          # motorla birebir (replay TAMAM, skor aynı)
    # 2 kişide iki insan: bot yok, sıra hiç bota geçmez
    g2 = DemoGame(seed="dm10b", record_to="", players=2, human_seats=[0, 1])
    assert g2.bot_seats == () and g2.bot_controlled() == ()
    g2.start_round()
    while not g2.round_over:
        assert not g2.is_bot_turn()
        g2.human_move(g2.round.current_player, human_choice(g2, rng))
    replay_2p(g2.records[-1])
    try:
        DemoGame(seed="x", record_to="", human_seats=[4])
        raise AssertionError("geçersiz koltuk kabul edildi")
    except ValueError:
        pass


def _serve(main, coro_fn, seed):
    """Gerçek uvicorn sunucusu + test oturumu (T-DM5 düzeni)."""
    import uvicorn
    main.domino_session.BOT_DELAY = 0.0
    main.roomhub.ROOM_SEED = seed
    main.rooms.clear()
    main.waiting_rooms.clear()
    port = _free_port()
    server = uvicorn.Server(uvicorn.Config(main.app, host="127.0.0.1", port=port, log_level="warning"))
    th = threading.Thread(target=server.run, daemon=True)
    th.start()
    t0 = time.time()
    while not server.started:
        assert time.time() - t0 < 20, "sunucu başlamadı"
        time.sleep(0.05)
    try:
        return asyncio.run(coro_fn(port))
    finally:
        server.should_exit = True
        th.join(10)


async def _play_round(socks, rng, first=None):
    """Her bağlantı sırası gelince rastgele yasal hamle yapar; hepsine game_over gelene kadar. → (game_over'lar, durumlar)"""
    first = first or {}

    async def one(ws, key):
        states = []
        msg = first.get(key)
        acted = None
        while True:
            if msg is None:
                msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=60))
            if msg["type"] == "game_over":
                return msg, states
            if msg["type"] == "game_state":
                states.append(msg)
                k = (json.dumps(msg["board"]), msg["hand_sizes"], msg["current_player"])
                if msg.get("must_draw") and k != acted:
                    acted = k
                    await ws.send(json.dumps({"type": "draw"}))
                elif msg["is_your_turn"] and k != acted:
                    acted = k
                    await ws.send(json.dumps({"type": "move", **rng.choice(msg["legal_moves"])}))
            elif msg["type"] == "error":
                raise AssertionError(msg)
            msg = None

    return await asyncio.gather(*(one(ws, k) for k, ws in socks.items()))


def test_DM11_private_table_four_players():
    try:
        import uvicorn  # noqa: F401
        import websockets
    except ImportError as ex:
        raise unittest.SkipTest(f"uvicorn/websockets yok: {ex}")
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "p4.jsonl")
        os.environ["DOMINO_RECORD_PATH"] = path
        os.environ["DOMINO_BOT"] = "ismcts@10"
        import main

        async def session(port):
            uri = f"ws://127.0.0.1:{port}/ws/"
            a = await websockets.connect(uri + "Ayla?create=4")
            ja = json.loads(await a.recv())
            assert ja["type"] == "joined" and ja["private"] and ja["seat"] == 0 and ja["waiting"]
            code = ja["code"]
            assert len(code) == 5 and set(code) <= set(main.CODE_ALPHABET) and not main.waiting_rooms
            la = await _recv_type(a, ("lobby",))
            assert la["is_host"] and la["your_seat"] == 0 and la["num_players"] == 4 and la["code"] == code
            assert [s["name"] for s in la["seats"]] == ["Ayla", None, None, None]
            # davetle gelen: önce partner koltuğu (2), sonra rakip (1); kod büyük/küçük harf duyarsız
            b = await websockets.connect(uri + "Bora?code=" + code.lower())
            jb = json.loads(await b.recv())
            assert jb["seat"] == 2 and jb["code"] == code and jb["token"] != ja["token"]
            c = await websockets.connect(uri + "Cem?code=" + code)
            jc = json.loads(await c.recv())
            assert jc["seat"] == 1
            # Cem koltuk değiştirir (3); dolu koltuğa geçemez
            await c.send(json.dumps({"type": "seat", "seat": 2}))
            assert (await _recv_type(c, ("error",)))["message"]
            await c.send(json.dumps({"type": "seat", "seat": 3}))
            lc = await _recv_type(c, ("lobby",))
            while lc["your_seat"] != 3:
                lc = await _recv_type(c, ("lobby",))
            assert [s["name"] for s in lc["seats"]] == ["Ayla", None, "Bora", "Cem"] and not lc["is_host"]
            # kurucu olmayan bot ayarlayamaz, başlatamaz
            await b.send(json.dumps({"type": "bot", "seat": 1, "on": True}))
            assert (await _recv_type(b, ("error",)))["message"]
            await b.send(json.dumps({"type": "start"}))
            assert (await _recv_type(b, ("error",)))["message"]
            # kurucu 1. koltuğu bota verir → masa dolu, dördüncü gelen giremez
            await a.send(json.dumps({"type": "bot", "seat": 1, "on": True}))
            la = await _recv_type(a, ("lobby",))
            while not la["seats"][1]["bot"]:
                la = await _recv_type(a, ("lobby",))
            x = await websockets.connect(uri + "Xan?code=" + code)
            jx = json.loads(await x.recv())
            assert jx["type"] == "error" and jx["fatal"] and jx["reason"] == "full"
            await x.close()
            # dolu koltuk bota verilemez
            await a.send(json.dumps({"type": "bot", "seat": 2, "on": True}))
            assert (await _recv_type(a, ("error",)))["message"]
            # yanlış kod
            y = await websockets.connect(uri + "Yus?code=ZZZZZ")
            jy = json.loads(await y.recv())
            assert jy["type"] == "error" and jy["reason"] == "no_room"
            await y.close()
            # kurucu başlatır: insanlar 0, 2, 3; bot 1
            await a.send(json.dumps({"type": "start"}))
            gs = await _recv_type(a, ("game_started",))
            assert {int(k): v for k, v in gs["seat_names"].items()} == {0: "Ayla", 2: "Bora", 3: "Cem"}
            firsts = {}
            for k, ws, seat in (("a", a, 0), ("b", b, 2), ("c", c, 3)):
                st = await _recv_type(ws, ("game_state",))
                assert st["your_index"] == seat and st["bot_seats"] == [1] and "hands" not in st
                firsts[k] = st
            # başlamış masaya giriş yok; otomatik eşleşme etkilenmedi
            z = await websockets.connect(uri + "Zey?code=" + code)
            jz = json.loads(await z.recv())
            assert jz["type"] == "error" and jz["reason"] == "started"
            await z.close()
            assert not main.waiting_rooms
            rng = random.Random(4)
            res = await _play_round({"a": a, "b": b, "c": c}, rng, firsts)
            overs = [o for o, _ in res]
            assert overs[0]["hands"] == overs[1]["hands"] == overs[2]["hands"]
            assert "Siz" not in overs[0]["winner"] and "(Bot)" not in overs[0]["winner"]
            # oyuncunun gördüğü her durumda yalnız kendi eli
            for (_, states), seat in zip(res, (0, 2, 3)):
                for st in states:
                    assert st["your_index"] == seat
            for ws in (a, b, c):
                await ws.close()

        try:
            _serve(main, session, "testp4")
        finally:
            os.environ.pop("DOMINO_RECORD_PATH", None)
            os.environ.pop("DOMINO_BOT", None)
        recs = load_records(path)
        assert len(recs) == 1 and replay(recs[0]).ok
        meta = recs[0].meta
        assert meta["human_seats"] == [0, 2, 3] and meta["bot_takeover"] == [] and meta["team_full_info"] is False


def test_DM11b_private_table_two_humans():
    try:
        import uvicorn  # noqa: F401
        import websockets
    except ImportError as ex:
        raise unittest.SkipTest(f"uvicorn/websockets yok: {ex}")
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "p2.jsonl")
        os.environ["DOMINO_RECORD_PATH_2P"] = path
        import main

        async def session(port):
            uri = f"ws://127.0.0.1:{port}/ws/"
            a = await websockets.connect(uri + "Ayla?create=2")
            ja = json.loads(await a.recv())
            assert ja["num_players"] == 2 and ja["seat"] == 0
            b = await websockets.connect(uri + "Bora?code=" + ja["code"])
            jb = json.loads(await b.recv())
            assert jb["seat"] == 1
            await a.send(json.dumps({"type": "start"}))
            fa = await _recv_type(a, ("game_state",))
            fb = await _recv_type(b, ("game_state",))
            assert fa["bot_seats"] == [] and fb["your_index"] == 1 and fa["num_players"] == 2
            over = (await _play_round({"a": a, "b": b}, random.Random(9), {"a": fa, "b": fb}))[0][0]
            assert "Ayla" in over["winner"] and "Bora" in over["winner"] and "Bot" not in over["winner"]
            await a.close()
            await b.close()

        try:
            _serve(main, session, "testp2")
        finally:
            os.environ.pop("DOMINO_RECORD_PATH_2P", None)
        recs = [json.loads(x) for x in open(path, encoding="utf-8")]
        assert len(recs) == 1 and recs[0]["meta"]["human_seats"] == [0, 1]
        replay_2p(recs[0])


def test_DM12_takeover_leave_and_host_handover():
    """Kopan oyuncu süre dolunca bota devredilir, oyun sürer; jetonla dönen koltuğunu geri alır. Lobiden 'leave'
    koltuğu hemen boşaltır; çıkan kurucuysa kuruculuk sıradakine geçer."""
    try:
        import uvicorn  # noqa: F401
        import websockets
    except ImportError as ex:
        raise unittest.SkipTest(f"uvicorn/websockets yok: {ex}")
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "tk.jsonl")
        os.environ["DOMINO_RECORD_PATH"] = path
        os.environ["DOMINO_BOT"] = "ismcts@10"
        import main
        main.roomhub.RECONNECT_GRACE = 30.0                # lobide 'leave' süre beklemeden boşaltmalı

        async def session(port):
            uri = f"ws://127.0.0.1:{port}/ws/"
            # lobi: leave ve kurucu devri
            h = await websockets.connect(uri + "Han?create=4")
            jh = json.loads(await h.recv())
            j = await websockets.connect(uri + "Jale?code=" + jh["code"])
            jj = json.loads(await j.recv())
            k = await websockets.connect(uri + "Kaan?code=" + jh["code"])
            json.loads(await k.recv())
            await k.send(json.dumps({"type": "leave"}))
            lj = await _recv_type(j, ("lobby",))
            while sum(1 for s in lj["seats"] if s["name"]) != 2:
                lj = await _recv_type(j, ("lobby",))
            await h.send(json.dumps({"type": "leave"}))
            lj = await _recv_type(j, ("lobby",))
            while not lj["is_host"]:
                lj = await _recv_type(j, ("lobby",))
            assert lj["your_seat"] == jj["seat"] and [s["name"] for s in lj["seats"] if s["name"]] == ["Jale"]
            await j.send(json.dumps({"type": "leave"}))
            await asyncio.sleep(0.3)
            assert jh["code"] not in main.rooms                  # herkes çıktı: masa silindi
            main.roomhub.RECONNECT_GRACE = 0.4

            # oyun: A kurar, B partner; B kopar → süre dolunca bot oynar, A turu bitirir
            a = await websockets.connect(uri + "Ayla?create=4")
            ja = json.loads(await a.recv())
            b = await websockets.connect(uri + "Bora?code=" + ja["code"])
            jb = json.loads(await b.recv())
            await a.send(json.dumps({"type": "start"}))
            await _recv_type(b, ("game_state",))
            await b.close()
            left = await _recv_type(a, ("player_left",))
            assert left["seat"] == 2 and not left.get("bot")
            left2 = await _recv_type(a, ("player_left",))
            assert left2["bot"] and left2["seat"] == 2
            st = await _recv_type(a, ("game_state",))
            assert 2 in st["bot_seats"]
            over = (await _play_round({"a": a}, random.Random(2), {"a": st}))[0][0]
            assert over["type"] == "game_over"
            # B jetonla döner: koltuğu geri alır
            b2 = await websockets.connect(uri + "Bora?token=" + jb["token"])
            j2 = json.loads(await b2.recv())
            assert j2["resumed"] and j2["seat"] == 2 and j2["private"]
            st2 = await _recv_type(b2, ("game_state",))
            assert st2["bot_seats"] == [1, 3] and st2["your_index"] == 2
            await _recv_type(b2, ("game_over",))
            st_a = await _recv_type(a, ("game_state",))
            assert st_a["bot_seats"] == [1, 3]
            # oyundan bilerek çıkan: yerine hemen bot (süre beklenmez)
            main.roomhub.RECONNECT_GRACE = 60.0
            await a.send(json.dumps({"type": "rematch"}))
            await _recv_type(b2, ("game_started",))
            await b2.send(json.dumps({"type": "leave"}))
            left3 = await _recv_type(a, ("player_left",))
            assert left3["bot"] and left3["seat"] == 2
            await a.close()
            await b2.close()

        try:
            _serve(main, session, "testtk")
        finally:
            os.environ.pop("DOMINO_RECORD_PATH", None)
            os.environ.pop("DOMINO_BOT", None)
            main.roomhub.RECONNECT_GRACE = 60.0
        recs = load_records(path)
        assert recs and recs[0].meta["bot_takeover"] == [2] and recs[0].meta["human_seats"] == [0, 2]
        assert all(replay(r).ok for r in recs)


def test_DM13_manual_draw_one_by_one():
    """2 kişilikte insan bazardan elle, tek tek çeker: motor zorunlu çekişi (R-21) yapmış olsa da taşlar
    oyuncu dokundukça eline geçer; o sırada hamle yok, rakip yalnız sayıyı görür; gelen taşlar bazar sırasıyla."""
    rng = random.Random(13)
    found = 0
    for s in range(40):
        g = DemoGame(seed=f"dm13:{s}", record_to="", players=2, human_seats=[0, 1])
        g.start_round()
        while not g.round_over:
            p = g.round.current_player
            if g.must_draw(p):
                found += 1
                q = list(g.pending[p])
                assert set(q) <= set(g.round.hand(p))                 # motor taşları zaten ele koydu
                bone0 = g.state_for(p, {})["boneyard_size"]
                try:
                    g.human_move(p, move_to_dict(g.round.legal_moves()[0]))
                    raise AssertionError("çekmeden hamle kabul edildi")
                except IllegalMove:
                    pass
                for i, t in enumerate(q):
                    st, other = g.state_for(p, {}), g.state_for(1 - p, {})
                    assert st["must_draw"] and st["legal_moves"] == [] and not st["is_your_turn"]
                    assert t not in map(tuple, st["your_hand"])
                    assert other["hand_sizes"] == st["hand_sizes"] and not other["must_draw"]
                    assert st["boneyard_size"] == bone0 - i
                    assert g.draw_one(p) == t                          # bazar sırası
                    assert t in map(tuple, g.state_for(p, {})["your_hand"])
                st = g.state_for(p, {})
                assert not st["must_draw"] and st["legal_moves"] and st["hand_sizes"][p] == len(g.round.hand(p))
                try:
                    g.draw_one(p)
                    raise AssertionError("bekleyen yokken çekildi")
                except ValueError:
                    pass
            g.human_move(p, human_choice(g, rng))
        replay_2p(g.records[-1])                                       # kayıt motorla birebir
    assert found > 0
    # bot koltuğu beklemez; devralınan koltuğun yarım çekişini bot tamamlar
    g = DemoGame(seed="dm13t", record_to="", players=2, human_seats=[0, 1])
    for _ in range(30):
        g.start_round()
        while not g.round_over and not g.pending:
            g.human_move(g.round.current_player, human_choice(g, rng))
        if g.pending:
            break
    p = next(iter(g.pending))
    n = len(g.pending[p])
    g.take_over(p)
    assert not g.pending and g.draws == [(p, n)] and g.state_for(p, {})["hand_sizes"][p] == len(g.round.hand(p))
    g.bot_step()
    g1 = DemoGame(seed="dm13b", record_to="", players=2)
    for _ in range(10):
        g1.start_round()
        while not g1.round_over:
            if g1.round.current_player == 1:
                g1.bot_step()
                assert 1 not in g1.pending
            else:
                g1.human_move(0, human_choice(g1, rng))


# ── T-DM14 yapay zekâ seviyeleri (A-12) ─────────────────────

def test_DM14_levels_map_and_play():
    from domino.arena import l1_deal, play_round
    assert os.path.isfile(game.MODEL_PATH)
    assert set(game.LEVELS) == {"kolay", "orta", "zor", "usta"}
    assert game.level_bot("kolay", 4) == "greedy"
    assert game.level_bot("orta", 4).startswith("dmc:") and game.level_bot("orta", 4).endswith("E-04r_l1.npz")
    assert game.level_bot("zor", 4) == game.DEFAULT_BOT
    assert game.level_bot("usta", 4).startswith("hyb-") and ":net=" in game.level_bot("usta", 4)
    assert game.level_bot("orta", 2) is None and game.level_bot("yok", 4) is None and game.level_bot(None, 4) is None
    assert DemoGame(seed="lv", players=4, bot=game.level_bot("orta", 4)).bot == game.LEVELS["orta"]
    assert DemoGame(seed="lv", players=2, bot=game.level_bot("orta", 2)).bot == game.DEFAULT_BOT_2P
    for lv, spec in game.LEVELS.items():
        if lv == "zor":
            spec = "ismcts-rand@20"                 # hız için; aynı aile
        if lv == "usta":
            spec = spec.replace("@200", "@20")
        rnd = l1_deal(3, 0)
        play_round(rnd, [make_agent(spec, f"lv:{lv}:{k}") for k in range(4)])
        assert rnd.is_over, lv


def test_DM14b_private_table_level_websocket():
    try:
        import uvicorn  # noqa: F401
        import websockets
    except ImportError as ex:
        raise unittest.SkipTest(f"uvicorn/websockets yok: {ex}")
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "lv.jsonl")
        os.environ["DOMINO_RECORD_PATH"] = path
        import main

        async def session(port):
            uri = f"ws://127.0.0.1:{port}/ws/"
            # bilinmeyen seviye → varsayılan (zor)
            x = await websockets.connect(uri + "Xan?create=4&level=imkansiz")
            json.loads(await x.recv())
            assert (await _recv_type(x, ("lobby",)))["level"] == "zor"
            await x.close()
            # 2 kişide seviye yok
            y = await websockets.connect(uri + "Yus?create=2&level=orta")
            json.loads(await y.recv())
            assert (await _recv_type(y, ("lobby",)))["level"] is None
            await y.close()
            a = await websockets.connect(uri + "Ayla?create=4&level=orta")
            ja = json.loads(await a.recv())
            assert ja["seat"] == 0
            la = await _recv_type(a, ("lobby",))
            assert la["level"] == "orta"
            b = await websockets.connect(uri + "Bora?code=" + ja["code"])
            jb = json.loads(await b.recv())
            assert jb["seat"] == 2 and (await _recv_type(b, ("lobby",)))["level"] == "orta"
            await a.send(json.dumps({"type": "start"}))
            fa = await _recv_type(a, ("game_state",))
            fb = await _recv_type(b, ("game_state",))
            assert fa["bot_seats"] == [1, 3]
            await _play_round({"a": a, "b": b}, random.Random(14), {"a": fa, "b": fb})
            await a.close()
            await b.close()

        try:
            _serve(main, session, "testlv")
        finally:
            os.environ.pop("DOMINO_RECORD_PATH", None)
        recs = load_records(path)
        assert len(recs) == 1 and replay(recs[0]).ok
        assert recs[0].meta["bots"] == game.LEVELS["orta"]


def test_DM15_auto_room_level_matchmaking():
    try:
        import uvicorn  # noqa: F401
        import websockets
    except ImportError as ex:
        raise unittest.SkipTest(f"uvicorn/websockets yok: {ex}")
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "alv.jsonl")
        os.environ["DOMINO_RECORD_PATH"] = path
        import main

        async def session(port):
            uri = f"ws://127.0.0.1:{port}/ws/"
            a = await websockets.connect(uri + "Ayla?level=orta")
            ja = json.loads(await a.recv())
            assert ja["slot"] == 0 and ja["waiting"] and ja["level"] == "orta"
            assert main.waiting_rooms == {"orta": ja["room_id"]}
            # farklı seviye: aynı odaya düşmez, kendi kuyruğunda bekler
            u = await websockets.connect(uri + "Ugur?level=usta")
            ju = json.loads(await u.recv())
            assert ju["slot"] == 0 and ju["room_id"] != ja["room_id"] and ju["level"] == "usta"
            # seviyesiz gelen varsayılan (zor) kuyruğuna
            z = await websockets.connect(uri + "Zeyn")
            jz = json.loads(await z.recv())
            assert jz["slot"] == 0 and jz["level"] == "zor" and set(main.waiting_rooms) == {"orta", "usta", "zor"}
            # bekleyen vazgeçer: kuyruktan düşer
            await u.close()
            await z.close()
            await asyncio.sleep(0.3)
            assert set(main.waiting_rooms) == {"orta"}
            b = await websockets.connect(uri + "Bora?level=orta")
            jb = json.loads(await b.recv())
            assert jb["slot"] == 1 and jb["room_id"] == ja["room_id"] and jb["level"] == "orta"
            assert not main.waiting_rooms
            fa = await _recv_type(a, ("game_state",))
            fb = await _recv_type(b, ("game_state",))
            await _play_round({"a": a, "b": b}, random.Random(15), {"a": fa, "b": fb})
            await a.close()
            await b.close()

        try:
            _serve(main, session, "testalv")
        finally:
            os.environ.pop("DOMINO_RECORD_PATH", None)
        recs = load_records(path)
        assert len(recs) == 1 and replay(recs[0]).ok
        assert recs[0].meta["bots"] == game.LEVELS["orta"]


# ── T-DM16 dil bağımsız alanlar (Ü1) ─────────────────────────

def test_DM16_language_neutral_fields():
    """Arayüz metni kendi dilinde kurar: hatalarda `reason` kodu, tur başında `round_no`/`starter`, tur sonunda
    `round_no`/`points`/`pot_add`/`waiting13`."""
    import main

    sent = []

    class FakeWS:
        async def send_text(self, s):
            sent.append(json.loads(s))

    old = main.domino_session.START_DELAY
    main.domino_session.START_DELAY = 0
    try:
        with tempfile.TemporaryDirectory() as d:
            os.environ["DOMINO_RECORD_PATH"] = os.path.join(d, "x.jsonl")
            room = main.GameRoom("t16", seed="dm16")
            room.human_slots = {0: FakeWS(), 1: FakeWS()}
            room.human_names = {0: "A", 1: "B"}
            asyncio.run(room.start_game())
            st = next(m for m in sent if m["type"] == "game_started")
            assert st["round_no"] == room.game.match.round_no and st["starter"] == room.game.round.starter
            g = room.game
            rng = random.Random(16)
            while not g.round_over:
                p = g.round.current_player
                slot = 0 if p == 0 else 1
                other = 1 - slot
                sent.clear()
                asyncio.run(room.handle_human_move(other, {"is_pass": True}))     # sıra onda değil
                assert sent[-1]["type"] == "error" and sent[-1]["reason"] == "not_turn"
                if p in HUMAN_SEATS:
                    st = g.state_for(p, {})
                    legal = [tuple(m["tile"]) for m in st["legal_moves"] if not m["is_pass"]]
                    bad = next((t for t in g.round.hand(p) if tuple(t) not in legal), None)
                    if bad is not None:
                        sent.clear()
                        asyncio.run(room.handle_human_move(slot, {"tile": list(bad), "to_left": False, "is_pass": False}))
                        assert sent[-1]["reason"] == "illegal"
                    g.human_move(p, human_choice(g, rng))
                else:
                    g.bot_step()
            msg = g.round_over_message()
            res = g.last_result
            assert msg["round_no"] == g.match.round_no and msg["points"] == res.points
            assert msg["pot_add"] == (res.pot_add if res.winner_team is None else 0)
            w = res.winner_team
            want13 = g.match.pending[w] if w is not None and g.match.pending[w] and not g.match.unlocked[w] else 0
            assert msg["waiting13"] == want13
    finally:
        main.domino_session.START_DELAY = old
        os.environ.pop("DOMINO_RECORD_PATH", None)


# ── T-DM17: takımsız 101 (F-08): 3 kişi bazarlı, 4 kişi herkes kendine ──────────
# T-DM17  DemoGame: 3 kişi (tek-tek ve cüt-cüt) ve 4 kişi takımsız tam maç; insan elle çeker, bot `greedy`;
#         kayıt "np" biçiminde RoundN ile yeniden oynatılır, bağımsız MatchN ile skor aynı; durum yalnız kendi eli,
#         bazar sayısı (3 kişide), teams/draw alanları; tur sonu oyuncu başına sayılan eller.
# T-DM17b WebSocket: create=3&draw=1 ve create=4&teams=0 masaları; lobide seçenekler; seviye takımsızda yok;
#         kurucu başlatır, botlar boş koltukları oynar, tur sonuna kadar oynanır.

from domino.engine import MatchN, RoundN  # noqa: E402


def replay_np(rec: dict) -> RoundN:
    """Takımsız kaydı RoundN'de yeniden oynat: çekişler motorda kendiliğinden, kayıttakiyle aynı olmalı."""
    assert rec["mode"] == "np"
    r = RoundN([[tuple(t) for t in h] for h in rec["initial_hands"]], [tuple(t) for t in rec["initial_boneyard"]],
               rec["starter"], tuple(rec["forced_opening"]) if rec["forced_opening"] else None, draw=rec["draw"])
    for e in [e for e in rec["events"] if not e.get("draw")]:
        r.apply(PASS if e.get("pass") else Move(norm(tuple(e["tile"])), e["side"] if r.board else "R"))
    got = [({"player": e.player, "tile": list(e.tile), "side": e.side} if e.kind == "play"
            else {"player": e.player, e.kind: True}) for e in r.events]
    assert got == rec["events"], "olay dizisi (çekişler dahil) kayıtla aynı değil"
    assert r.result.points == rec["result"]["points"] and r.result.winner_team == rec["result"]["winner_team"]
    return r


def _load_json_lines(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def test_DM17_free_for_all_matches_replay():
    with tempfile.TemporaryDirectory() as d:
        for players, teams, draw in ((3, True, 1), (3, True, 2), (4, False, 2)):
            path = os.path.join(d, f"np{players}{draw}.jsonl")
            rng = random.Random(players * 10 + draw)
            g = DemoGame(seed=f"ffa{players}{draw}", record_to=path, players=players, teams=teams, draw=draw,
                         human_seats=[0])
            assert g.ffa and g.bot == game.DEFAULT_BOT_2P and g.bot_seats == tuple(range(1, players))
            assert isinstance(g.match, MatchN) and g.match.draw == (draw if players == 3 else 2)
            drew_by_hand = 0
            while True:
                g.start_round()
                while not g.round_over:
                    p = g.round.current_player
                    if p in g.bot_seats:
                        g.bot_step()
                    else:
                        st = g.state_for(0, {})
                        assert st["teams"] is False and len(st["hand_sizes"]) == players
                        assert st["boneyard_size"] == (len(g.round.boneyard) + sum(map(len, g.pending.values()))
                                                       if players == 3 else 0)
                        assert sorted(map(tuple, st["your_hand"])) == sorted(g.visible_hand(0))
                        drew_by_hand += len(g.pending.get(0, ()))
                        g.human_move(0, human_choice(g, rng))
                    for _, k in g.draws:
                        assert k == g.draw
                msg = g.round_over_message()
                res = g.last_result
                assert msg["teams"] is False and msg["counted"] == list(res.team_totals) and len(msg["counted"]) == players
                assert len(msg["hands"]) == players and msg["points"] == res.points
                if g.match.winner is not None or g.match.round_no >= 60:
                    break
            assert g.match.winner is not None and "MAÇ BİTTİ" in msg["winner"]
            recs = _load_json_lines(path)
            assert len(recs) == g.match.round_no
            ref = MatchN(g.seed, players, g.draw)                      # bağımsız referans maç
            for rec in recs:
                assert rec["mode"] == "np" and rec["players"] == players and rec["meta"]["human_seats"] == [0]
                r = replay_np(rec)
                ref.new_round()
                ref.apply_result(r.result)
            assert ref.score == g.match.score and ref.winner == g.match.winner
            if players == 3:
                assert drew_by_hand > 0
    for bad in (dict(players=5), dict(players=3, draw=3)):
        try:
            DemoGame(seed="x", record_to="", **bad)
        except ValueError:
            continue
        raise AssertionError(f"geçersiz masa kabul edildi: {bad}")


def test_DM17b_free_for_all_private_tables_websocket():
    try:
        import uvicorn  # noqa: F401
        import websockets
    except ImportError as ex:
        raise unittest.SkipTest(f"uvicorn/websockets yok: {ex}")
    with tempfile.TemporaryDirectory() as d:
        os.environ["DOMINO_RECORD_PATH_NP"] = os.path.join(d, "np.jsonl")
        import main

        async def session(port):
            uri = f"ws://127.0.0.1:{port}/ws/"
            # 3 kişi, tek-tek; seviye istense de takımsızda yok
            a = await websockets.connect(uri + "Ayla?create=3&draw=1&level=usta")
            ja = json.loads(await a.recv())
            assert ja["private"] and ja["seat"] == 0
            la = await _recv_type(a, ("lobby",))
            assert la["num_players"] == 3 and la["teams"] is False and la["draw"] == 1 and la["level"] is None
            assert len(la["seats"]) == 3
            b = await websockets.connect(uri + "Bora?code=" + ja["code"])
            jb = json.loads(await b.recv())
            assert jb["seat"] == 1
            await a.send(json.dumps({"type": "start"}))
            fa = await _recv_type(a, ("game_state",))
            fb = await _recv_type(b, ("game_state",))
            assert fa["num_players"] == 3 and fa["teams"] is False and fa["draw"] == 1 and fa["bot_seats"] == [2]
            assert fa["boneyard_size"] == 7 and len(fa["hand_sizes"]) == 3
            res = await _play_round({"a": a, "b": b}, random.Random(17), {"a": fa, "b": fb})
            over = res[0][0]
            assert over["teams"] is False and len(over["counted"]) == 3 and len(over["hands"]) == 3
            assert over["hands"] == res[1][0]["hands"]
            for _, states in res:                                  # her durumda yalnız kendi eli
                assert all("hands" not in s for s in states)
            room = main.rooms[ja["code"]]
            assert room.game.ffa and room.game.match.players == 3 and room.game.bot == "greedy"
            await a.close()
            await b.close()
            # 4 kişi takımsız: bazar yok, seviye yok; tek insan + 3 bot
            c = await websockets.connect(uri + "Cem?create=4&teams=0&level=usta")      # seviye istense de yok
            jc = json.loads(await c.recv())
            lc = await _recv_type(c, ("lobby",))
            assert lc["num_players"] == 4 and lc["teams"] is False and lc["level"] is None
            for s in (1, 2, 3):
                await c.send(json.dumps({"type": "bot", "seat": s, "on": True}))
            await c.send(json.dumps({"type": "start"}))
            fc = await _recv_type(c, ("game_state",))
            assert fc["teams"] is False and fc["boneyard_size"] == 0 and fc["bot_seats"] == [1, 2, 3]
            (over_c, _), = await _play_round({"c": c}, random.Random(18), {"c": fc})
            assert len(over_c["counted"]) == 4 and over_c["teams"] is False
            assert main.rooms[jc["code"]].game.match.players == 4
            assert main.rooms[jc["code"]].game.bot == "greedy"
            await c.close()
            # takımlı 4 kişilik özel masa eskisi gibi (seviye var)
            e = await websockets.connect(uri + "Ece?create=4&level=kolay")
            json.loads(await e.recv())
            le = await _recv_type(e, ("lobby",))
            assert le["teams"] is True and le["level"] == "kolay"
            await e.close()

        try:
            _serve(main, session, "dm17b")
        finally:
            os.environ.pop("DOMINO_RECORD_PATH_NP", None)
        recs = _load_json_lines(os.path.join(d, "np.jsonl"))
        assert len(recs) == 2 and all(r["mode"] == "np" for r in recs)
        for rec in recs:
            replay_np(rec)


# ── T-DM18: Telefon (365) masası (F-07) ──────────
# T-DM18  TelefonGame: 2/3/4 kişi (takımlı ve takımsız) tam maç; insan elle çeker, bot `telefon-greedy`; kayıt "tel"
#         biçiminde TelefonRound ile yeniden oynatılır (çekişler ve puanlar aynı), bağımsız TelefonMatch ile skor aynı;
#         durumda yalnız kendi el, kollar ve canlı skor; U/D hamlesi sözlükten okunur; genel skor (1 ya da 2).
# T-DM18b WebSocket: create=4&game=telefon&teams=1&knockout=0&dominant=235 lobide; seviye yok; tur sonuna kadar oynanır.

from domino.engine import ALL_TILES  # noqa: E402
from domino.telefon import MultiMove, TelefonMatch, TelefonRound, make_multi  # noqa: E402
import telefon_game  # noqa: E402
from telefon_game import TelefonGame, tel_move_from_dict  # noqa: E402


def replay_tel(rec: dict) -> TelefonRound:
    assert rec["mode"] == "tel"
    r = TelefonRound([[tuple(t) for t in h] for h in rec["initial_hands"]], [tuple(t) for t in rec["initial_boneyard"]],
                     rec["starter"], tuple(rec["forced_opening"]) if rec["forced_opening"] else None,
                     draw=rec["draw"], teams=rec["teams"], knockout=rec["knockout"])
    group = []                                     # birlikte atma: with_next olayları tek hamle
    for e in [e for e in rec["events"] if not e.get("draw")]:
        if e.get("pass"):
            r.apply(PASS)
            continue
        group.append(Move(norm(tuple(e["tile"])), e["side"] if r.board.line else "R"))
        if e.get("with_next"):
            continue
        r.apply(group[0] if len(group) == 1 else make_multi(group))
        group = []
    assert not group
    got = []
    for i, e in enumerate(r.events):
        if e.kind == "play":
            got.append({"player": e.player, "tile": list(e.tile), "side": e.side})
            if i in r.joined:
                got[-1]["with_next"] = True
        else:
            got.append({"player": e.player, e.kind: True})
    assert got == rec["events"], "olay dizisi kayıtla aynı değil"
    assert [list(x) for x in r.plays] == rec["plays"]
    assert r.result.points == rec["result"]["points"] and r.result.winner == rec["result"]["winner"]
    assert list(r.result.side_points) == rec["result"]["side_points"]
    return r


def test_DM18_telefon_matches_replay():
    assert tel_move_from_dict({"tile": [3, 1], "side": "U", "is_pass": False}, False) == Move((1, 3), "U")
    assert tel_move_from_dict({"tile": [3, 1], "to_left": True, "is_pass": False}, False) == Move((1, 3), "L")
    try:
        tel_move_from_dict({"tile": [3, 1], "side": "X", "is_pass": False}, False)
    except ValueError:
        pass
    else:
        raise AssertionError("bilinmeyen kol kabul edildi")
    mm = tel_move_from_dict({"tile": [1, 1], "side": "R", "is_pass": False,
                             "parts": [{"tile": [1, 1], "side": "R"}, {"tile": [4, 4], "side": "L"}]}, False)
    assert mm == MultiMove((Move((4, 4), "L"), Move((1, 1), "R")))
    try:
        tel_move_from_dict({"tile": [1, 1], "side": "R", "is_pass": False, "parts": [{"tile": [1, 1], "side": "R"}]}, False)
    except ValueError:
        pass
    else:
        raise AssertionError("tek parçalı birlikte atma kabul edildi")
    multis = 0
    with tempfile.TemporaryDirectory() as d:
        for players, teams, draw in ((2, False, 1), (3, False, 2), (4, True, 2), (4, False, 2)):
            path = os.path.join(d, f"tel{players}{int(teams)}.jsonl")
            rng = random.Random(players * 10 + draw + teams)
            g = TelefonGame(seed=f"tel{players}{teams}", record_to=path, players=players, teams=teams, draw=draw,
                            human_seats=[0])
            assert g.bot == "telefon-greedy" and g.match.nsides == (2 if teams else players)
            while True:
                g.start_round()
                while not g.round_over:
                    p = g.round.current_player
                    if p in g.bot_controlled():
                        g.bot_step()
                        continue
                    while g.must_draw(p):
                        g.draw_one(p)
                    st = g.state_for(p, {})
                    assert st["game"] == "telefon" and st["teams"] is teams and len(st["hand_sizes"]) == players
                    assert sorted(map(tuple, st["your_hand"])) == sorted(g.visible_hand(p))
                    live = [a + b for a, b in zip(g.match.score, g.round.side_points)]
                    assert st["match"]["score"] == live and st["round_points"] == list(g.round.side_points)
                    if st["spinner_open"]:
                        assert set(st["ends"]) == {"L", "R", "U", "D"}
                    together = [x for x in st["legal_moves"] if x.get("parts")]
                    for x in together:                     # birlikte atma yalnız çiftler, ayrı kollar, puanlı
                        assert len(x["parts"]) >= 2 and all(y["tile"][0] == y["tile"][1] for y in x["parts"])
                        assert len({y["side"] for y in x["parts"]}) == len(x["parts"])
                    mv = rng.choice(together) if together and rng.random() < 0.7 else rng.choice(st["legal_moves"])
                    if mv.get("parts"):
                        multis += 1
                        n0 = len(g.round.plays)
                        g.human_move(p, mv)
                        assert len(g.round.plays) == n0 + 1 and g.last_points > 0   # tek kez, son toplam
                        continue
                    g.human_move(p, mv)
                msg = g.round_over_message()
                assert msg["game"] == "telefon" and len(msg["counted"]) == g.match.nsides
                if g.match.winner is not None:
                    break
            assert sum(g.series) == g.match.series_points in (1, 2)
            assert "MAÇ BİTTİ" in msg["winner"] and msg["series"] == g.series
            recs = _load_json_lines(path)
            multis += sum(1 for rec in recs for e in rec["events"] if e.get("with_next"))   # botlarınkiler de
            ref = TelefonMatch(g.seed, players, teams=teams, draw=g.draw)
            for rec in recs:
                r = replay_tel(rec)
                ref.new_round()
                ref.apply_result(r.result)
            assert ref.score == g.match.score and ref.winner == g.match.winner
    assert multis > 0, "birlikte atma hiç denenmedi"
    # insan birlikte atar (kullanıcının örneği): sunucu `parts`ı okur, tek kez 10 yazar, yayında parçalar ve puan
    from domino.telefon import TelBoard
    g = TelefonGame(seed="multi", record_to="", players=2, teams=False, draw=1, human_seats=[0])
    g.start_round()
    r = g.round
    rest = [t for t in ALL_TILES if t not in {(1, 1), (4, 4), (2, 3), (0, 6), (2, 5), (3, 5), (3, 4), (3, 6), (0, 5), (5, 6), (1, 6)}]
    r._hands = [{(1, 1), (4, 4), (2, 3)}, {(0, 6), (2, 5), (3, 5)}]
    r.boneyard = rest[:4]
    r.board = TelBoard(line=[(4, 3), (3, 6), (6, 0), (0, 5), (5, 6), (6, 1)])
    r.current_player = 0
    g.pending.clear()
    st = g.state_for(0, {})
    together = [x for x in st["legal_moves"] if x.get("parts")]
    assert together == [{"tile": [4, 4], "side": "L", "to_left": True, "is_pass": False,
                         "parts": [{"tile": [4, 4], "side": "L"}, {"tile": [1, 1], "side": "R"}]}]
    mv = g.human_move(0, {"tile": [1, 1], "side": "R", "is_pass": False,
                          "parts": [{"tile": [1, 1], "side": "R"}, {"tile": [4, 4], "side": "L"}]})
    assert g.last_points == 10 and r.plays == [(0, 10)] and r.hand(0) == ((2, 3),)
    d = g.move_dict(mv)
    assert d["points"] == 10 and [x["tile"] for x in d["parts"]] == [[4, 4], [1, 1]]
    assert g.public_match()["score"][0] == 10


def test_DM18b_telefon_private_table_websocket():
    try:
        import uvicorn  # noqa: F401
        import websockets
    except ImportError as ex:
        raise unittest.SkipTest(f"uvicorn/websockets yok: {ex}")
    with tempfile.TemporaryDirectory() as d:
        os.environ["DOMINO_RECORD_PATH_TEL"] = os.path.join(d, "tel.jsonl")
        import main
        from domino_session import DominoRoom
        assert DominoRoom("x", game="telefon").game_type == "101"          # otomatik eşleşme yalnız 101
        assert DominoRoom("x", private=True, game="telefon").game_type == "telefon"
        assert DominoRoom("x", private=True, game="telefon", players=3, draw="1").draw == 1
        assert DominoRoom("x", private=True, game="telefon", players=2, draw="1").draw == 1

        async def session(port):
            uri = f"ws://127.0.0.1:{port}/ws/"
            a = await websockets.connect(uri + "Ayla?create=4&game=telefon&knockout=0&dominant=235&level=usta")
            ja = json.loads(await a.recv())
            la = await _recv_type(a, ("lobby",))
            assert la["game"] == "telefon" and la["teams"] is True and la["knockout"] is False and la["dominant"] == 235
            assert la["level"] is None
            for s in (1, 2, 3):
                await a.send(json.dumps({"type": "bot", "seat": s, "on": True}))
            await a.send(json.dumps({"type": "start"}))
            fa = await _recv_type(a, ("game_state",))
            assert fa["game"] == "telefon" and fa["boneyard_size"] == 0 and fa["bot_seats"] == [1, 2, 3]
            (over, states), = await _play_round({"a": a}, random.Random(18), {"a": fa})
            assert over["game"] == "telefon" and len(over["counted"]) == 2 and "round_points" in over
            assert all("hands" not in s for s in states)
            room = main.rooms[ja["code"]]
            assert isinstance(room.game, TelefonGame) and room.game.match.dominant == 235 and not room.game.knockout
            await a.close()
            # otomatik eşleşme Telefon değil: game=telefon yok sayılır (yalnız özel masa)
            b = await websockets.connect(uri + "Bora?mode=2&game=telefon")
            json.loads(await b.recv())
            sb = await _recv_type(b, ("game_state",))
            assert "game" not in sb
            await b.close()

        try:
            _serve(main, session, "dm18b")
        finally:
            os.environ.pop("DOMINO_RECORD_PATH_TEL", None)
        recs = _load_json_lines(os.path.join(d, "tel.jsonl"))
        assert recs and all(r["mode"] == "tel" for r in recs)
        for rec in recs:
            replay_tel(rec)
