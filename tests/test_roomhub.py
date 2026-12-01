"""
Oda katmanı testleri (Ü1): roomhub.py oyundan bağımsız; burada dominosuz, sahte bir "sayaç" oyunuyla sınanır.

T-RH1 roomhub.py hiçbir oyunu (game, domino, domino_session) içe aktarmaz.
T-RH2 Özel masa sahte oyunla: kur, kodla katıl, koltuk değiştir, boş koltuğu bota ver, yalnız kurucu başlatır,
      oyun mesajı oyuna gider (GAME_MESSAGES), her oyuncu kendi durumunu alır, oyun seçeneği lobide.
T-RH3 Kopan/çıkan koltuk: jetonla dönüş aynı koltuk (resync), çıkanın yerine bot (bot_takes_seat + duyuru),
      dönen koltuğunu geri alır (release_seat).
T-RH4 Otomatik eşleşme oyunun kuyruk anahtarıyla: aynı anahtar eşleşir, farklı ayrı bekler, vazgeçen düşer.
"""

import ast
import asyncio
import json
import os
import socket
import threading
import time
import unittest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_RH1_roomhub_imports_no_game():
    tree = ast.parse(open(os.path.join(HERE, "roomhub.py"), encoding="utf-8").read())
    mods = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            mods |= {a.name.split(".")[0] for a in n.names}
        elif isinstance(n, ast.ImportFrom):
            mods.add((n.module or "").split(".")[0])
    assert not mods & {"game", "domino", "domino_session", "main"}, mods


def _counter_room_class(roomhub):
    class CounterRoom(roomhub.Room):
        """Sahte oyun: sırası olmayan sayaç; 'inc' sayacı artırır. Bot koltukları kümede."""
        GAME_MESSAGES = ("inc",)

        def __init__(self, room_id, seed=None, players=4, private=False, color=None):
            super().__init__(room_id, seed=seed, players=players, private=private)
            self.color = color
            self.bots = set()
            self.log = []

        @classmethod
        def queue_key(cls, opts):
            return opts.get("color") or "gri"

        def lobby_extra(self):
            return {"color": self.color}

        def join_extra(self):
            return {"color": self.color}

        async def start_game(self):
            self.game = {"n": 0}
            self.game_started = True
            await self.send_states()

        def game_state_message(self, slot):
            return {"type": "state", "n": self.game["n"], "me": self.player_index(slot), "bots": sorted(self.bots)}

        async def handle_game_message(self, slot, msg):
            self.game["n"] += 1
            self.log.append(self.player_index(slot))
            await self.send_states()

        async def resync(self, slot):
            if self.game is not None:
                await self.send_to(slot, {**self.game_state_message(slot), "resync": True})

        async def bot_takes_seat(self, seat, notice):
            self.bots.add(seat)
            await self.broadcast(notice)
            await self.send_states()

        def seat_taken_over(self, seat):
            return seat in self.bots

        def release_seat(self, seat):
            self.bots.discard(seat)

    return CounterRoom


def _serve(session):
    """Sahte oyunu takan küçük FastAPI uygulaması + uvicorn; bitince domino geri takılır."""
    try:
        import uvicorn
        import websockets  # noqa: F401
        from fastapi import FastAPI, WebSocket
    except ImportError as ex:
        raise unittest.SkipTest(f"uvicorn/websockets yok: {ex}")
    import roomhub
    old_cls, old_grace = roomhub.GameRoom, roomhub.RECONNECT_GRACE
    Counter = _counter_room_class(roomhub)
    roomhub.install(Counter)
    roomhub.rooms.clear()
    roomhub.waiting_rooms.clear()
    app = FastAPI()

    @app.websocket("/ws/{name}")
    async def ws_endpoint(ws: WebSocket, name: str, token: str = None, mode: str = None, create: str = None,
                          code: str = None, color: str = None):
        await roomhub.serve(ws, name, token=token, mode=mode, create=create, code=code, opts={"color": color})

    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    th = threading.Thread(target=server.run, daemon=True)
    th.start()
    t0 = time.time()
    while not server.started:
        assert time.time() - t0 < 20, "sunucu başlamadı"
        time.sleep(0.05)
    try:
        return asyncio.run(session(f"ws://127.0.0.1:{port}/ws/", roomhub))
    finally:
        server.should_exit = True
        th.join(10)
        roomhub.install(old_cls)
        roomhub.RECONNECT_GRACE = old_grace
        roomhub.rooms.clear()
        roomhub.waiting_rooms.clear()


async def _recv(ws, types, timeout=10):
    while True:
        m = json.loads(await asyncio.wait_for(ws.recv(), timeout=timeout))
        if m["type"] in types:
            return m


def test_RH2_private_table_with_fake_game():
    import websockets

    async def session(uri, roomhub):
        a = await websockets.connect(uri + "Ayla?create=4&color=mavi")
        ja = json.loads(await a.recv())
        assert ja["private"] and ja["seat"] == 0 and len(ja["code"]) == 5
        la = await _recv(a, ("lobby",))
        assert la["color"] == "mavi" and la["is_host"]
        room = roomhub.rooms[ja["code"]]
        assert type(room).__name__ == "CounterRoom" and room.color == "mavi"
        b = await websockets.connect(uri + "Bora?code=" + ja["code"].lower())
        jb = json.loads(await b.recv())
        assert jb["seat"] == 2                                 # önce partner koltuğu
        await _recv(b, ("lobby",))
        await b.send(json.dumps({"type": "seat", "seat": 1}))
        lb = await _recv(b, ("lobby",))
        assert lb["your_seat"] == 1 and lb["seats"][1]["name"] == "Bora"
        await b.send(json.dumps({"type": "start"}))            # kurucu değil
        assert (await _recv(b, ("error",)))["reason"] == "not_host_start"
        await a.send(json.dumps({"type": "bot", "seat": 3, "on": True}))
        while not (await _recv(a, ("lobby",)))["seats"][3]["bot"]:
            pass
        await a.send(json.dumps({"type": "start"}))
        sa = await _recv(a, ("state",))
        sb = await _recv(b, ("state",))
        assert (sa["me"], sb["me"], sa["n"]) == (0, 1, 0)
        await b.send(json.dumps({"type": "inc"}))              # oyun mesajı oyuna gider
        assert (await _recv(a, ("state",)))["n"] == 1 and room.log == [1]
        await b.send(json.dumps({"type": "seat", "seat": 2}))  # oyun başladı: koltuk değişmez
        assert (await _recv(b, ("error",)))["reason"] == "seat_locked"
        await a.close()
        await b.close()

    _serve(session)


def test_RH3_reconnect_and_bot_takeover_with_fake_game():
    import websockets

    async def session(uri, roomhub):
        roomhub.RECONNECT_GRACE = 30.0
        a = await websockets.connect(uri + "Ayla?create=4")
        ja = json.loads(await a.recv())
        await _recv(a, ("lobby",))
        b = await websockets.connect(uri + "Bora?code=" + ja["code"])
        jb = json.loads(await b.recv())
        await _recv(b, ("lobby",))
        await a.send(json.dumps({"type": "start"}))
        await _recv(a, ("state",))
        await _recv(b, ("state",))
        room = roomhub.rooms[ja["code"]]
        # Bora'nın bağlantısı kopar, jetonla döner: aynı koltuk, son durum (resync)
        await b.close()
        assert (await _recv(a, ("player_left",)))["seat"] == 2
        b2 = await websockets.connect(uri + "Bora?token=" + jb["token"])
        j2 = json.loads(await b2.recv())
        assert j2["resumed"] and j2["seat"] == 2
        assert (await _recv(b2, ("state",)))["resync"]
        assert (await _recv(a, ("player_back",)))["seat"] == 2
        # Bora bilerek çıkar: yerine hemen bot, duyuru
        await b2.send(json.dumps({"type": "leave"}))
        left = await _recv(a, ("player_left",))
        assert left["bot"] and left["seat"] == 2 and room.bots == {2}
        # jetonla döner: koltuk yeniden insanın
        b3 = await websockets.connect(uri + "Bora?token=" + jb["token"])
        assert json.loads(await b3.recv())["seat"] == 2
        await _recv(b3, ("state",))
        assert room.bots == set()
        await a.close()
        await b3.close()

    _serve(session)


def test_RH4_auto_queue_by_game_key():
    import websockets

    async def session(uri, roomhub):
        a = await websockets.connect(uri + "Ayla?color=mavi")
        ja = json.loads(await a.recv())
        assert ja["waiting"] and ja["color"] == "mavi" and roomhub.waiting_rooms == {"mavi": ja["room_id"]}
        u = await websockets.connect(uri + "Ugur?color=sari")
        ju = json.loads(await u.recv())
        assert ju["room_id"] != ja["room_id"] and set(roomhub.waiting_rooms) == {"mavi", "sari"}
        await u.close()
        await asyncio.sleep(0.3)
        assert set(roomhub.waiting_rooms) == {"mavi"} and ju["room_id"] not in roomhub.rooms
        b = await websockets.connect(uri + "Bora?color=mavi")
        jb = json.loads(await b.recv())
        assert jb["room_id"] == ja["room_id"] and jb["slot"] == 1 and not roomhub.waiting_rooms
        sa = await _recv(a, ("state",))
        sb = await _recv(b, ("state",))
        assert (sa["me"], sb["me"]) == (0, 2)
        await a.close()
        await b.close()

    _serve(session)
