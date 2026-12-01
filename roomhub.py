"""
roomhub.py - oda katmanı (Ü1)
=============================
Oyundan bağımsız: oda, koltuk, davet kodu (F-02), otomatik eşleşme kuyruğu (A-12), yeniden bağlanma (D-32),
kopan/çıkan insanın yerine bot (F-02). Bu dosya hiçbir oyunu içe aktarmaz.

Oyun bu katmana `Room` alt sınıfı olarak takılır (`install(RoomClass)`) ve şu kancaları sağlar:
    start_game()                      yeni oyun/tur başlat, `game_started` True
    game_state_message(slot)          o oyuncuya özel durum (yalnız kendi gözlemi)
    handle_game_message(slot, msg)    oyuna ait mesaj (GAME_MESSAGES türleri: hamle vb.)
    resync(slot)                      yeniden bağlanana son durum
    bot_takes_seat(seat, notice)      kopan/çıkan insanın koltuğunu bot alır (notice: oyunculara duyuru)
    seat_taken_over(seat), release_seat(seat)   koltuk botta mı, insana geri ver
    queue_key(opts), lobby_extra(), join_extra() oyun seçenekleri (ör. domino yapay zekâ seviyesi)
Domino: domino_session.DominoRoom. Oyun değişmeden bu katman test edilir (tests/test_roomhub.py, sahte oyun).
"""

import asyncio
import json
import os
import secrets
import time
import uuid
from typing import Dict, Optional

from fastapi import WebSocket, WebSocketDisconnect

# Kopan insanın koltuğu bu kadar saniye tutulur; istemci `joined.token` ile `/ws/{ad}?token=...` üstünden aynı
# koltuğa döner ve son durumu alır (D-32). Süre dolunca eski davranış: koltuk boşalır, oda boşsa silinir.
RECONNECT_GRACE = float(os.environ.get("DOMINO_RECONNECT_GRACE", "60"))

CODE_ALPHABET = "ABCDEFGHJKMNPQRSTUVWXYZ23456789"   # karışan harf/rakam yok (I, L, O, 0, 1)

# Aktif odalar
rooms: Dict[str, "Room"] = {}
# Bekleyen odalar (dolmamış otomatik oda), oyunun kuyruk anahtarına göre (domino: yapay zekâ seviyesi, A-12):
# anahtar -> oda_id. Aynı anahtarla gelenler eşleşir.
waiting_rooms: Dict[str, str] = {}
# Testler için: yeni odaların maç tohumu (None = rastgele)
ROOM_SEED: Optional[str] = None
# Takılı oyunun oda sınıfı (install)
GameRoom = None


def install(room_class) -> None:
    """Oyunu oda katmanına tak: yeni odalar bu sınıftan kurulur."""
    global GameRoom
    GameRoom = room_class


def new_code() -> str:
    """Özel masa davet kodu (F-02): 5 karakter, açık odalar arasında tek."""
    while True:
        c = "".join(secrets.choice(CODE_ALPHABET) for _ in range(5))
        if c not in rooms:
            return c


def unwait(room_id: str):
    for k in [k for k, v in waiting_rooms.items() if v == room_id]:
        del waiting_rooms[k]


class Room:
    """Oyundan bağımsız oda. Alt sınıf oyun kancalarını sağlar (modül belgesi)."""
    # otomatik odada slot → koltuk (slot 0 → 0, slot 1 → 2: insanlar aynı takım)
    AUTO_SEATS = (0, 2)
    # oyuna ait mesaj türleri (handle_game_message'a gider)
    GAME_MESSAGES: tuple = ()

    def __init__(self, room_id: str, seed: Optional[str] = None, players: int = 4, private: bool = False):
        self.room_id = room_id
        # Özel masa (F-02): davet koduyla girilir, her koltuk insan ya da bot, oturan koltuğunu seçer, kurucu başlatır.
        # Slot (bağlantı kimliği, katılış sırası) koltuktan ayrıdır: oturan koltuk değiştirebilir (seat_of).
        self.private = private
        self.seat_of: Dict[int, int] = {}          # özel masa: slot → koltuk
        self.seat_bot: Dict[int, bool] = {}        # özel masa: boş koltuk bota mı ayrıldı (kurucu seçer)
        self.host: Optional[int] = None            # özel masa: kurucunun slotu
        self.next_slot = 0
        self.seed = seed
        self.players = players                     # 4: 2 insan + 2 bot; 2: 1 insan + 1 bot (otomatik oda)
        self.game = None                           # oyunun kendi nesnesi (alt sınıf kurar)

        self.human_slots: Dict[int, WebSocket] = {}
        self.human_names: Dict[int, str] = {}
        self.tokens: Dict[int, str] = {}           # yeniden bağlanma jetonu (koltuk başına, D-32)
        self.gone: Dict[int, float] = {}           # bağlantısı kopan, koltuğu tutulan slotlar → kopma anı

        self.game_started = False
        self.lock = asyncio.Lock()

    # -- oyun kancaları (alt sınıf)
    @classmethod
    def queue_key(cls, opts: dict) -> str:
        return ""

    def lobby_extra(self) -> dict:
        return {}

    def join_extra(self) -> dict:
        return {}

    async def start_game(self):
        raise NotImplementedError

    def game_state_message(self, for_slot: int) -> dict:
        raise NotImplementedError

    async def handle_game_message(self, slot: int, msg: dict) -> None:
        raise NotImplementedError

    async def resync(self, slot: int):
        raise NotImplementedError

    async def bot_takes_seat(self, seat: int, notice: dict) -> None:
        raise NotImplementedError

    def seat_taken_over(self, seat: int) -> bool:
        return False

    def release_seat(self, seat: int) -> None:
        raise NotImplementedError

    # -- oda
    def is_full(self) -> bool:
        if self.private:
            return False                           # özel masayı kurucu başlatır
        return len(self.human_slots) == (2 if self.players == 4 else 1)

    def player_index(self, slot: int) -> int:
        """Slot 0 → oyuncu indeks 0, slot 1 → oyuncu indeks 2 (2 kişilikte yalnız slot 0). Özel masada seçilen koltuk."""
        if self.private:
            return self.seat_of[slot]
        return self.AUTO_SEATS[slot]

    def seat_names(self) -> Dict[int, str]:
        """Koltuk → insan adı (yalnız oturan insanlar)."""
        return {self.player_index(s): n for s, n in self.human_names.items()}

    # -- özel masa (F-02)
    def seat_order(self) -> tuple:
        return (0, 2, 1, 3) if self.players == 4 else (0, 1)   # gelen önce partner koltuğuna

    def open_seats(self) -> list:
        taken = set(self.seat_of.values())
        return [s for s in self.seat_order() if s not in taken and not self.seat_bot.get(s, False)]

    def add_human(self, name: str) -> int:
        slot = self.next_slot
        self.next_slot += 1
        self.human_names[slot] = name
        self.tokens[slot] = secrets.token_urlsafe(18)
        return slot

    def free_slot(self, slot: int) -> None:
        """Özel masada oyun başlamadan çıkan: koltuk boşalır, kurucuysa kurucu sıradakine geçer."""
        for d in (self.human_slots, self.human_names, self.tokens, self.seat_of, self.gone):
            d.pop(slot, None)
        if self.host == slot:
            self.host = min(self.seat_of) if self.seat_of else None

    def lobby_message(self, slot: int) -> dict:
        occupant = {seat: sl for sl, seat in self.seat_of.items()}
        seats = []
        for s in range(self.players):
            sl = occupant.get(s)
            seats.append({"seat": s, "name": self.human_names.get(sl) if sl is not None else None,
                          "bot": sl is None and self.seat_bot.get(s, False),
                          "away": sl is not None and sl in self.gone,
                          "host": sl is not None and sl == self.host})
        return {"type": "lobby", "code": self.room_id, "num_players": self.players,
                "your_seat": self.seat_of.get(slot), "is_host": slot == self.host, "seats": seats,
                **self.lobby_extra()}

    async def send_lobby(self):
        for slot in list(self.human_slots):
            await self.send_to(slot, self.lobby_message(slot))

    async def handle_seat(self, slot: int, seat) -> None:
        if not self.private or self.game_started:
            await self.send_to(slot, {"type": "error", "reason": "seat_locked", "message": "Oyun başladı, koltuk değişmez."})
            return
        if seat not in self.open_seats():
            await self.send_to(slot, {"type": "error", "reason": "seat_taken", "message": "Bu koltuk boş değil."})
            return
        self.seat_of[slot] = seat
        await self.send_lobby()

    async def handle_bot_toggle(self, slot: int, seat, on) -> None:
        if not self.private or self.game_started or slot != self.host:
            await self.send_to(slot, {"type": "error", "reason": "not_host_seats", "message": "Koltukları yalnız masayı kuran ayarlar."})
            return
        if seat not in range(self.players) or seat in self.seat_of.values():
            await self.send_to(slot, {"type": "error", "reason": "seat_occupied", "message": "Dolu koltuk bota verilemez."})
            return
        self.seat_bot[seat] = bool(on)
        await self.send_lobby()

    async def handle_start(self, slot: int) -> None:
        if not self.private or slot != self.host:
            await self.send_to(slot, {"type": "error", "reason": "not_host_start", "message": "Oyunu masayı kuran başlatır."})
            return
        if not self.game_started:
            await self.start_game()

    async def broadcast(self, message: dict):
        data = json.dumps(message, ensure_ascii=False)
        for ws in list(self.human_slots.values()):
            try:
                await ws.send_text(data)
            except Exception:
                pass

    async def send_to(self, slot: int, message: dict):
        ws = self.human_slots.get(slot)
        if ws:
            try:
                await ws.send_text(json.dumps(message, ensure_ascii=False))
            except Exception:
                pass

    async def send_states(self):
        for slot in list(self.human_slots):
            await self.send_to(slot, self.game_state_message(slot))


def find_seat(token: Optional[str]):
    """Jetonun tuttuğu koltuk: (oda_id, oda, slot) ya da None."""
    if not token:
        return None
    for rid, room in rooms.items():
        for slot, tok in room.tokens.items():
            if secrets.compare_digest(tok, token):
                return rid, room, slot
    return None


async def expire_seat(room_id: str, slot: int, gone_at: float):
    """Süre dolduğunda hâlâ dönmemişse koltuğu bırak; odada kimse kalmadıysa odayı sil."""
    await asyncio.sleep(RECONNECT_GRACE)
    room = rooms.get(room_id)
    if room is None or room.gone.get(slot) != gone_at:
        return                                     # döndü ya da oda zaten yok
    if room.private:
        room.gone.pop(slot, None)
        if not room.game_started:                  # lobide dönmeyen: koltuk boşalır
            room.free_slot(slot)
            if not room.seat_of:
                rooms.pop(room_id, None)
            else:
                await room.send_lobby()
        elif not room.human_slots and not room.gone:
            rooms.pop(room_id, None)               # masada kimse kalmadı
        else:
            await take_over(room, slot)            # jeton kalır: dönen koltuğunu geri alır
        return
    room.gone.pop(slot, None)
    room.tokens.pop(slot, None)
    if not room.human_slots:
        rooms.pop(room_id, None)
        unwait(room_id)


async def take_over(room: Room, slot: int):
    """Özel masada dönmeyen (ya da çıkan) oyuncunun koltuğunu bot oynar (F-02); yalnız o koltuğun gözlemiyle."""
    seat = room.player_index(slot)
    async with room.lock:
        await room.bot_takes_seat(seat, {"type": "player_left", "slot": slot, "seat": seat, "bot": True,
                                         "message": f"{room.human_names.get(slot, '')} yerine yapay zekâ oynuyor."})


async def serve(ws: WebSocket, player_name: str, token: Optional[str] = None, mode: Optional[str] = None,
                create: Optional[str] = None, code: Optional[str] = None, opts: Optional[dict] = None):
    """WebSocket bağlantısı: jetonla dönüş, özel masa kur/katıl, otomatik eşleşme; sonra mesaj döngüsü."""
    opts = opts or {}
    await ws.accept()

    seat = find_seat(token)
    if seat is not None:
        # Yeniden bağlanma (D-32): aynı oda, aynı koltuk. Eski bağlantı hâlâ açıksa (sayfa yenileme) kapatılır.
        room_id, room, slot = seat
        old = room.human_slots.get(slot)
        room.human_slots[slot] = ws
        room.gone.pop(slot, None)
        if old is not None and old is not ws:
            try:
                await old.close(code=4000)
            except Exception:
                pass
        await ws.send_text(json.dumps({
            "type":    "joined",
            "room_id": room_id,
            "slot":    slot,
            "token":   room.tokens[slot],
            "resumed": True,
            "message": "Yeniden bağlandın.",
            "waiting": not room.is_full() and not room.game_started,
            "num_players": room.players,
            "seat": room.player_index(slot),
            "private": room.private,
            "code": room.room_id if room.private else None,
        }, ensure_ascii=False))
        seat_no = room.player_index(slot)
        if room.private and room.game is not None and room.seat_taken_over(seat_no):
            async with room.lock:                  # koltuk yeniden insanın (bot devralmıştı)
                room.release_seat(seat_no)
            for other in list(room.human_slots):
                if other != slot:
                    await room.send_to(other, room.game_state_message(other))
        async with room.lock:
            await room.resync(slot)
        if room.private and not room.game_started:
            await room.send_lobby()
        for other in list(room.human_slots):
            if other != slot:
                await room.send_to(other, {"type": "player_back", "slot": slot, "seat": room.player_index(slot),
                                           "message": f"{room.human_names.get(slot, '')} geri döndü."})
        if room.is_full() and not room.game_started:
            async with room.lock:
                if not room.game_started:
                    await room.start_game()
        await _message_loop(ws, room, room_id, slot, player_name)
        return

    # Özel masa (F-02): create=2|4 kurar (kurucu 0. koltukta), code=KOD katılır (ilk boş koltuğa, sonra seçer)
    if create in ("2", "4") or code is not None:
        if create in ("2", "4"):
            room_id = new_code()
            room = GameRoom(room_id, seed=ROOM_SEED, players=int(create), private=True, **opts)
            rooms[room_id] = room
            slot = room.add_human(player_name)
            room.seat_of[slot] = 0
            room.host = slot
        else:
            room_id = code.strip().upper()
            room = rooms.get(room_id)
            reason = None
            if room is None or not room.private:
                reason, text = "no_room", "Bu kodla masa bulunamadı."
            elif room.game_started:
                reason, text = "started", "Bu masada oyun başladı."
            elif not room.open_seats():
                reason, text = "full", "Masa dolu."
            if reason:
                await ws.send_text(json.dumps({"type": "error", "fatal": True, "reason": reason, "message": text},
                                              ensure_ascii=False))
                await ws.close(code=4001)
                return
            slot = room.add_human(player_name)
            room.seat_of[slot] = room.open_seats()[0]
        room.human_slots[slot] = ws
        await ws.send_text(json.dumps({
            "type": "joined", "room_id": room_id, "slot": slot, "token": room.tokens[slot], "resumed": False,
            "message": f"Masa {room_id}", "num_players": room.players, "waiting": True,
            "seat": room.player_index(slot), "private": True, "code": room_id,
        }, ensure_ascii=False))
        await room.send_lobby()
        await _message_loop(ws, room, room_id, slot, player_name)
        return

    # Oda bul veya oluştur. mode=2: tek insan + bot, bekleme yok (2 kişilik)
    key = GameRoom.queue_key(opts)
    if mode == "2":
        room_id = str(uuid.uuid4())[:8]
        room = GameRoom(room_id, seed=ROOM_SEED, players=2)
        rooms[room_id] = room
        slot = 0
    elif waiting_rooms.get(key) in rooms:
        room_id = waiting_rooms.pop(key)
        room    = rooms[room_id]
        slot    = 1
    else:
        room_id      = str(uuid.uuid4())[:8]
        room         = GameRoom(room_id, seed=ROOM_SEED, **opts)
        rooms[room_id] = room
        slot         = 0
        waiting_rooms[key] = room_id

    room.human_slots[slot] = ws
    room.human_names[slot] = player_name
    room.tokens[slot] = secrets.token_urlsafe(18)

    await ws.send_text(json.dumps({
        "type":    "joined",
        "room_id": room_id,
        "slot":    slot,
        "token":   room.tokens[slot],
        "resumed": False,
        "message": (f"Odaya katıldın! Sen Oyuncu {room.player_index(slot) + 1} (Takım A) olacaksın." if room.players == 4
                    else "2 kişilik oyun: sen ve yapay zekâ."),
        "num_players": room.players,
        "waiting": not room.is_full(),
        "seat": room.player_index(slot),
        "private": False,
        **room.join_extra(),
    }, ensure_ascii=False))

    if room.is_full() and not room.game_started:
        if room.players == 4:
            await room.broadcast({
                "type":    "room_full",
                "message": f"Oda doldu! {room.human_names[0]} ve {room.human_names[1]} hazır. Oyun başlıyor...",
            })
            await asyncio.sleep(1)
        async with room.lock:
            if not room.game_started:
                await room.start_game()

    await _message_loop(ws, room, room_id, slot, player_name)


async def _message_loop(ws: WebSocket, room: Room, room_id: str, slot: int, player_name: str):
    left = False
    try:
        while True:
            data = await ws.receive_text()
            msg  = json.loads(data)

            if msg.get("type") in ("seat", "bot", "start"):      # özel masa lobisi (F-02)
                async with room.lock:
                    if msg["type"] == "seat":
                        await room.handle_seat(slot, msg.get("seat"))
                    elif msg["type"] == "bot":
                        await room.handle_bot_toggle(slot, msg.get("seat"), msg.get("on", True))
                    else:
                        await room.handle_start(slot)
            elif msg.get("type") == "leave":                    # bilerek çıkış: koltuk beklenmez
                left = True
                break

            if msg.get("type") in room.GAME_MESSAGES:            # oyuna ait (domino: hamle, yeni tur, çekiş)
                async with room.lock:
                    await room.handle_game_message(slot, msg)

            elif msg.get("type") == "ping":
                await ws.send_text(json.dumps({"type": "pong"}))

    except Exception as ex:
        if not isinstance(ex, WebSocketDisconnect):
            print(f"[WS] Hata: {ex}")
    await _drop(ws, room, room_id, slot, player_name, left)


async def _drop(ws: WebSocket, room: Room, room_id: str, slot: int, player_name: str, left: bool = False):
    """Bağlantı koptu: yalnız koltuktaki bağlantı buysa (yenisi gelmediyse) koltuk RECONNECT_GRACE sn tutulur."""
    if room.human_slots.get(slot) is not ws:
        return                                     # yerine yeni bağlantı geldi (yeniden bağlanma)
    room.human_slots.pop(slot, None)
    if room.private:
        if left and not room.game_started:         # lobiden çıktı: koltuk hemen boşalır
            room.free_slot(slot)
            if not room.seat_of:
                rooms.pop(room_id, None)
            else:
                await room.send_lobby()
            return
        if left and not room.human_slots and not room.gone:
            rooms.pop(room_id, None)               # son insan masadan çıktı
            return
        if left:                                   # oyundan çıktı: yerine hemen bot
            room.gone.pop(slot, None)
            await take_over(room, slot)
            return
        gone_at = time.monotonic()
        room.gone[slot] = gone_at
        if room.game_started:
            await room.broadcast({"type": "player_left", "slot": slot, "seat": room.player_index(slot),
                                  "grace": RECONNECT_GRACE,
                                  "message": f"{player_name} bağlantısı koptu, bekleniyor..."})
        else:
            await room.send_lobby()
        asyncio.create_task(expire_seat(room_id, slot, gone_at))   # özel masa: lobide boşalır, oyunda bot devralır
        return
    if not room.game_started:
        # oyun başlamadan çıkan (bekleme odası): koltuk tutulmaz, eski davranış. Tutulsaydı sonraki gelen
        # yarım odaya düşüp başlamayan oyunda beklerdi.
        room.tokens.pop(slot, None)
        room.human_names.pop(slot, None)
        if not room.human_slots:
            rooms.pop(room_id, None)
            unwait(room_id)
        return
    gone_at = time.monotonic()
    room.gone[slot] = gone_at
    await room.broadcast({
        "type":    "player_left",
        "slot":    slot,
        "grace":   RECONNECT_GRACE,
        "message": f"{player_name} bağlantısı koptu, bekleniyor...",
    })
    asyncio.create_task(expire_seat(room_id, slot, gone_at))
