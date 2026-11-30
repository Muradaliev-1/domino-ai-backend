"""
main.py - Domino AI Backend
===========================
FastAPI + WebSocket ile gerçek zamanlı domino oyunu. 2 insan (P1, P3 = Takım A) vs 2 bot (P2, P4 = Takım B).

Motor, kurallar ve bot: uygulamanın kendi `domino` paketi (tez reposundan çatallandı, kaynak commit DOMINO_VERSION, A-11).
Oyun mantığı game.py'de (testlenebilir); burada yalnız oda yönetimi ve WebSocket taşıması var.
Bot gizli elleri görmez: yalnız kendi gözlemi + yasal hamleler + public maç durumu (game.bot_decide).

Çalıştırma:
    pip install -r requirements.txt
    uvicorn main:app --host 0.0.0.0 --port 8000

Ortam değişkenleri (isteğe bağlı): DOMINO_BOT (varsayılan: game.DEFAULT_BOT), DOMINO_RECORD_PATH
(varsayılan records/demo.jsonl), DOMINO_BOT_DELAY (bot hamlesinden sonra bekleme, sn, varsayılan 0.8).
"""

import asyncio
import json
import os
import secrets
import time
import uuid
from typing import Dict, Optional
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, PlainTextResponse

from domino.engine import IllegalMove
from game import (DEFAULT_LEVEL, LEVELS, DemoGame, HUMAN_SEATS, bot_name, domino_version, level_bot, move_to_dict,
                  record_path)

BOT_DELAY = float(os.environ.get("DOMINO_BOT_DELAY", "0.8"))
START_DELAY = 0.6   # tur başında ilk bot hamlesinden önce bekleme (sn), bkz. start_game
# Kopan insanın koltuğu bu kadar saniye tutulur; istemci `joined.token` ile `/ws/{ad}?token=...` üstünden aynı
# koltuğa döner ve son durumu alır (D-32). Süre dolunca eski davranış: koltuk boşalır, oda boşsa silinir.
RECONNECT_GRACE = float(os.environ.get("DOMINO_RECONNECT_GRACE", "60"))


def same_player(names: Dict[int, str]) -> bool:
    """Bir takımın iki koltuğunda aynı ad (büyük/küçük harf ve baştaki/sondaki boşluk önemsiz) → aynı kişi, takım
    iki eli biliyor. `names`: koltuk → ad (yalnız insan koltukları). Adların kendisi kayda yazılmaz, yalnız bu bayrak."""
    for team in ((0, 2), (1, 3)):
        ns = [str(names.get(s, "")).strip().casefold() for s in team]
        if ns[0] and ns[0] == ns[1]:
            return True
    return False


CODE_ALPHABET = "ABCDEFGHJKMNPQRSTUVWXYZ23456789"   # karışan harf/rakam yok (I, L, O, 0, 1)


def new_code() -> str:
    """Özel masa davet kodu (F-02): 5 karakter, açık odalar arasında tek."""
    while True:
        c = "".join(secrets.choice(CODE_ALPHABET) for _ in range(5))
        if c not in rooms:
            return c


# ═══════════════════════════════════════════════════════════
# ODA YÖNETİCİSİ
# ═══════════════════════════════════════════════════════════

class GameRoom:
    def __init__(self, room_id: str, seed: Optional[str] = None, players: int = 4, private: bool = False,
                 level: Optional[str] = None):
        self.room_id = room_id
        # özel masa: kurucunun seçtiği yapay zekâ seviyesi (A-12); yalnız 4 kişide anlamlı, yoksa varsayılan bot
        self.level = level if players == 4 and level in LEVELS else None
        # Özel masa (F-02): davet koduyla girilir, her koltuk insan ya da bot, oturan koltuğunu seçer, kurucu başlatır.
        # Slot (bağlantı kimliği, katılış sırası) koltuktan ayrıdır: oturan koltuk değiştirebilir (seat_of).
        self.private = private
        self.seat_of: Dict[int, int] = {}          # özel masa: slot → koltuk
        self.seat_bot: Dict[int, bool] = {}        # özel masa: boş koltuk bota mı ayrıldı (kurucu seçer)
        self.host: Optional[int] = None            # özel masa: kurucunun slotu
        self.next_slot = 0
        self.seed = seed
        self.players = players                     # 4: 2 insan + 2 bot; 2: 1 insan + 1 bot (R-20..R-28)
        self.game: Optional[DemoGame] = None

        # İnsan oyuncular: slot 0 = P1 (indeks 0), slot 1 = P3 (indeks 2). Bot: P2 (1), P4 (3)
        self.human_slots: Dict[int, WebSocket] = {}
        self.human_names: Dict[int, str] = {}
        self.tokens: Dict[int, str] = {}           # yeniden bağlanma jetonu (koltuk başına, D-32)
        self.gone: Dict[int, float] = {}           # bağlantısı kopan, koltuğu tutulan slotlar → kopma anı

        self.game_started = False
        self.lock = asyncio.Lock()

    def is_full(self) -> bool:
        if self.private:
            return False                           # özel masayı kurucu başlatır
        return len(self.human_slots) == (2 if self.players == 4 else 1)

    def player_index(self, slot: int) -> int:
        """Slot 0 → oyuncu indeks 0, slot 1 → oyuncu indeks 2 (2 kişilikte yalnız slot 0). Özel masada seçilen koltuk."""
        if self.private:
            return self.seat_of[slot]
        return HUMAN_SEATS[slot]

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

    def labels(self) -> tuple:
        """Özel masada tur sonu metni: 4 kişide tarafsız takım adı, 2 kişide oyuncu adları."""
        if self.players == 4:
            return ("Takım A", "Takım B", "A", "B")
        n = self.seat_names()
        a, b = n.get(0, "Yapay zekâ"), n.get(1, "Yapay zekâ")
        return (a, b, a, b)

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
                "level": self.level or (DEFAULT_LEVEL if self.players == 4 else None)}

    async def send_lobby(self):
        for slot in list(self.human_slots):
            await self.send_to(slot, self.lobby_message(slot))

    async def handle_seat(self, slot: int, seat) -> None:
        if not self.private or self.game_started:
            await self.send_to(slot, {"type": "error", "message": "Oyun başladı, koltuk değişmez."})
            return
        if seat not in self.open_seats():
            await self.send_to(slot, {"type": "error", "message": "Bu koltuk boş değil."})
            return
        self.seat_of[slot] = seat
        await self.send_lobby()

    async def handle_bot_toggle(self, slot: int, seat, on) -> None:
        if not self.private or self.game_started or slot != self.host:
            await self.send_to(slot, {"type": "error", "message": "Koltukları yalnız masayı kuran ayarlar."})
            return
        if seat not in range(self.players) or seat in self.seat_of.values():
            await self.send_to(slot, {"type": "error", "message": "Dolu koltuk bota verilemez."})
            return
        self.seat_bot[seat] = bool(on)
        await self.send_lobby()

    async def handle_start(self, slot: int) -> None:
        if not self.private or slot != self.host:
            await self.send_to(slot, {"type": "error", "message": "Oyunu masayı kuran başlatır."})
            return
        if not self.game_started:
            await self.start_game()

    async def broadcast_draws(self):
        """Son hamleden sonra motorun yaptığı zorunlu çekişler (R-21): kim, kaç taş. Taşların kendisi gizli (R-28)."""
        for player, count in self.game.draws:
            await self.broadcast({"type": "drew", "player": player, "count": count,
                                  "boneyard_size": len(self.game.round.boneyard)})

    async def handle_draw(self, slot: int):
        """Elle çekiş: oyuncu bazara dokundu, bekleyen sıradaki taş eline geçer. Kim çekti public, taş gizli."""
        g = self.game
        p = self.player_index(slot)
        if g is None or g.round_over or not g.must_draw(p):
            await self.send_to(slot, {"type": "error", "message": "Şimdi bazardan çekemezsin."})
            return
        g.draw_one(p)
        waiting = sum(len(v) for v in g.pending.values())
        await self.broadcast({"type": "drew", "player": p, "count": 1,
                              "boneyard_size": len(g.round.boneyard) + waiting})
        await self.send_states()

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

    def game_state_message(self, for_slot: int) -> dict:
        """Bir oyuncuya özel oyun durumu — yalnız kendi eli görünür"""
        return self.game.state_for(self.player_index(for_slot), self.human_names, self.seat_names())

    async def send_states(self):
        for slot in list(self.human_slots):
            await self.send_to(slot, self.game_state_message(slot))

    async def start_game(self):
        """Yeni tur (maç bittiyse yeni maç). Tur ortasında çağrılmaz."""
        if self.game is None:
            # özel masada oturan insanların koltukları (boş kalanları bot oynar); otomatik odada sabit düzen
            self.game = DemoGame(seed=self.seed, room_id=self.room_id, players=self.players,
                                 bot=level_bot(self.level, self.players),
                                 human_seats=sorted(self.seat_names()) if self.private else None)
            if self.private:
                self.game.team_labels = self.labels()
        self.game.team_full_info = self.players == 4 and same_player(self.seat_names())
        self.game.start_round()
        self.game_started = True

        await self.broadcast({
            "type":    "game_started",
            "message": self.game.opening_text(),
            "players": self.human_names,
            "seat_names": self.seat_names(),
        })
        await self.send_states()
        # Frontend ilk durumu 100 ms gecikmeyle işliyor (GameScene firstState); bot ondan önce oynarsa eski durum
        # yenisinin üstüne çizilir. Eski MCTS ~0,5 sn düşündüğü için görünmüyordu, yeni bot daha hızlı.
        await asyncio.sleep(START_DELAY)
        await self.maybe_agent_move()

    async def maybe_agent_move(self):
        """Sıra bottaysa hamle yaptır"""
        g = self.game
        moved = False
        while g.is_bot_turn():
            moved = True
            player = g.round.current_player
            await self.broadcast({
                "type":    "agent_thinking",
                "player":  player,
                "message": f"Bot (Oyuncu {player + 1}) düşünüyor..."
            })
            # Hesap thread'de (event loop bloklanmasın). Bot yalnız kendi gözlemini görür (game.bot_decide).
            loop = asyncio.get_running_loop()
            actor, move = await loop.run_in_executor(None, g.bot_step)

            await self.broadcast({
                "type":   "agent_move",
                "player": actor,                       # hamleyi yapan (B-09 düzeltildi)
                "move":   move_to_dict(move),
                "board":  [list(t) for t in g.round.board],
            })
            await self.broadcast_draws()
            if g.round_over:
                break
            await asyncio.sleep(BOT_DELAY)

        if moved:                                   # bot oynamadıysa durum zaten gönderildi (çift mesaj yok)
            await self.send_states()
        if g.round_over:
            await self.end_game()

    async def handle_human_move(self, slot: int, move_data: dict):
        g = self.game
        p_index = self.player_index(slot)
        if g is None or g.round_over or g.round.current_player != p_index:
            await self.send_to(slot, {"type": "error", "message": "Şimdi senin sıran değil!"})
            return
        try:
            move = g.human_move(p_index, move_data)
        except IllegalMove:
            await self.send_to(slot, {"type": "error", "message": "Yasadışı hamle!"})
            return
        except Exception as ex:
            await self.send_to(slot, {"type": "error", "message": f"Geçersiz hamle: {ex}"})
            return

        await self.broadcast({
            "type":   "human_move",
            "player": p_index,
            "name":   self.human_names.get(slot, f"Oyuncu {p_index + 1}"),
            "move":   move_to_dict(move),
            "board":  [list(t) for t in g.round.board],
        })
        await self.broadcast_draws()
        await self.send_states()
        if g.round_over:
            await self.end_game()
        else:
            await asyncio.sleep(0.3)               # frontend animasyonu
            await self.maybe_agent_move()

    async def handle_rematch(self, slot: int):
        """'Tekrar Oyna': yalnız tur bittiyse yeni tur (B-10 kısmen). Tur sürüyorsa (diğer insan zaten
        başlattı) durumu bu oyuncuya yeniden gönder: frontend butona basınca masayı temizliyor."""
        if self.game is not None and not self.game.round_over:
            await self.send_to(slot, self.game_state_message(slot))
            return
        await self.start_game()

    async def end_game(self):
        await self.broadcast(self.game.round_over_message())

    async def resync(self, slot: int):
        """Yeniden bağlanan oyuncuya son durum: oyun durumu, tur bittiyse tur sonu mesajı da."""
        if self.game is None or not self.game_started:
            return
        await self.send_to(slot, self.game_state_message(slot))
        if self.game.round_over:
            await self.send_to(slot, self.game.round_over_message())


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


async def take_over(room: "GameRoom", slot: int):
    """Özel masada dönmeyen (ya da çıkan) oyuncunun koltuğunu bot oynar (F-02); yalnız o koltuğun gözlemiyle."""
    seat = room.player_index(slot)
    async with room.lock:
        room.game.take_over(seat)
        await room.broadcast_draws()                   # yarım kalan elle çekiş
        await room.broadcast({"type": "player_left", "slot": slot, "seat": seat, "bot": True,
                              "message": f"{room.human_names.get(slot, '')} yerine yapay zekâ oynuyor."})
        await room.send_states()
        if not room.game.round_over:
            await room.maybe_agent_move()


# ═══════════════════════════════════════════════════════════
# FASTAPI UYGULAMASI
# ═══════════════════════════════════════════════════════════

app = FastAPI(title="Domino AI")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Aktif odalar
rooms: Dict[str, GameRoom] = {}
# Bekleyen odalar (dolmamış otomatik 4 kişilik oda), yapay zekâ seviyesine göre (A-12): seviye -> oda_id.
# Aynı seviyeyi seçenler eşleşir; seviyesiz gelen varsayılan seviyenin kuyruğuna girer.
waiting_rooms: Dict[str, str] = {}


def unwait(room_id: str):
    for k in [k for k, v in waiting_rooms.items() if v == room_id]:
        del waiting_rooms[k]
# Testler için: yeni odaların maç tohumu (None = rastgele)
ROOM_SEED: Optional[str] = None


@app.get("/")
async def root():
    return {"status": "Domino AI Backend", "bot": bot_name(), "domino_version": domino_version()}


@app.get("/rooms")
async def list_rooms():
    return {
        "active_rooms": len(rooms),
        "waiting":      bool(waiting_rooms),
        "waiting_levels": sorted(waiting_rooms),
        "private_rooms": sum(1 for r in rooms.values() if r.private),
    }


@app.get("/records")
async def get_records():
    """Biten turların kaydı (JSONL, domino.record biçimi, oyuncu adı yok). Render diski kalıcı değil: hemen indir."""
    p = record_path()
    text = open(p, encoding="utf-8").read() if os.path.exists(p) else ""
    return PlainTextResponse(text, media_type="application/x-ndjson")


@app.websocket("/ws/{player_name}")
async def websocket_endpoint(ws: WebSocket, player_name: str, token: Optional[str] = None,
                             mode: Optional[str] = None, create: Optional[str] = None, code: Optional[str] = None,
                             level: Optional[str] = None):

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
        if room.private and room.game is not None and seat_no in room.game.taken_over:
            async with room.lock:                  # koltuk yeniden insanın (bot devralmıştı)
                room.game.release(seat_no)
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
            room = GameRoom(room_id, seed=ROOM_SEED, players=int(create), private=True, level=level)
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

    # Oda bul veya oluştur. mode=2: tek insan + bot, bekleme yok (2 kişilik, R-20..R-28)
    if mode == "2":
        room_id = str(uuid.uuid4())[:8]
        room = GameRoom(room_id, seed=ROOM_SEED, players=2)
        rooms[room_id] = room
        slot = 0
    elif waiting_rooms.get(level if level in LEVELS else DEFAULT_LEVEL) in rooms:
        room_id = waiting_rooms.pop(level if level in LEVELS else DEFAULT_LEVEL)
        room    = rooms[room_id]
        slot    = 1
    else:
        # seviyesiz: GameRoom.level None, bot sunucu varsayılanı (DOMINO_BOT); kuyrukta varsayılan seviye sayılır
        room_id      = str(uuid.uuid4())[:8]
        room         = GameRoom(room_id, seed=ROOM_SEED, level=level)
        rooms[room_id] = room
        slot         = 0
        waiting_rooms[level if level in LEVELS else DEFAULT_LEVEL] = room_id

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
        "level": room.level or (DEFAULT_LEVEL if room.players == 4 else None),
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


async def _message_loop(ws: WebSocket, room: "GameRoom", room_id: str, slot: int, player_name: str):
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

            if msg.get("type") == "move":
                async with room.lock:
                    await room.handle_human_move(slot, msg)

            elif msg.get("type") == "rematch":
                async with room.lock:
                    await room.handle_rematch(slot)

            elif msg.get("type") == "draw":
                async with room.lock:
                    await room.handle_draw(slot)

            elif msg.get("type") == "ping":
                await ws.send_text(json.dumps({"type": "pong"}))

    except Exception as ex:
        if not isinstance(ex, WebSocketDisconnect):
            print(f"[WS] Hata: {ex}")
    await _drop(ws, room, room_id, slot, player_name, left)


async def _drop(ws: WebSocket, room: "GameRoom", room_id: str, slot: int, player_name: str, left: bool = False):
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


# Frontend static dosyaları (build sonrası)
frontend_path = Path("frontend/dist")
if frontend_path.exists():
    app.mount("/assets", StaticFiles(directory=str(frontend_path / "assets")), name="assets")

    @app.get("/{full_path:path}")
    async def serve_frontend(full_path: str):
        return FileResponse(str(frontend_path / "index.html"))
