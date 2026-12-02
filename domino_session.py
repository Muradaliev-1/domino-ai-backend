"""
domino_session.py - dominonun oda katmanına takılan kısmı (Ü1)
==============================================================
roomhub.Room'un oyun kancalarını domino için sağlar: yeni tur, oyuncuya durum, hamle uygula, bot hamlesi,
bazardan çekiş, kopan koltuğu bot devralır. Oyun mantığı game.py'de (DemoGame), oda mantığı roomhub.py'de.
Bot gizli elleri görmez: yalnız kendi gözlemi + yasal hamleler + public maç durumu (game.bot_decide).
"""

import asyncio
import os
from typing import Dict, Optional

from domino.engine import IllegalMove
from game import DEFAULT_LEVEL, LEVELS, DemoGame, HUMAN_SEATS, level_bot, move_to_dict
from roomhub import Room
from domino.telefon import DEFAULT_DOMINANT, DOMINANT_CHOICES
from telefon_game import TelefonGame

BOT_DELAY = float(os.environ.get("DOMINO_BOT_DELAY", "0.8"))
START_DELAY = 0.6   # tur başında ilk bot hamlesinden önce bekleme (sn), bkz. start_game


def same_player(names: Dict[int, str]) -> bool:
    """Bir takımın iki koltuğunda aynı ad (büyük/küçük harf ve baştaki/sondaki boşluk önemsiz) → aynı kişi, takım
    iki eli biliyor. `names`: koltuk → ad (yalnız insan koltukları). Adların kendisi kayda yazılmaz, yalnız bu bayrak."""
    for team in ((0, 2), (1, 3)):
        ns = [str(names.get(s, "")).strip().casefold() for s in team]
        if ns[0] and ns[0] == ns[1]:
            return True
    return False


class DominoRoom(Room):
    AUTO_SEATS = HUMAN_SEATS                       # otomatik oda: P1 ve P3 insan (Takım A), P2 ve P4 bot
    GAME_MESSAGES = ("move", "rematch", "draw")

    def __init__(self, room_id: str, seed: Optional[str] = None, players: int = 4, private: bool = False,
                 level: Optional[str] = None, teams=None, draw=None, game=None, knockout=None, dominant=None):
        super().__init__(room_id, seed=seed, players=players, private=private)
        # oyun türü (F-07): "101" (varsayılan) ya da "telefon" (yalnız özel masada; otomatik eşleşme 101)
        self.game_type = "telefon" if private and str(game).lower() == "telefon" else "101"
        # takımsız 101 (F-08): 3 kişi hep takımsız; 4 kişide masa ayarı (teams=0). Çekiş: 3 kişide tek-tek (draw=1)
        # ya da cüt-cüt (varsayılan 2). Sorgu dizesinden gelir ("0"/"1"), bu yüzden metin olarak da kabul edilir.
        self.teams = players != 3 and str(teams).lower() not in ("0", "false", "no")
        self.draw = 1 if players == 3 and str(draw) == "1" else 2
        # Telefon: çekiş 2 ve 3 kişide ayar; 35 nokaut aç/kapa (varsayılan açık); dominant eşiği
        if self.game_type == "telefon":
            self.draw = 1 if players < 4 and str(draw) == "1" else 2
        self.knockout = str(knockout).lower() not in ("0", "false", "no")
        self.dominant = int(dominant) if str(dominant) in {str(d) for d in DOMINANT_CHOICES} else DEFAULT_DOMINANT
        # yapay zekâ seviyesi (A-12); yalnız 4 kişilik takımlı 101 masasında anlamlı, yoksa varsayılan bot
        self.level = (level if players == 4 and self.teams and self.game_type == "101" and level in LEVELS
                      else None)
        self.game: Optional[DemoGame] = None

    # -- seçenekler: otomatik odada aynı seviyeyi seçenler eşleşir (seviyesiz → varsayılan seviyenin kuyruğu)
    @classmethod
    def queue_key(cls, opts: dict) -> str:
        level = opts.get("level")
        return level if level in LEVELS else DEFAULT_LEVEL

    def options(self) -> dict:
        level = self.level or (DEFAULT_LEVEL if self.players == 4 and self.teams and self.game_type == "101" else None)
        opts = {"level": level, "teams": self.teams, "draw": self.draw, "game": self.game_type}
        if self.game_type == "telefon":
            opts.update(knockout=self.knockout, dominant=self.dominant)
        return opts

    def lobby_extra(self) -> dict:
        return self.options()

    def join_extra(self) -> dict:
        return self.options()

    def labels(self) -> tuple:
        """Özel masada tur sonu metni: 4 kişilik takımlıda tarafsız takım adı, diğerlerinde oyuncu adları."""
        if self.players == 4 and self.teams:
            return ("Takım A", "Takım B", "A", "B")
        if self.players > 2:                               # takımsız: koltuk başına ad (boş koltukta bot)
            n = self.seat_names()
            return tuple(n.get(s, f"Yapay zekâ {s + 1}") for s in range(self.players))
        n = self.seat_names()
        a, b = n.get(0, "Yapay zekâ"), n.get(1, "Yapay zekâ")
        return (a, b, a, b)

    # -- oyun kancaları
    async def handle_game_message(self, slot: int, msg: dict) -> None:
        if msg["type"] == "move":
            await self.handle_human_move(slot, msg)
        elif msg["type"] == "rematch":
            await self.handle_rematch(slot)
        elif msg["type"] == "draw":
            await self.handle_draw(slot)

    def seat_taken_over(self, seat: int) -> bool:
        return seat in self.game.taken_over

    def release_seat(self, seat: int) -> None:
        self.game.release(seat)

    async def bot_takes_seat(self, seat: int, notice: dict) -> None:
        self.game.take_over(seat)
        await self.broadcast_draws()                   # yarım kalan elle çekiş
        await self.broadcast(notice)
        await self.send_states()
        if not self.game.round_over:
            await self.maybe_agent_move()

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
            await self.send_to(slot, {"type": "error", "reason": "no_draw", "message": "Şimdi bazardan çekemezsin."})
            return
        g.draw_one(p)
        waiting = sum(len(v) for v in g.pending.values())
        await self.broadcast({"type": "drew", "player": p, "count": 1,
                              "boneyard_size": len(g.round.boneyard) + waiting})
        await self.send_states()

    def game_state_message(self, for_slot: int) -> dict:
        """Bir oyuncuya özel oyun durumu — yalnız kendi eli görünür"""
        return self.game.state_for(self.player_index(for_slot), self.human_names, self.seat_names())

    async def start_game(self):
        """Yeni tur (maç bittiyse yeni maç). Tur ortasında çağrılmaz."""
        if self.game is None:
            # özel masada oturan insanların koltukları (boş kalanları bot oynar); otomatik odada sabit düzen
            seats = sorted(self.seat_names()) if self.private else None
            if self.game_type == "telefon":
                self.game = TelefonGame(seed=self.seed, room_id=self.room_id, players=self.players, human_seats=seats,
                                        teams=self.teams, draw=self.draw, knockout=self.knockout,
                                        dominant=self.dominant)
            else:
                self.game = DemoGame(seed=self.seed, room_id=self.room_id, players=self.players,
                                     bot=level_bot(self.level, self.players),
                                     human_seats=seats,
                                     teams=self.teams, draw=self.draw)
            if self.private:
                self.game.team_labels = self.labels()
        self.game.team_full_info = self.players == 4 and self.teams and same_player(self.seat_names())
        self.game.start_round()
        self.game_started = True

        await self.broadcast({
            "type":    "game_started",
            "message": self.game.opening_text(),
            "round_no": self.game.match.round_no,
            "starter": self.game.round.starter,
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
                "move":   g.move_dict(move),
                **g.board_payload(),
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
            await self.send_to(slot, {"type": "error", "reason": "not_turn", "message": "Şimdi senin sıran değil!"})
            return
        try:
            move = g.human_move(p_index, move_data)
        except IllegalMove:
            await self.send_to(slot, {"type": "error", "reason": "illegal", "message": "Yasadışı hamle!"})
            return
        except Exception as ex:
            await self.send_to(slot, {"type": "error", "reason": "invalid", "message": f"Geçersiz hamle: {ex}"})
            return

        await self.broadcast({
            "type":   "human_move",
            "player": p_index,
            "name":   self.human_names.get(slot, f"Oyuncu {p_index + 1}"),
            "move":   g.move_dict(move),
            **g.board_payload(),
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
