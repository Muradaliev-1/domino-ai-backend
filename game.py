"""
game.py - Demo oyun mantığı (taşıma katmanından bağımsız, senkron, testlenebilir).

Kurallar ve motor: uygulamanın kendi `domino` paketi (tez reposundan çatallandı, kaynak commit DOMINO_VERSION, A-11).
- Tam maç: 101 puan, 13 eşiği, bekleyen puan, eşitlik havuzu (domino.engine.Match, 03 - Kurallar.md)
- Koltuklar: P0 ve P2 insan (Takım A), P1 ve P3 bot (Takım B)
- 2 kişilik mod (players=2, R-20..R-28, domino.engine.Match2): P0 insan, P1 bot. Bazar, 2'şer çekiş motorda.
  Arama ajanları 4 kişilik gözlem varsayar; 2 kişide bot şimdilik `greedy` (gücü ölçülmedi). Kayıt ayrı
  dosyaya (`demo2p.jsonl`), kendi biçiminde (başlangıç bazarı ve çekişlerle): tez `replay.py` 4 kişilik okur.
- Bot YALNIZ kendi Observation'ını, yasal hamle listesini ve public maç durumunu görür (B-01 kapanışı).
  Bu kısıt `bot_decide` fonksiyonunda yapısaldır: ajana Round/Match nesnesi hiç gitmez.
- Her biten tur domino.record biçiminde JSONL'e yazılır (tools/replay.py ile doğrulanır).

WebSocket protokolü (frontend değişmedi): hamle = {"tile": [a, b], "to_left": bool, "is_pass": bool}.
"""
from __future__ import annotations

import json
import os
import secrets
import time
from typing import List, Optional, Sequence

from domino.agents import Agent, make_agent
from domino.engine import (PASS, IllegalMove, Match, Match2, MatchN, Move, Observation, Round, RoundResult,
                           missing_from_events, norm, team_of)
from domino.record import from_round

HUMAN_SEATS = (0, 2)
BOT_SEATS = (1, 3)
DEFAULT_BOT = "ismcts-rand@200"
DEFAULT_BOT_2P = "greedy"           # arama ajanları 4 kişilik; 2 kişide gücü ölçülmedi
SEATS = {4: ((0, 2), (1, 3)), 3: ((0,), (1, 2)), 2: ((0,), (1,))}   # oyuncu sayısı → (insan, bot) koltukları
BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))
# Zorluk seviyeleri (A-12): yalnız 4 kişilik masada. 2 kişide bot hep `greedy`: DMC ağı ve arama 4 kişilik
# gözlemle eğitildi/ölçüldü. Eğitilmiş ağ tezin Faz 5 ajanı E-04r_l1 (tez results/models, f82f9c9).
MODEL_PATH = os.path.join(BACKEND_DIR, "models", "E-04r_l1.npz")
LEVELS = {
    "kolay": "greedy",                                         # açgözlü
    "orta": "dmc:" + MODEL_PATH,                               # eğitilmiş ağ (DMC), ~0,5 ms/karar
    "zor": DEFAULT_BOT,                                        # arama (ISMCTS, ağırlıklı determinizasyon)
    "usta": "hyb-rand@200:c=1.0:lam=0.5:net=" + MODEL_PATH,  # arama + eğitilmiş ağ (tez E-06 seçimi)
}
DEFAULT_LEVEL = "zor"


def level_bot(level: Optional[str], players: int) -> Optional[str]:
    """Seviye → ajan adı; 2 kişide ya da bilinmeyen seviyede None (DemoGame varsayılanı)."""
    if players != 4 or level not in LEVELS:
        return None
    return LEVELS[level]


def domino_version() -> str:
    try:
        with open(os.path.join(BACKEND_DIR, "DOMINO_VERSION"), encoding="utf-8") as f:
            return f.read().strip()
    except OSError:
        return "unknown"


def bot_name() -> str:
    return os.environ.get("DOMINO_BOT", DEFAULT_BOT)


def record_path() -> str:
    return os.environ.get("DOMINO_RECORD_PATH", os.path.join(BACKEND_DIR, "records", "demo.jsonl"))


def record_path_2p() -> str:
    return os.environ.get("DOMINO_RECORD_PATH_2P", os.path.join(BACKEND_DIR, "records", "demo2p.jsonl"))


def record_path_np() -> str:
    return os.environ.get("DOMINO_RECORD_PATH_NP", os.path.join(BACKEND_DIR, "records", "demonp.jsonl"))


def record_2p(r, meta: dict) -> dict:
    """2 kişilik (ve takımsız, F-08) tur kaydı: başlangıç elleri + bazar sırası + olaylar (çekiş dahil) → Round2 /
    RoundN ile yeniden oynatılabilir. Takımsızda mode "np", oyuncu sayısı ve çekiş modu da yazılır."""
    ev = []
    for e in r.events:
        if e.kind == "play":
            ev.append({"player": e.player, "tile": list(e.tile), "side": e.side})
        else:
            ev.append({"player": e.player, e.kind: True})
    res = r.result
    mode = {"mode": "2p"} if len(r.initial_hands) == 2 else {"mode": "np", "players": len(r.initial_hands),
                                                               "draw": r.draw_batch}
    return {**mode, "initial_hands": [[list(t) for t in h] for h in r.initial_hands],
            "initial_boneyard": [list(t) for t in r.initial_boneyard], "starter": r.starter,
            "forced_opening": list(r.forced_opening) if r.forced_opening else None, "events": ev,
            "result": {"reason": res.reason, "winner_team": res.winner_team, "points": res.points,
                       "pot_add": res.pot_add, "team_totals": list(res.team_totals),
                       "last_tile_player": res.last_tile_player, "finisher": res.finisher},
            "meta": meta}


# ── Protokol dönüşümleri ─────────────────────────────────────

def move_to_dict(m: Move) -> dict:
    if m.is_pass:
        return {"tile": [0, 0], "to_left": False, "is_pass": True}
    return {"tile": list(m.tile), "to_left": m.side == "L", "is_pass": False}


def move_from_dict(d: dict, board_empty: bool) -> Move:
    if d.get("is_pass"):
        return PASS
    t = norm(tuple(int(x) for x in d["tile"]))
    if len(t) != 2:
        raise ValueError("taş iki sayı olmalı")
    if board_empty:
        return Move(t, "R")                         # açılış: taraf anlamsız (motorun kanonik biçimi)
    return Move(t, "L" if d.get("to_left") else "R")


# ── Bot kararı: tek giriş noktası, sızıntısız ────────────────

def bot_decide(agent: Agent, obs: Observation, legal: Sequence[Move], match_state: dict) -> Move:
    """Bot yalnız (Observation, yasal hamleler, public maç durumu) alır. Round/Match nesnesi buraya gelmez."""
    mv = agent.act(obs, list(legal), match_state)
    if mv not in legal:
        raise IllegalMove(f"ajan yasal olmayan hamle döndürdü: {mv}")
    return mv


class DemoGame:
    """Bir odanın maçı. Taşıma (WebSocket) main.py'de; burada yalnız durum ve kurallar."""

    def __init__(self, seed: Optional[str] = None, bot: Optional[str] = None,
                 record_to: Optional[str] = None, room_id: str = "", team_full_info: bool = False,
                 players: int = 4, human_seats: Optional[Sequence[int]] = None, teams: bool = True, draw: int = 2):
        if players not in SEATS:
            raise ValueError("oyuncu sayısı 2, 3 ya da 4")
        if draw not in (1, 2):
            raise ValueError("çekiş 1 ya da 2")
        self.players = players
        # takımsız 101 (F-08): 3 kişi (bazarlı) ya da 4 kişi herkes kendine; çekiş masa ayarı (tek-tek / cüt-cüt)
        self.ffa = players == 3 or (players == 4 and not teams)
        self.draw = draw if players == 3 else 2
        self.human_seats, self.bot_seats = SEATS[players]
        if human_seats is not None:                      # özel masa (F-02): insanlar herhangi bir koltukta
            if not set(human_seats) <= set(range(players)):
                raise ValueError("koltuk 0..oyuncu sayısı-1 olmalı")
            self.human_seats = tuple(sorted(set(human_seats)))
            self.bot_seats = tuple(s for s in range(players) if s not in self.human_seats)
        # Bağlantısı süre aşımıyla kopan insan koltuğunu bot oynar (F-02); döndüğünde geri verilir.
        # Bot yine yalnız o koltuğun kendi gözlemini görür (bot_decide).
        self.taken_over: set = set()
        self.round_takeover: set = set()   # bu turda en az bir hamle bot tarafından oynanmış insan koltukları
        # tur sonu metninde takım adları: None → eski metin ("Takım A (Siz)" / "Takım B (Bot)", "Sen" / "Bot")
        self.team_labels: Optional[tuple] = None
        self.base_seed = seed if seed is not None else secrets.token_hex(8)
        self.match_no = 1
        self.seed = f"{self.base_seed}:m1"
        # arama ajanları ve eğitilmiş ağ 4 kişilik takımlı gözlem varsayar: diğer modlarda `greedy` (gücü ölçülmedi)
        self.bot = bot or (bot_name() if players == 4 and not self.ffa else DEFAULT_BOT_2P)
        if record_to is None:
            record_to = record_path_np() if self.ffa else record_path() if players == 4 else record_path_2p()
        self.record_to = record_to
        self.room_id = room_id
        # True: iki insan koltuğunu (P0, P2) aynı kişi oynuyor, takım iki eli de biliyor (kurala aykırı güçlü rakip).
        # Kayda yazılır ki bu turlar normal insan oyunu sanılmasın (D-27)
        self.team_full_info = team_full_info
        self.match = self._new_match()
        self.round: Optional[Round] = None
        self.draws: List[tuple] = []       # son hamleden sonra yapılan çekişler: (oyuncu, taş sayısı), public
        # Elle çekiş (2 kişilik, insan koltuğu): motor zorunlu çekişi (R-21) kendisi yapar; insanın çektiği taşlar
        # burada sırayla bekler ve oyuncu bazara her dokunduğunda biri eline geçer (draw_one). Hangi taşların
        # geleceği motorda zaten belli (bazar sırası), yalnız gösterim adım adım. Bekleyen taş varken hamle yok.
        self.pending: dict = {}
        self.agents: dict = {}
        self.match_before: dict = {}
        self.records: List[dict] = []     # bu maçta yazılan kayıtlar (test/inceleme için)
        self.last_result: Optional[RoundResult] = None

    def _new_match(self):
        if self.ffa:
            return MatchN(self.seed, self.players, self.draw)
        return Match2(self.seed) if self.players == 2 else Match(self.seed)

    # -- tur
    def start_round(self) -> Round:
        if self.match.winner is not None:                # maç bitti: yeni maç
            self.match_no += 1
            self.seed = f"{self.base_seed}:m{self.match_no}"
            self.match = self._new_match()
        self.match_before = self.match.public_state()
        self.round = self.match.new_round()
        rn = self.match.round_no
        # Her tur her bot koltuğuna kendi tohumuyla yeni ajan (arena.py ile aynı düzen)
        self.agents = {s: make_agent(self.bot, f"{self.seed}:{rn}:s{s}") for s in self.bot_seats}
        for s in self.taken_over:
            self._ensure_agent(s)
        self.round_takeover = set(self.taken_over)
        self.last_result = None
        self.pending = {}
        self.draws = []
        return self.round

    def _ensure_agent(self, seat: int) -> None:
        if seat not in self.agents:
            self.agents[seat] = make_agent(self.bot, f"{self.seed}:{self.match.round_no}:s{seat}")

    def take_over(self, seat: int) -> None:
        """İnsan koltuğunu bot oynasın (bağlantı süre aşımı). Bot yalnız o koltuğun gözlemini görür."""
        if seat not in self.human_seats:
            raise ValueError("yalnız insan koltuğu devralınır")
        self.taken_over.add(seat)
        if self.round is not None:
            self._ensure_agent(seat)
            if not self.round.is_over:
                self.round_takeover.add(seat)
        left = self.pending.pop(seat, [])            # bekleyen çekişi bot tamamlar (taşlar zaten elinde)
        self.draws = [(seat, len(left))] if left else []

    def release(self, seat: int) -> None:
        """İnsan döndü: koltuk yeniden onun."""
        self.taken_over.discard(seat)

    def bot_controlled(self) -> tuple:
        """Şu an botun oynadığı koltuklar (asıl bot koltukları + devralınan insan koltukları)."""
        return tuple(sorted(set(self.bot_seats) | self.taken_over))

    @property
    def round_over(self) -> bool:
        return self.round is None or self.round.is_over

    def is_bot_turn(self) -> bool:
        return not self.round_over and self.round.current_player in self.bot_controlled()

    def bot_step(self) -> tuple:
        """Sıradaki bot hamlesini hesaplar ve uygular. (oyuncu, hamle) döndürür."""
        r = self.round
        p = r.current_player
        assert p in self.bot_controlled() and not r.is_over
        mv = bot_decide(self.agents[p], r.observation(p), r.legal_moves(), self.match.public_state())
        self._apply(mv)
        return p, mv

    def must_draw(self, player: int) -> bool:
        return bool(self.pending.get(player))

    def draw_one(self, player: int) -> tuple:
        """Elle çekiş: bekleyen sıradaki taş oyuncunun gösterilen eline geçer. Bekleyen yoksa ValueError."""
        q = self.pending.get(player)
        if not q:
            raise ValueError("Çekecek taş yok")
        t = q.pop(0)
        if not q:
            del self.pending[player]
        return t

    def visible_hand(self, player: int) -> list:
        wait = set(self.pending.get(player, ()))
        return [t for t in self.round.hand(player) if t not in wait]

    def human_move(self, player: int, data: dict) -> Move:
        """İnsan hamlesi. Geçersizse ValueError / IllegalMove."""
        r = self.round
        if r is None or r.is_over or r.current_player != player or player in self.taken_over:
            raise IllegalMove("Şimdi senin sıran değil!")
        if self.must_draw(player):
            raise IllegalMove("Önce bazardan çek")
        mv = move_from_dict(data, board_empty=not r.board)
        self._apply(mv)                                  # Round.apply yasallığı denetler (aynalı R dahil, D-18)
        return mv

    def _apply(self, mv: Move) -> None:
        n = len(self.round.events)
        bone = list(getattr(self.round, "boneyard", ()))
        self.round.apply(mv)
        k = getattr(self.round, "draw_batch", 2)       # çekiş başına taş: 2 kişide 2, takımsızda masa ayarı
        # hamlenin olay(lar)ından sonraki çekişler (Telefon'da birlikte atma birden çok olay yazar)
        self.draws = [(e.player, k) for e in self.round.events[n:] if e.kind == "draw"]
        if self.draws and self.draws[0][0] not in self.bot_controlled() and not self.round.is_over:
            # insanın zorunlu çekişi: taşlar bazar sırasıyla bekler, oyuncu tek tek çeker (yayın draw_one ile)
            self.pending[self.draws[0][0]] = bone[:len(bone) - len(self.round.boneyard)]
            self.draws = []
        if self.round.is_over:
            self._finish_round()

    def _finish_round(self) -> None:
        r = self.round
        res = r.result
        meta = {"match_seed": self.seed, "round_no": self.match.round_no, "human_seats": list(self.human_seats),
                "bots": self.bot, "match_before": self.match_before, "domino_version": domino_version(),
                "room": self.room_id, "team_full_info": self.team_full_info,
                "bot_takeover": sorted(self.round_takeover), "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
        if self.players == 2 or self.ffa:
            meta["redeals"] = self.match.last_redeals
        rec = from_round(r, "demo", meta).to_json() if self.players == 4 and not self.ffa else record_2p(r, meta)
        self.records.append(rec)
        if self.record_to:
            d = os.path.dirname(self.record_to)
            if d:
                os.makedirs(d, exist_ok=True)
            with open(self.record_to, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self.match.apply_result(res)
        self.last_result = res

    # -- yayın yardımcıları (oda katmanı oyun türünü bilmeden kullanır)
    def move_dict(self, mv: Move) -> dict:
        return move_to_dict(mv)

    def board_payload(self) -> dict:
        return {"board": [list(t) for t in self.round.board]}

    # -- mesajlar
    def state_for(self, player: int, names: dict, seat_names: Optional[dict] = None) -> dict:
        r = self.round
        moves = []
        if (r is not None and not r.is_over and r.current_player == player and player not in self.taken_over
                and not self.must_draw(player)):
            moves = [move_to_dict(m) for m in r.legal_moves()]
        waiting = sum(len(v) for v in self.pending.values())
        sizes = list(r.hand_sizes()) if r else [7] * self.players
        for p, v in self.pending.items():
            sizes[p] -= len(v)
        n = self.players
        bazar = n == 2 or n == 3                         # 4 kişide (takımlı ya da takımsız) bazar yok
        if not bazar:
            missing = missing_from_events(r.events) if r is not None else [set() for _ in range(4)]
        else:                                            # R-28: çekişle bilgi kalıcı değil, gösterilmez
            missing = [set() for _ in range(n)]
        return {
            "num_players": n,
            "teams": not self.ffa,                       # takımsız (F-08): her koltuk kendi tarafı
            "draw": self.draw,
            "boneyard_size": len(r.boneyard) + waiting if bazar and r is not None else 0,
            "must_draw": self.must_draw(player),
            "type": "game_state",
            "board": [list(t) for t in r.board] if r else [],
            "your_hand": [list(t) for t in self.visible_hand(player)] if r else [],
            "your_index": player,
            "current_player": r.current_player if r else -1,
            "is_your_turn": bool(moves),
            "legal_moves": moves,
            "left_val": r.left_end if r else -1,
            "right_val": r.right_end if r else -1,
            "hand_sizes": sizes,
            "pass_count": r.consecutive_passes if r else 0,
            "is_game_over": self.round_over,
            "team_scores": list(self.match.score),       # maç skoru (public, D-11)
            "players": names,
            "seat_names": seat_names if seat_names is not None else {},
            "bot_seats": list(self.bot_controlled()),
            "missing_numbers": [[k in missing[p] for k in range(7)] for p in range(n)],
            "match": self.match.public_state(),
        }

    def round_over_message(self) -> dict:
        """Tur sonu mesajı. team_a/b_score: kurala göre sayılan el toplamları (düşük olan kazandı;
        bitirmede bitiren takımın sayılan toplamı 0, R-09). Frontend emojisi bu karşılaştırmaya bakar."""
        r, res, m = self.round, self.last_result, self.match
        if self.ffa:                                     # takımsız: oyuncu başına sayılan el (bitirende 0)
            counted = list(res.team_totals)
        elif res.reason == "out":
            counted = [0, 0]
            counted[1 - res.winner_team] = res.points
        else:
            counted = list(res.team_totals)
        team = {0: "Takım A (Siz)", 1: "Takım B (Bot)"} if self.players == 4 else {0: "Sen", 1: "Bot"}
        if self.ffa:
            team = {i: f"P{i + 1}" for i in range(self.players)}
        if self.team_labels is not None:                 # özel masa: tarafsız ya da adlarla (F-02)
            team = dict(enumerate(self.team_labels[:len(m.score)]))
        if res.winner_team is None:
            line1 = f"Tur {m.round_no}: kapandı, eşitlik (+{res.pot_add} havuza)"
        else:
            how = "bitirdi" if res.reason == "out" else "kapanma"
            line1 = f"Tur {m.round_no}: {team[res.winner_team]} kazandı, {how}, {res.points} puan"
            if m.pending[res.winner_team] and not m.unlocked[res.winner_team]:
                line1 += f" (13 altı, bekliyor: {m.pending[res.winner_team]})"
        if self.ffa:
            short = [team[i] for i in range(self.players)]
        else:
            short = ["A", "B"] if self.players == 4 else ["Sen", "Bot"]
            if self.team_labels is not None:
                short = list(self.team_labels[2:4])
        board = " - ".join(f"{short[i]} {s}" for i, s in enumerate(m.score))
        line2 = f"Maç: {board} (hedef {m.cfg.target})"
        if m.winner is not None:
            line2 = f"MAÇ BİTTİ: {team[m.winner]} kazandı! {board}"
        return {
            "type": "game_over",
            "team_a_score": counted[0],
            "team_b_score": counted[1],
            "counted": counted,                          # taraf başına sayılan el toplamı (takımsızda oyuncu başına)
            "teams": not self.ffa,
            "winner": line1 + "\n" + line2,
            "hands": [[list(t) for t in r.hand(i)] for i in range(self.players)],
            "num_players": self.players,
            "reason": res.reason,
            "round_winner_team": res.winner_team,
            "match": m.public_state(),
            "match_winner": m.winner,
            # dil bağımsız ayrıntı (Ü1: metni arayüz kurar)
            "round_no": m.round_no,
            "points": res.points,
            "pot_add": res.pot_add if res.winner_team is None else 0,
            "waiting13": (m.pending[res.winner_team] if res.winner_team is not None and m.pending[res.winner_team]
                          and not m.unlocked[res.winner_team] else 0),
        }

    def opening_text(self) -> str:
        r = self.round
        if r.forced_opening:
            a, b = r.forced_opening
            return f"Tur {self.match.round_no} başladı: ({a}|{b}) sahibi P{r.starter + 1} açar."
        return f"Tur {self.match.round_no} başladı: P{r.starter + 1} açar (son taşı koyan)."
