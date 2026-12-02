"""
Referans motor: doğruluk odaklı, okunabilir. Kurallar: Domino-Tez/03 - Kurallar.md

Katmanlar
- Round : tek tur (hamle, pas, bitirme, kapanma, tur puanı)
- Match : 101 puanlık maç (13 puan eşiği, bekleyen puan, eşitlik havuzu, tur başlatıcı)

Public/private ayrımı: ajanlar yalnız Round.observation(player) görür.
"""
from __future__ import annotations

import copy
import random
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

Tile = Tuple[int, int]
ALL_TILES: Tuple[Tile, ...] = tuple((i, j) for i in range(7) for j in range(i, 7))
OPENING_TILE: Tile = (1, 1)
ZERO_ZERO: Tile = (0, 0)
ZERO_ZERO_SINGLE_VALUE = 10  # R-12


class IllegalMove(Exception):
    pass


def norm(t: Tile) -> Tile:
    a, b = t
    return (a, b) if a <= b else (b, a)


def team_of(player: int) -> int:
    return player % 2  # P0+P2 = takım 0, P1+P3 = takım 1  (R-02)


def hand_value(hand) -> int:
    """El değeri. R-12: kalan tek taş 0|0 ise 10."""
    hand = list(hand)
    if len(hand) == 1 and norm(hand[0]) == ZERO_ZERO:
        return ZERO_ZERO_SINGLE_VALUE
    return sum(a + b for a, b in hand)


# ── Hamle / olay / sonuç ─────────────────────────────────────

@dataclass(frozen=True)
class Move:
    tile: Optional[Tile] = None
    side: Optional[str] = None  # 'L' | 'R'

    @property
    def is_pass(self) -> bool:
        return self.tile is None

    def __repr__(self) -> str:
        return "PAS" if self.is_pass else f"{self.side} {self.tile[0]}|{self.tile[1]}"


PASS = Move()


@dataclass(frozen=True)
class Event:
    """Public olay günlüğü kaydı. left_end/right_end: olaydan ÖNCEKİ uçlar (-1 = masa boş)."""
    player: int
    kind: str  # 'play' | 'pass'
    tile: Optional[Tile]
    side: Optional[str]
    left_end: int
    right_end: int


@dataclass(frozen=True)
class RoundResult:
    reason: str                    # 'out' | 'blocked'
    winner_team: Optional[int]     # None = kapanmada eşitlik
    points: int                    # kazanan takıma yazılacak tur puanı (eşitlikte 0)
    pot_add: int                   # eşitlikte havuza eklenecek (dört elin toplamı), aksi halde 0
    team_totals: Tuple[int, int]   # kalan el toplamları (R-12 dahil)
    last_tile_player: int          # son taşı koyan (R-13/R-14)
    finisher: Optional[int]        # elini bitiren (yalnız 'out')


@dataclass(frozen=True)
class Observation:
    """Bir oyuncunun görebildiği her şey. Rakip/partner elleri YOK."""
    player: int
    hand: Tuple[Tile, ...]
    board: Tuple[Tile, ...]
    left_end: int
    right_end: int
    hand_sizes: Tuple[int, int, int, int]
    current_player: int
    consecutive_passes: int
    events: Tuple[Event, ...]


def missing_from_events(events: Sequence[Event]) -> List[set]:
    """R-08: pas, o andaki iki uç sayısının elde olmadığını gösterir. [oyuncu] -> {sayılar}"""
    missing: List[set] = [set() for _ in range(4)]
    for e in events:
        if e.kind == "pass":
            missing[e.player].update({e.left_end, e.right_end})
    return missing


def legal_moves_for(hand, lv: int, rv: int) -> List[Move]:
    """Dolu masada yasal hamleler (R-06, R-07). Round ve bilgi katmanı bunu paylaşır."""
    moves: List[Move] = []
    for t in sorted(hand):
        if lv in t:
            moves.append(Move(t, "L"))
        if rv in t and rv != lv:                         # uçlar eşitse tekrar yok
            moves.append(Move(t, "R"))
    return moves if moves else [PASS]                    # R-07


def new_ends_after(lv: int, rv: int, move: Move) -> Tuple[int, int]:
    """Hamleden sonraki (sol, sağ) uç sayıları."""
    a, b = move.tile
    if move.side == "L":
        return (a + b - lv, rv)
    return (lv, a + b - rv)


# ── Tur ──────────────────────────────────────────────────────

class Round:
    def __init__(self, hands: Sequence[Sequence[Tile]], starter: int,
                 forced_opening: Optional[Tile] = None):
        if len(hands) != 4:
            raise ValueError("4 el gerekli")
        self._hands: List[set] = [set(norm(t) for t in h) for h in hands]
        seen: set = set()
        for h, orig in zip(self._hands, hands):
            if len(h) != len(list(orig)):
                raise ValueError("elde tekrar eden taş")
            if seen & h:
                raise ValueError("aynı taş iki elde")
            seen |= h
        if not all(t in ALL_TILES for t in seen):
            raise ValueError("geçersiz taş")
        if forced_opening is not None and norm(forced_opening) not in self._hands[starter]:
            raise ValueError("başlayan oyuncuda zorunlu açılış taşı yok")
        self.initial_hands: Tuple[Tuple[Tile, ...], ...] = tuple(tuple(sorted(h)) for h in self._hands)
        self.forced_opening = norm(forced_opening) if forced_opening else None
        self.starter = starter
        self.board: List[Tile] = []          # yönlü taşlar, soldan sağa
        self.current_player = starter
        self.consecutive_passes = 0
        self.events: List[Event] = []
        self.last_tile_player: Optional[int] = None
        self.result: Optional[RoundResult] = None

    # -- durum
    @property
    def is_over(self) -> bool:
        return self.result is not None

    @property
    def left_end(self) -> int:
        return self.board[0][0] if self.board else -1

    @property
    def right_end(self) -> int:
        return self.board[-1][1] if self.board else -1

    def hand(self, player: int) -> Tuple[Tile, ...]:
        return tuple(sorted(self._hands[player]))

    def hand_sizes(self) -> Tuple[int, int, int, int]:
        return tuple(len(h) for h in self._hands)  # type: ignore[return-value]

    # -- hamleler
    def legal_moves(self) -> List[Move]:
        if self.is_over:
            return []
        hand = sorted(self._hands[self.current_player])
        if not self.board:
            if self.forced_opening is not None:          # R-04
                return [Move(self.forced_opening, "R")]
            return [Move(t, "R") for t in hand]          # R-05: serbest
        return legal_moves_for(self._hands[self.current_player], self.left_end, self.right_end)

    def apply(self, move: Move) -> None:
        legal = self.legal_moves()
        if move not in legal:
            # Uçlar eşitken 'R' ve 'L' aynı hamlenin iki fiziksel yerleşimidir (tahta aynalanır). Ajanlara tek
            # hamle sunulur (kanonik 'L') ama kayıtlı oyunlarda sonraki hamleler fiziksel yöne bağlı olduğundan
            # 'R' de kabul edilir ve gerçekten sağa yerleştirilir.
            mirror = (bool(self.board) and not move.is_pass and move.side == "R"
                      and self.left_end == self.right_end and Move(move.tile, "L") in legal)
            if not mirror:
                raise IllegalMove(f"yasadışı hamle: {move}")
        p = self.current_player
        lv, rv = self.left_end, self.right_end
        if move.is_pass:
            self.events.append(Event(p, "pass", None, None, lv, rv))
            self.consecutive_passes += 1
        else:
            a, b = move.tile
            self._hands[p].remove(move.tile)
            if not self.board:
                self.board.append((a, b))
            elif move.side == "L":
                self.board.insert(0, (a, b) if b == lv else (b, a))
            else:
                self.board.append((a, b) if a == rv else (b, a))
            self.consecutive_passes = 0
            self.last_tile_player = p
            self.events.append(Event(p, "play", move.tile, move.side, lv, rv))

        if not move.is_pass and not self._hands[p]:
            self._finish("out", finisher=p)
        elif self.consecutive_passes >= 4:               # R-10: 4 art arda pas
            self._finish("blocked", finisher=None)
        else:
            self.current_player = (p + 1) % 4

    # -- bitiş ve puan
    def team_totals(self) -> Tuple[int, int]:
        v = [hand_value(h) for h in self._hands]
        return (v[0] + v[2], v[1] + v[3])

    def _finish(self, reason: str, finisher: Optional[int]) -> None:
        t0, t1 = self.team_totals()
        if reason == "out":
            w = team_of(finisher)
            # R-09: yalnız rakip takımın iki eli sayılır
            points = (t1 if w == 0 else t0)
            res = RoundResult("out", w, points, 0, (t0, t1), self.last_tile_player, finisher)
        else:
            if t0 < t1:
                res = RoundResult("blocked", 0, t1, 0, (t0, t1), self.last_tile_player, None)
            elif t1 < t0:
                res = RoundResult("blocked", 1, t0, 0, (t0, t1), self.last_tile_player, None)
            else:                                        # R-11: eşitlik -> havuz
                res = RoundResult("blocked", None, 0, t0 + t1, (t0, t1), self.last_tile_player, None)
        self.result = res

    # -- gözlem
    def observation(self, player: int) -> Observation:
        return Observation(
            player=player,
            hand=self.hand(player),
            board=tuple(self.board),
            left_end=self.left_end,
            right_end=self.right_end,
            hand_sizes=self.hand_sizes(),
            current_player=self.current_player,
            consecutive_passes=self.consecutive_passes,
            events=tuple(self.events),
        )

    def clone(self) -> "Round":
        """Bağımsız kopya. Değişebilir alanlar (eller, tahta, olaylar) kopyalanır; geri kalanı değişmez
        (tuple, frozen dataclass, int). Aramada çok çağrıldığı için deepcopy yerine (T-C1 deepcopy ile eşdeğerlik)."""
        r = Round.__new__(Round)
        r.__dict__.update(self.__dict__)
        r._hands = [set(h) for h in self._hands]
        r.board = list(self.board)
        r.events = list(self.events)
        return r

    def deepclone(self) -> "Round":
        return copy.deepcopy(self)


# ── Maç ──────────────────────────────────────────────────────

@dataclass
class MatchConfig:
    target: int = 101               # R-03
    threshold: int = 13             # R-16 (yalnız turun KENDİ puanına uygulanır, Q-18)


def deal_hands(match_seed, round_no: int) -> List[List[Tile]]:
    """Dağıtım, (tohum, tur no) ile deterministik. Oyun gidişatından bağımsız."""
    rng = random.Random(f"{match_seed}:{round_no}")
    tiles = list(ALL_TILES)
    rng.shuffle(tiles)
    return [sorted(tiles[i * 7:(i + 1) * 7]) for i in range(4)]


class Match:
    def __init__(self, seed=0, config: Optional[MatchConfig] = None):
        self.seed = seed
        self.cfg = config or MatchConfig()
        self.score = [0, 0]
        self.pending = [0, 0]            # R-17 bekleyen puan (eşitlik payları dahil, R-11)
        self.unlocked = [False, False]   # R-18 ilk puan yazıldı mı
        self.round_no = 0
        self.winner: Optional[int] = None
        self._use_opening_rule = True    # R-04/R-19: 1|1 sahibi 1|1 ile başlar
        self._next_starter: Optional[int] = None

    def new_round(self) -> Round:
        self.round_no += 1
        hands = deal_hands(self.seed, self.round_no)
        if self._use_opening_rule:
            starter = next(i for i, h in enumerate(hands) if OPENING_TILE in h)
            return Round(hands, starter, forced_opening=OPENING_TILE)
        return Round(hands, self._next_starter)

    def apply_result(self, res: RoundResult) -> None:
        cfg = self.cfg
        if res.winner_team is None:
            # R-11: eşitlikte dört elin toplamı İKİ takımın da bekleyenine eklenir.
            # Kendi bekleyeni olan takımda "bekleyen + eşitlik", diğerinde yalnız eşitlik.
            self.pending[0] += res.pot_add
            self.pending[1] += res.pot_add
            self._use_opening_rule = False
            self._next_starter = res.last_tile_player
            return

        w, l = res.winner_team, 1 - res.winner_team
        self.pending[l] = 0                               # R-17: kaybedenin bekleyeni yok olur

        if self.unlocked[w]:
            self.score[w] += self.pending[w] + res.points  # bekleyen yalnız eşitlik payıdır
            self.pending[w] = 0
        elif res.points >= cfg.threshold:                 # R-16: eşik yalnız turun kendi puanına
            self.score[w] += self.pending[w] + res.points
            self.pending[w] = 0
            self.unlocked[w] = True
        else:
            self.pending[w] += res.points                 # Q-17: bekler, toplanır

        if self.score[w] >= cfg.target:
            self.winner = w
        self._use_opening_rule = not any(self.unlocked)   # R-19
        self._next_starter = res.last_tile_player         # R-14

    def next_start(self) -> Optional[int]:
        """Sonraki turu kim başlatır (public: herkes son taşı kimin koyduğunu görür). None = R-19 açılış kuralı
        (dağıtımda 1|1 kimdeyse o, 1|1 ile), yoksa koltuk (R-14)."""
        return None if self._use_opening_rule else self._next_starter

    def public_state(self) -> dict:
        """Maç durumu: tamamen public (D-11)."""
        return {
            "score": tuple(self.score),
            "pending": tuple(self.pending),
            "unlocked": tuple(self.unlocked),
            "round_no": self.round_no,
            "target": self.cfg.target,
        }


# ── 2 kişilik mod (R-20..R-28) ───────────────────────────────
# 4 kişilik Round/Match koduna dokunulmaz; buradaki sınıflar yalnız farkları tanımlar (T-2P0: 4 kişilik iz bit bit aynı).

OPENING_LADDER_2P: Tuple[Tile, ...] = ((1, 1), (2, 2), (3, 3), (4, 4), (5, 5), (6, 6), (0, 0))  # R-25
DRAW_BATCH_2P = 2          # R-21: bazardan 2'şer çekilir (ikisi birlikte)
BONEYARD_RESERVE_2P = 2    # R-22: bazarın son 2 taşı çekilmez


@dataclass(frozen=True)
class Observation2(Observation):
    """2 kişilik gözlem. Ek public bilgi: bazardaki taş sayısı (R-28). Bazarın içeriği YOK."""
    boneyard_size: int = 0


class Round2(Round):
    """2 kişilik tur. Eller 7'şer, kalan 14 taş kapalı bazar (R-20). Oynanabilir taşı olmayan oyuncu sırası
    gelince bazardan 2'şer çeker, oynanabilir taş gelene ya da bazarda 2 taş kalana kadar (R-21, R-22); çekme
    zorunlu ve seçimsiz olduğu için motor kendiliğinden yapar ve public 'draw' olayı yazar. Kapanma 2 art arda
    pas (R-23); bazardakiler puana girmez (R-24). Takım = oyuncu (team_of(p) = p % 2 = p)."""

    def __init__(self, hands: Sequence[Sequence[Tile]], boneyard: Sequence[Tile], starter: int,
                 forced_opening: Optional[Tile] = None):
        if len(hands) != 2:
            raise ValueError("2 el gerekli")
        self._hands: List[set] = [set(norm(t) for t in h) for h in hands]
        bone = [norm(t) for t in boneyard]
        seen: set = set()
        for h, orig in zip(self._hands, hands):
            if len(h) != len(list(orig)):
                raise ValueError("elde tekrar eden taş")
            if seen & h:
                raise ValueError("aynı taş iki elde")
            seen |= h
        if len(set(bone)) != len(bone) or seen & set(bone):
            raise ValueError("bazarda tekrar eden taş")
        seen |= set(bone)
        if not all(t in ALL_TILES for t in seen):
            raise ValueError("geçersiz taş")
        if starter not in (0, 1):
            raise ValueError("geçersiz başlayan")
        if forced_opening is not None and norm(forced_opening) not in self._hands[starter]:
            raise ValueError("başlayan oyuncuda zorunlu açılış taşı yok")
        self.initial_hands: Tuple[Tuple[Tile, ...], ...] = tuple(tuple(sorted(h)) for h in self._hands)
        self.initial_boneyard: Tuple[Tile, ...] = tuple(bone)
        self.boneyard: List[Tile] = list(bone)   # gizli, sıralı; çekiş baştan
        self.forced_opening = norm(forced_opening) if forced_opening else None
        self.starter = starter
        self.board: List[Tile] = []
        self.current_player = starter
        self.consecutive_passes = 0
        self.events: List[Event] = []
        self.last_tile_player: Optional[int] = None
        self.result: Optional[RoundResult] = None

    def apply(self, move: Move) -> None:
        legal = self.legal_moves()
        if move not in legal:
            mirror = (bool(self.board) and not move.is_pass and move.side == "R"
                      and self.left_end == self.right_end and Move(move.tile, "L") in legal)
            if not mirror:
                raise IllegalMove(f"yasadışı hamle: {move}")
        p = self.current_player
        lv, rv = self.left_end, self.right_end
        if move.is_pass:
            self.events.append(Event(p, "pass", None, None, lv, rv))
            self.consecutive_passes += 1
        else:
            a, b = move.tile
            self._hands[p].remove(move.tile)
            if not self.board:
                self.board.append((a, b))
            elif move.side == "L":
                self.board.insert(0, (a, b) if b == lv else (b, a))
            else:
                self.board.append((a, b) if a == rv else (b, a))
            self.consecutive_passes = 0
            self.last_tile_player = p
            self.events.append(Event(p, "play", move.tile, move.side, lv, rv))

        if not move.is_pass and not self._hands[p]:
            self._finish("out", finisher=p)
        elif self.consecutive_passes >= 2:               # R-23: 2 art arda pas
            self._finish("blocked", finisher=None)
        else:
            self.current_player = (p + 1) % 2
            self._draw_until_playable()

    def _draw_until_playable(self) -> None:
        """R-21/R-22: sırası gelen oyuncunun oynanabilir taşı yoksa 2'şer çeker. Masa burada hiç boş değildir."""
        q = self.current_player
        lv, rv = self.left_end, self.right_end
        hand = self._hands[q]
        while (len(self.boneyard) - BONEYARD_RESERVE_2P >= DRAW_BATCH_2P
               and not any(lv in t or rv in t for t in hand)):
            for _ in range(DRAW_BATCH_2P):
                hand.add(self.boneyard.pop(0))
            self.events.append(Event(q, "draw", None, None, lv, rv))

    def team_totals(self) -> Tuple[int, int]:
        v = [hand_value(h) for h in self._hands]
        return (v[0], v[1])                              # R-24: bazar sayılmaz

    def observation(self, player: int) -> Observation2:
        return Observation2(
            player=player,
            hand=self.hand(player),
            board=tuple(self.board),
            left_end=self.left_end,
            right_end=self.right_end,
            hand_sizes=self.hand_sizes(),
            current_player=self.current_player,
            consecutive_passes=self.consecutive_passes,
            events=tuple(self.events),
            boneyard_size=len(self.boneyard),
        )

    def clone(self) -> "Round2":
        r = Round2.__new__(Round2)
        r.__dict__.update(self.__dict__)
        r._hands = [set(h) for h in self._hands]
        r.board = list(self.board)
        r.events = list(self.events)
        r.boneyard = list(self.boneyard)
        return r


def deal_hands2(match_seed, round_no: int, attempt: int = 0) -> Tuple[List[List[Tile]], List[Tile]]:
    """2 kişilik dağıtım (R-20): 7 + 7 + 14 bazar. (tohum, tur no, deneme) ile deterministik."""
    rng = random.Random(f"2P:{match_seed}:{round_no}:{attempt}")
    tiles = list(ALL_TILES)
    rng.shuffle(tiles)
    return [sorted(tiles[0:7]), sorted(tiles[7:14])], tiles[14:]


def opening_2p(hands: Sequence[Sequence[Tile]]) -> Optional[Tuple[int, Tile]]:
    """R-25: 1|1, yoksa 2|2 ... 6|6, yoksa 0|0 sahibi o çiftle başlar. Hiçbiri yoksa None (yeniden dağıtım)."""
    for d in OPENING_LADDER_2P:
        for i, h in enumerate(hands):
            if d in {norm(t) for t in h}:
                return i, d
    return None


class Match2(Match):
    """2 kişilik maç. Puan yazma (R-09..R-19) Match ile aynı, takım = oyuncu. Fark yalnız dağıtım ve açılış:
    açılış kuralı geçerliyken (ilk tur ve R-27) R-25 merdiveni, çift yoksa sınırsız yeniden dağıtım."""

    def __init__(self, seed=0, config: Optional[MatchConfig] = None):
        super().__init__(seed, config)
        self.last_redeals = 0

    def new_round(self) -> Round2:
        self.round_no += 1
        self.last_redeals = 0
        if self._use_opening_rule:
            attempt = 0
            while True:
                hands, bone = deal_hands2(self.seed, self.round_no, attempt)
                op = opening_2p(hands)
                if op is not None:
                    break
                attempt += 1                             # R-25: yeniden dağıtım
            self.last_redeals = attempt
            return Round2(hands, bone, op[0], forced_opening=op[1])
        hands, bone = deal_hands2(self.seed, self.round_no)
        return Round2(hands, bone, self._next_starter)   # R-26


# ── Takımsız 101: 3 kişilik ve 4 kişilik herkes kendine (F-08, uygulama 04 - Oyun Kuralları) ─────────
# 4 ve 2 kişilik sınıflara dokunulmaz. Takım yok: her oyuncu kendi tarafı (winner_team = oyuncu, team_totals = el
# toplamları, oyuncu sırasıyla). Kurallar 4 kişilikle aynı (R-04..R-19), farklar:
# - Dağıtım: kişi başı 7 taş, kalan bazar (3 kişide 7, 4 kişide 0).
# - Bazar çekişi masa ayarı (draw): tek-tek (1, son 1 taş çekilmez) ya da cüt-cüt (2'şer, son 2 taş çekilmez);
#   2 kişilik gibi zorunlu ve seçimsiz, motor kendiliğinden yapar. Bazardakiler puana girmez.
# - Bitirme: bitirene bütün rakiplerin el toplamı. Kapanma: herkes art arda pas; en düşük el kazanır, ötekilerin
#   toplamını alır; en düşük el eşitse bütün ellerin toplamı herkesin bekleyenine (R-11 gibi), sonraki turu kazanan alır.
# - Maç: 101'e ilk ulaşan oyuncu. 13 eşiği, bekleyen, R-19 yeniden başlama 101 gibi; açılış çift merdiveni (R-25).

DRAW_MODES = (1, 2)        # tek-tek, cüt-cüt


class RoundN(Round2):
    """Takımsız tur: n = 3 ya da 4 oyuncu, kapalı bazar (boş olabilir), çekiş `draw` taşla, son `draw` taş çekilmez."""

    def __init__(self, hands: Sequence[Sequence[Tile]], boneyard: Sequence[Tile], starter: int,
                 forced_opening: Optional[Tile] = None, draw: int = 2):
        n = len(hands)
        if n not in (3, 4):
            raise ValueError("3 ya da 4 el gerekli")
        if draw not in DRAW_MODES:
            raise ValueError("çekiş 1 ya da 2")
        if starter not in range(n):
            raise ValueError("geçersiz başlayan")
        self._hands: List[set] = [set(norm(t) for t in h) for h in hands]
        bone = [norm(t) for t in boneyard]
        seen: set = set()
        for h, orig in zip(self._hands, hands):
            if len(h) != len(list(orig)):
                raise ValueError("elde tekrar eden taş")
            if seen & h:
                raise ValueError("aynı taş iki elde")
            seen |= h
        if len(set(bone)) != len(bone) or seen & set(bone):
            raise ValueError("bazarda tekrar eden taş")
        seen |= set(bone)
        if not all(t in ALL_TILES for t in seen):
            raise ValueError("geçersiz taş")
        if forced_opening is not None and norm(forced_opening) not in self._hands[starter]:
            raise ValueError("başlayan oyuncuda zorunlu açılış taşı yok")
        self.n = n
        self.draw_batch = draw
        self.initial_hands = tuple(tuple(sorted(h)) for h in self._hands)
        self.initial_boneyard: Tuple[Tile, ...] = tuple(bone)
        self.boneyard: List[Tile] = list(bone)
        self.forced_opening = norm(forced_opening) if forced_opening else None
        self.starter = starter
        self.board: List[Tile] = []
        self.current_player = starter
        self.consecutive_passes = 0
        self.events: List[Event] = []
        self.last_tile_player: Optional[int] = None
        self.result: Optional[RoundResult] = None

    def apply(self, move: Move) -> None:
        legal = self.legal_moves()
        if move not in legal:
            mirror = (bool(self.board) and not move.is_pass and move.side == "R"
                      and self.left_end == self.right_end and Move(move.tile, "L") in legal)
            if not mirror:
                raise IllegalMove(f"yasadışı hamle: {move}")
        p = self.current_player
        lv, rv = self.left_end, self.right_end
        if move.is_pass:
            self.events.append(Event(p, "pass", None, None, lv, rv))
            self.consecutive_passes += 1
        else:
            a, b = move.tile
            self._hands[p].remove(move.tile)
            if not self.board:
                self.board.append((a, b))
            elif move.side == "L":
                self.board.insert(0, (a, b) if b == lv else (b, a))
            else:
                self.board.append((a, b) if a == rv else (b, a))
            self.consecutive_passes = 0
            self.last_tile_player = p
            self.events.append(Event(p, "play", move.tile, move.side, lv, rv))

        if not move.is_pass and not self._hands[p]:
            self._finish("out", finisher=p)
        elif self.consecutive_passes >= self.n:          # herkes art arda pas (R-10, R-23 gibi)
            self._finish("blocked", finisher=None)
        else:
            self.current_player = (p + 1) % self.n
            self._draw_until_playable()

    def _draw_until_playable(self) -> None:
        """Oynanabilir taşı olmayan `draw`'ar çeker; bazarda `draw` taş kalınca durur (son taş(lar) çekilmez)."""
        q = self.current_player
        lv, rv = self.left_end, self.right_end
        hand = self._hands[q]
        k = self.draw_batch
        while len(self.boneyard) - k >= k and not any(lv in t or rv in t for t in hand):
            for _ in range(k):
                hand.add(self.boneyard.pop(0))
            self.events.append(Event(q, "draw", None, None, lv, rv))

    def team_totals(self) -> Tuple[int, ...]:
        return tuple(hand_value(h) for h in self._hands)  # bazar sayılmaz

    def _finish(self, reason: str, finisher: Optional[int]) -> None:
        v = self.team_totals()
        total = sum(v)
        if reason == "out":
            res = RoundResult("out", finisher, total - v[finisher], 0, v, self.last_tile_player, finisher)
        else:
            low = min(v)
            best = [i for i, x in enumerate(v) if x == low]
            if len(best) == 1:
                res = RoundResult("blocked", best[0], total - low, 0, v, self.last_tile_player, None)
            else:                                        # en düşük el eşit: bütün eller havuza (R-11 gibi)
                res = RoundResult("blocked", None, 0, total, v, self.last_tile_player, None)
        self.result = res

    def clone(self) -> "RoundN":
        r = RoundN.__new__(RoundN)
        r.__dict__.update(self.__dict__)
        r._hands = [set(h) for h in self._hands]
        r.board = list(self.board)
        r.events = list(self.events)
        r.boneyard = list(self.boneyard)
        return r


def deal_hands_n(match_seed, round_no: int, n: int, attempt: int = 0) -> Tuple[List[List[Tile]], List[Tile]]:
    """Takımsız dağıtım: kişi başı 7, kalan bazar. (tohum, tur no, oyuncu sayısı, deneme) ile deterministik."""
    rng = random.Random(f"NP{n}:{match_seed}:{round_no}:{attempt}")
    tiles = list(ALL_TILES)
    rng.shuffle(tiles)
    return [sorted(tiles[i * 7:(i + 1) * 7]) for i in range(n)], tiles[n * 7:]


class MatchN(Match):
    """Takımsız maç: puan yazma Match gibi (13 eşiği, bekleyen, eşitlik havuzu, R-19), taraf = oyuncu.
    Açılış kuralı geçerliyken çift merdiveni (R-25), çift yoksa yeniden dağıtım."""

    def __init__(self, seed=0, players: int = 3, draw: int = 2, config: Optional[MatchConfig] = None):
        if players not in (3, 4):
            raise ValueError("takımsız maç 3 ya da 4 oyuncu")
        if draw not in DRAW_MODES:
            raise ValueError("çekiş 1 ya da 2")
        super().__init__(seed, config)
        self.players = players
        self.draw = draw
        self.score = [0] * players
        self.pending = [0] * players
        self.unlocked = [False] * players
        self.last_redeals = 0

    def new_round(self) -> RoundN:
        self.round_no += 1
        self.last_redeals = 0
        if self._use_opening_rule:
            attempt = 0
            while True:
                hands, bone = deal_hands_n(self.seed, self.round_no, self.players, attempt)
                op = opening_2p(hands)
                if op is not None:
                    break
                attempt += 1
            self.last_redeals = attempt
            return RoundN(hands, bone, op[0], forced_opening=op[1], draw=self.draw)
        hands, bone = deal_hands_n(self.seed, self.round_no, self.players)
        return RoundN(hands, bone, self._next_starter, draw=self.draw)

    def apply_result(self, res: RoundResult) -> None:
        cfg = self.cfg
        if res.winner_team is None:                      # eşitlik: havuz herkesin bekleyenine (R-11 gibi)
            for i in range(self.players):
                self.pending[i] += res.pot_add
            self._use_opening_rule = False
            self._next_starter = res.last_tile_player
            return
        w = res.winner_team
        for i in range(self.players):
            if i != w:
                self.pending[i] = 0                      # R-17: kaybedenlerin bekleyeni yok olur
        if self.unlocked[w]:
            self.score[w] += self.pending[w] + res.points
            self.pending[w] = 0
        elif res.points >= cfg.threshold:                # R-16
            self.score[w] += self.pending[w] + res.points
            self.pending[w] = 0
            self.unlocked[w] = True
        else:
            self.pending[w] += res.points
        if self.score[w] >= cfg.target:
            self.winner = w
        self._use_opening_rule = not any(self.unlocked)   # R-19
        self._next_starter = res.last_tile_player         # R-14
