"""
Telefon (365) motoru (F-07). Kurallar: uygulama vault'u `docs/04 - Oyun Kuralları.md`, "Telefon (365)".
101 motoruna (engine.py) dokunmaz; yalnız ortak parçaları (Move, Event, dağıtım, açılış merdiveni) kullanır.

Tahta (TelBoard): ana sıra (soldan sağa yönlü taşlar) + çatal ("telefon"): iki yanı **ilk kapanan** çift
(kullanıcı, 2026-12-03; masaya ilk gelen çift olmayabilir). O andan sonra yukarı (U) ve aşağı (D) kolları da açılır;
sonraki çiftler açılmaz. Uç toplamı: kolun ucundaki çift iki kez sayılır; açık çatalın
boş kolu 0. Masada tek taş varken yalnız 5|5 = 10 ve 5|0 = 5 sayılır. Her oynayışta toplam 5'in katıysa oynayanın
tarafına yazılır. Tur sonu: bitirene rakiplerin el toplamı, kapanmada düşük el kazanır; ikisi de 5'e yukarı
yuvarlanır; en düşük eşitse bütün eller havuza (sonraki turu kazanan alır). 13 eşiği ve R-19 yok.
Maç: 365'e tur sonunda bakılır; tek taraf geçtiyse kazanır, birden çok taraf geçtiyse bir tur daha oynanır ve en
çok puanı olan kazanır. 35 nokaut (masa ayarı): tek oynayışta 35 alan maçı hemen kazanır (genel skora 1).
Dominant: kazananın rakiplerinden en yükseği eşiğin altındaysa genel skora 2, değilse 1.
Birlikte atma (kullanıcı, 2026-12-03): oyuncu sırasında elindeki 2-4 **çifti** birlikte atabilir; her biri ayrı bir
açık uca gider ve hepsi konunca uç toplamı 5'in katıysa (> 0) o toplam bir kez yazılır. Yalnız puan yazdırıyorsa
atılabilir; tek taşla puan yazılabiliyorken de serbesttir. Ara toplamlar yazılmaz.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from itertools import combinations, product
from typing import List, Optional, Sequence, Tuple, Union

from .engine import ALL_TILES, PASS, Event, IllegalMove, Move, Tile, norm, opening_2p

TARGET = 365
KNOCKOUT = 35
DEFAULT_DOMINANT = 225
DOMINANT_CHOICES = (205, 225, 235, 265)
# Elde tek kalan 0|0 Telefon'da 10 sayılır (kullanıcı, 2026-12-03; 101'deki gibi)
ZERO_ZERO_SINGLE_VALUE_TELEFON = 10
SIDES = ("L", "R", "U", "D")


@dataclass(frozen=True)
class MultiMove:
    """Birlikte atılan çiftler (en az 2; her biri ayrı kola; kanonik sıra L, R, U, D)."""
    parts: Tuple[Move, ...]
    is_pass = False                                   # alan değil: Move ile aynı arayüz

    @property
    def tiles(self) -> Tuple[Tile, ...]:
        return tuple(m.tile for m in self.parts)


AnyMove = Union[Move, MultiMove]


def parts_of(move) -> Tuple[Move, ...]:
    return move.parts if isinstance(move, MultiMove) else (move,)


def make_multi(parts) -> MultiMove:
    return MultiMove(tuple(sorted(parts, key=lambda m: SIDES.index(m.side))))


def round_up5(x: int) -> int:
    return -(-x // 5) * 5


def tel_hand_value(hand) -> int:
    hand = [norm(t) for t in hand]
    if len(hand) == 1 and hand[0] == (0, 0):
        return ZERO_ZERO_SINGLE_VALUE_TELEFON
    return sum(a + b for a, b in hand)


def opening_points(t: Tile) -> int:
    """Masada tek taş: yalnız 5|5 = 10 ve 5|0 = 5 puan (kullanıcı, 2026-12-02)."""
    t = norm(t)
    return 10 if t == (5, 5) else 5 if t == (0, 5) else 0


@dataclass
class TelBoard:
    """Masa: ana sıra + çatal. Gizli bilgi yok; bot aynı hesabı bununla yapar."""
    line: List[Tile] = field(default_factory=list)   # yönlü, soldan sağa
    up: List[Tile] = field(default_factory=list)     # çataldan dışa doğru yönlü
    down: List[Tile] = field(default_factory=list)
    spin: Optional[int] = None                       # çatalın ana sıradaki yeri; iki yanı kapanana dek None

    def clone(self) -> "TelBoard":
        return TelBoard(list(self.line), list(self.up), list(self.down), self.spin)

    @property
    def spinner_open(self) -> bool:
        return self.spin is not None and 0 < self.spin < len(self.line) - 1

    def end(self, side: str) -> int:
        if side == "L":
            return self.line[0][0]
        if side == "R":
            return self.line[-1][1]
        arm = self.up if side == "U" else self.down
        return arm[-1][1] if arm else self.line[self.spin][0]

    def open_sides(self) -> Tuple[str, ...]:
        if not self.line:
            return ()
        return SIDES if self.spinner_open else ("L", "R")

    def moves_for(self, hand) -> List[Move]:
        """Dolu masada yasal hamleler (taş, kol). Kollar aynı sayıda olsa da ayrı hamledir (puan farklı olabilir)."""
        out: List[Move] = []
        for t in sorted(norm(x) for x in hand):
            for s in self.open_sides():
                if self.end(s) in t:
                    out.append(Move(t, s))
        return out

    def multi_moves_for(self, hand) -> List[MultiMove]:
        """Birlikte atma: elde açık bir uca uyan çiftlerden en az ikisi, her biri ayrı kola; yalnız son uç toplamı
        5'in katıysa. Çift yalnız kendi sayısındaki uca uyar, iki çift aynı uca gidemez; çift konmak başka çifti
        kapatmaz (bitişik iki çift aynı sayı ister), bu yüzden açık kollar atma boyunca aynı kalır."""
        if not self.line:
            return []
        sides = self.open_sides()
        opts = []
        for t in sorted({norm(x) for x in hand}):
            if t[0] == t[1]:
                ms = [Move(t, sd) for sd in sides if self.end(sd) == t[0]]
                if ms:
                    opts.append(ms)
        out: List[MultiMove] = []
        for k in range(2, len(opts) + 1):
            for group in combinations(opts, k):
                for parts in product(*group):
                    if len({m.side for m in parts}) != len(parts):
                        continue
                    mm = make_multi(parts)
                    if self.points_after(mm) > 0:
                        out.append(mm)
        return out

    def place(self, move: Move) -> None:
        a, b = move.tile
        if not self.line:
            self.line.append((a, b))
            return
        v = self.end(move.side)
        if move.side == "L":
            # uçtaki çiftin iç yanı zaten kapalıysa (sırada tek değilse) bu taş ikinci yanını kapatır: telefon olur
            closes = self.spin is None and len(self.line) > 1 and self.line[0][0] == self.line[0][1]
            self.line.insert(0, (a, b) if b == v else (b, a))
            if self.spin is not None:
                self.spin += 1
            elif closes:
                self.spin = 1
        elif move.side == "R":
            closes = self.spin is None and len(self.line) > 1 and self.line[-1][0] == self.line[-1][1]
            self.line.append((a, b) if a == v else (b, a))
            if closes:
                self.spin = len(self.line) - 2
        else:
            arm = self.up if move.side == "U" else self.down
            arm.append((a, b) if a == v else (b, a))

    def ends_sum(self) -> int:
        """Açık uçların toplamı (puan kuralı). Kol ucundaki çift iki kez; açık çatalın boş kolu 0."""
        if not self.line:
            return 0
        if len(self.line) == 1:
            return opening_points(self.line[0])

        def val(t: Tile, v: int) -> int:
            return 2 * v if t[0] == t[1] else v
        s = val(self.line[0], self.line[0][0]) + val(self.line[-1], self.line[-1][1])
        if self.spinner_open:
            for arm in (self.up, self.down):
                if arm:
                    s += val(arm[-1], arm[-1][1])
        return s

    def points_after(self, move: Move) -> int:
        """Bu hamle yapılırsa yazılacak puan (5'in katı değilse 0)."""
        if move.is_pass:
            return 0
        b = self.clone()
        for m in parts_of(move):
            b.place(m)
        s = b.ends_sum()
        return s if s > 0 and s % 5 == 0 else 0

    def tiles(self) -> List[Tile]:
        return [norm(t) for t in self.line + self.up + self.down]


@dataclass(frozen=True)
class TelResult:
    reason: str                    # 'out' | 'blocked' | 'knockout'
    winner: Optional[int]          # taraf (takımlıda takım, değilse oyuncu); None = kapanmada eşitlik
    points: int                    # tur sonunda kazanana yazılan (5'e yuvarlanmış); nokautta 0
    pot_add: int                   # eşitlikte havuza (5'e yuvarlanmış), aksi halde 0
    totals: Tuple[int, ...]        # taraf başına kalan el toplamı
    side_points: Tuple[int, ...]   # tur içinde oynayışlarla yazılanlar (taraf başına)
    last_tile_player: Optional[int]
    finisher: Optional[int]


@dataclass(frozen=True)
class TelObservation:
    """Bir oyuncunun gördüğü: kendi eli, masa, el sayıları, bazar sayısı, olaylar, yazılan puanlar."""
    player: int
    hand: Tuple[Tile, ...]
    board: TelBoard
    hand_sizes: Tuple[int, ...]
    current_player: int
    consecutive_passes: int
    events: Tuple[Event, ...]
    boneyard_size: int
    side_points: Tuple[int, ...]


class TelefonRound:
    def __init__(self, hands: Sequence[Sequence[Tile]], boneyard: Sequence[Tile], starter: int,
                 forced_opening: Optional[Tile] = None, draw: int = 2, teams: bool = False, knockout: bool = True):
        n = len(hands)
        if n not in (2, 3, 4):
            raise ValueError("2, 3 ya da 4 el gerekli")
        if teams and n != 4:
            raise ValueError("takım yalnız 4 kişide")
        if draw not in (1, 2):
            raise ValueError("çekiş 1 ya da 2")
        if starter not in range(n):
            raise ValueError("geçersiz başlayan")
        self._hands: List[set] = [set(norm(t) for t in h) for h in hands]
        bone = [norm(t) for t in boneyard]
        seen: set = set()
        for h, orig in zip(self._hands, hands):
            if len(h) != len(list(orig)) or seen & h:
                raise ValueError("tekrar eden taş")
            seen |= h
        if len(set(bone)) != len(bone) or seen & set(bone):
            raise ValueError("bazarda tekrar eden taş")
        seen |= set(bone)
        if not all(t in ALL_TILES for t in seen):
            raise ValueError("geçersiz taş")
        if forced_opening is not None and norm(forced_opening) not in self._hands[starter]:
            raise ValueError("başlayan oyuncuda zorunlu açılış taşı yok")
        self.n = n
        self.teams = teams
        self.nsides = 2 if teams else n
        self.draw_batch = draw
        self.knockout = knockout
        self.initial_hands = tuple(tuple(sorted(h)) for h in self._hands)
        self.initial_boneyard: Tuple[Tile, ...] = tuple(bone)
        self.boneyard: List[Tile] = list(bone)
        self.forced_opening = norm(forced_opening) if forced_opening else None
        self.starter = starter
        self.board = TelBoard()
        self.current_player = starter
        self.consecutive_passes = 0
        self.events: List[Event] = []
        self.plays: List[Tuple[int, int]] = []     # puan yazan oynayışlar: (oyuncu, puan)
        self.joined: set = set()                   # birlikte atmada sonraki olayla aynı hamle olan olay sıraları
        self.side_points = [0] * self.nsides
        self.last_tile_player: Optional[int] = None
        self.result: Optional[TelResult] = None

    def side_of(self, p: int) -> int:
        return p % 2 if self.teams else p

    @property
    def is_over(self) -> bool:
        return self.result is not None

    def hand(self, p: int) -> Tuple[Tile, ...]:
        return tuple(sorted(self._hands[p]))

    def hand_sizes(self) -> Tuple[int, ...]:
        return tuple(len(h) for h in self._hands)

    def legal_moves(self) -> List[AnyMove]:
        if self.is_over:
            return []
        hand = sorted(self._hands[self.current_player])
        if not self.board.line:
            if self.forced_opening is not None:
                return [Move(self.forced_opening, "R")]
            return [Move(t, "R") for t in hand]
        return (self.board.moves_for(hand) + self.board.multi_moves_for(hand)) or [PASS]

    def apply(self, move: AnyMove) -> None:
        if move not in self.legal_moves():
            raise IllegalMove(f"yasadışı hamle: {move}")
        p = self.current_player
        lv = self.board.end("L") if self.board.line else -1
        rv = self.board.end("R") if self.board.line else -1
        if move.is_pass:
            self.events.append(Event(p, "pass", None, None, lv, rv))
            self.consecutive_passes += 1
        else:
            parts = parts_of(move)
            for i, m in enumerate(parts):
                lv = self.board.end("L") if self.board.line else -1
                rv = self.board.end("R") if self.board.line else -1
                self._hands[p].remove(m.tile)
                self.board.place(m)
                if i < len(parts) - 1:
                    self.joined.add(len(self.events))
                self.events.append(Event(p, "play", m.tile, m.side, lv, rv))
            self.consecutive_passes = 0
            self.last_tile_player = p
            s = self.board.ends_sum()
            if s > 0 and s % 5 == 0:
                self.plays.append((p, s))
                self.side_points[self.side_of(p)] += s
                if self.knockout and s == KNOCKOUT:
                    self._finish("knockout", None, knock=self.side_of(p))
                    return
        if not move.is_pass and not self._hands[p]:
            self._finish("out", p)
        elif self.consecutive_passes >= self.n:
            self._finish("blocked", None)
        else:
            self.current_player = (p + 1) % self.n
            self._draw_until_playable()

    def _draw_until_playable(self) -> None:
        q = self.current_player
        hand = self._hands[q]
        k = self.draw_batch
        ends = {self.board.end(s) for s in self.board.open_sides()}
        while len(self.boneyard) - k >= k and not any(e in t for t in hand for e in ends):
            for _ in range(k):
                hand.add(self.boneyard.pop(0))
            self.events.append(Event(q, "draw", None, None, self.board.end("L"), self.board.end("R")))

    def totals(self) -> Tuple[int, ...]:
        v = [tel_hand_value(h) for h in self._hands]
        if self.teams:
            return (v[0] + v[2], v[1] + v[3])
        return tuple(v)

    def _finish(self, reason: str, finisher: Optional[int], knock: Optional[int] = None) -> None:
        tot = self.totals()
        sp = tuple(self.side_points)
        if reason == "knockout":
            self.result = TelResult("knockout", knock, 0, 0, tot, sp, self.last_tile_player, None)
            return
        if reason == "out":
            w = self.side_of(finisher)
            pts = round_up5(sum(tot) - tot[w])
            self.result = TelResult("out", w, pts, 0, tot, sp, self.last_tile_player, finisher)
            return
        low = min(tot)
        best = [i for i, x in enumerate(tot) if x == low]
        if len(best) == 1:
            self.result = TelResult("blocked", best[0], round_up5(sum(tot) - low), 0, tot, sp,
                                    self.last_tile_player, None)
        else:
            self.result = TelResult("blocked", None, 0, round_up5(sum(tot)), tot, sp, self.last_tile_player, None)

    def observation(self, player: int) -> TelObservation:
        return TelObservation(player, self.hand(player), self.board.clone(), self.hand_sizes(), self.current_player,
                              self.consecutive_passes, tuple(self.events), len(self.boneyard), tuple(self.side_points))


def deal_telefon(match_seed, round_no: int, n: int, attempt: int = 0) -> Tuple[List[List[Tile]], List[Tile]]:
    rng = random.Random(f"TEL{n}:{match_seed}:{round_no}:{attempt}")
    tiles = list(ALL_TILES)
    rng.shuffle(tiles)
    return [sorted(tiles[i * 7:(i + 1) * 7]) for i in range(n)], tiles[n * 7:]


class TelefonMatch:
    def __init__(self, seed=0, players: int = 4, teams: bool = True, draw: int = 2, knockout: bool = True,
                 dominant: int = DEFAULT_DOMINANT, target: int = TARGET):
        if players not in (2, 3, 4):
            raise ValueError("2, 3 ya da 4 oyuncu")
        if teams and players != 4:
            raise ValueError("takım yalnız 4 kişide")
        if draw not in (1, 2):
            raise ValueError("çekiş 1 ya da 2")
        self.seed = seed
        self.players = players
        self.teams = teams
        self.nsides = 2 if teams else players
        self.draw = draw
        self.knockout = knockout
        self.dominant = dominant
        self.target = target
        self.score = [0] * self.nsides
        self.pot = 0
        self.round_no = 0
        self.extra_round = False                       # birden çok taraf 365'i geçti: bir tur daha
        self.winner: Optional[int] = None
        self.series_points = 0                         # genel skora: 2 (dominant) ya da 1
        self.last_redeals = 0
        self._next_starter: Optional[int] = None

    def new_round(self) -> TelefonRound:
        self.round_no += 1
        self.last_redeals = 0
        kw = dict(draw=self.draw, teams=self.teams, knockout=self.knockout)
        if self._next_starter is None:                 # ilk tur: çift merdiveni, yoksa yeniden dağıtım
            attempt = 0
            while True:
                hands, bone = deal_telefon(self.seed, self.round_no, self.players, attempt)
                op = opening_2p(hands)
                if op is not None:
                    break
                attempt += 1
            self.last_redeals = attempt
            return TelefonRound(hands, bone, op[0], forced_opening=op[1], **kw)
        hands, bone = deal_telefon(self.seed, self.round_no, self.players)
        return TelefonRound(hands, bone, self._next_starter, **kw)

    def apply_result(self, res: TelResult) -> None:
        for i, x in enumerate(res.side_points):
            self.score[i] += x
        if res.reason == "knockout":
            self.winner = res.winner
            self.series_points = 1
            return
        if res.winner is None:
            self.pot += res.pot_add
        else:
            self.score[res.winner] += res.points + self.pot
            self.pot = 0
        if res.last_tile_player is not None:
            self._next_starter = res.last_tile_player
        top = max(self.score)
        if self.extra_round:
            leaders = [i for i, s in enumerate(self.score) if s == top]
            if len(leaders) == 1:
                self.winner = leaders[0]
        else:
            over = [i for i, s in enumerate(self.score) if s >= self.target]
            if len(over) == 1:
                self.winner = over[0]
            elif len(over) > 1:
                self.extra_round = True
        if self.winner is not None:
            best_other = max(s for i, s in enumerate(self.score) if i != self.winner)
            self.series_points = 2 if best_other < self.dominant else 1

    def public_state(self) -> dict:
        return {"score": tuple(self.score), "pot": self.pot, "round_no": self.round_no, "target": self.target,
                "extra_round": self.extra_round, "dominant": self.dominant, "knockout": self.knockout}


class TelefonGreedy:
    """Basit Telefon botu: en çok puan yazan hamle, eşitlikte en büyük taş. Yalnız gözlemi kullanır."""
    name = "telefon-greedy"

    def __init__(self, seed=0):
        pass

    def act(self, obs: TelObservation, legal: Sequence[AnyMove], match=None) -> AnyMove:
        def key(m):
            if m.is_pass:
                return (-1, -1, SIDES.index("L"))
            pts = obs.board.points_after(m) if obs.board.line else opening_points(m.tile)
            ps = parts_of(m)
            return (pts, sum(a + b for a, b in (x.tile for x in ps)), -SIDES.index(ps[0].side))
        return max(legal, key=key)
