"""
telefon_game.py - Telefon (365) masası (F-07). Akış DemoGame'den (bot sırası, elle bazar çekişi, kopan koltuğu bot
devralır, kayıt); kurallar domino.telefon'dan. Bot yalnız kendi gözlemini görür (game.bot_decide).

Protokol (101'e ek): durumda `game: "telefon"`, `arms` (yukarı/aşağı kollar), `spinner` (çatalın ana sıradaki yeri,
yoksa -1), `spinner_open`, `ends` (açık kolların uç sayıları), `round_points` (tur içinde yazılanlar);
hamlede `side` ("L" | "R" | "U" | "D"; `to_left` geriye uyum için). Maç skoru tur içinde canlıdır.
Birlikte atma (çiftler): hamlede `parts` = [{"tile", "side"}, ...] (en az 2); `tile`/`side` ilk parçanınki.
"""
from __future__ import annotations

import os
from typing import Optional, Sequence

from domino.engine import PASS, IllegalMove, Move, missing_from_events, norm  # noqa: F401
from domino.telefon import DEFAULT_DOMINANT, DOMINANT_CHOICES, SIDES, MultiMove, TelefonMatch, make_multi
from game import BACKEND_DIR, DemoGame

TEL_BOT = "telefon-greedy"


def record_path_tel() -> str:
    return os.environ.get("DOMINO_RECORD_PATH_TEL", os.path.join(BACKEND_DIR, "records", "demotel.jsonl"))


def tel_move_to_dict(m) -> dict:
    if m.is_pass:
        return {"tile": [0, 0], "side": None, "to_left": False, "is_pass": True}
    if isinstance(m, MultiMove):
        first = m.parts[0]
        return {"tile": list(first.tile), "side": first.side, "to_left": first.side == "L", "is_pass": False,
                "parts": [{"tile": list(x.tile), "side": x.side} for x in m.parts]}
    return {"tile": list(m.tile), "side": m.side, "to_left": m.side == "L", "is_pass": False}


def _one(d: dict) -> Move:
    t = norm(tuple(int(x) for x in d["tile"]))
    side = d.get("side") or ("L" if d.get("to_left") else "R")
    if side not in SIDES:
        raise ValueError("kol L, R, U ya da D olmalı")
    return Move(t, side)


def tel_move_from_dict(d: dict, board_empty: bool):
    if d.get("is_pass"):
        return PASS
    if board_empty:
        return Move(norm(tuple(int(x) for x in d["tile"])), "R")
    parts = d.get("parts")
    if parts:
        if not isinstance(parts, list) or len(parts) < 2:
            raise ValueError("birlikte atma en az 2 taş")
        return make_multi([_one(x) for x in parts])
    return _one(d)


def record_tel(r, meta: dict) -> dict:
    ev = []
    for i, e in enumerate(r.events):
        if e.kind == "play":
            ev.append({"player": e.player, "tile": list(e.tile), "side": e.side})
            if i in r.joined:                              # birlikte atma: sonraki olayla tek hamle
                ev[-1]["with_next"] = True
        else:
            ev.append({"player": e.player, e.kind: True})
    res = r.result
    return {"mode": "tel", "players": r.n, "teams": r.teams, "draw": r.draw_batch, "knockout": r.knockout,
            "initial_hands": [[list(t) for t in h] for h in r.initial_hands],
            "initial_boneyard": [list(t) for t in r.initial_boneyard], "starter": r.starter,
            "forced_opening": list(r.forced_opening) if r.forced_opening else None, "events": ev,
            "plays": [list(x) for x in r.plays],
            "result": {"reason": res.reason, "winner": res.winner, "points": res.points, "pot_add": res.pot_add,
                       "totals": list(res.totals), "side_points": list(res.side_points),
                       "last_tile_player": res.last_tile_player, "finisher": res.finisher},
            "meta": meta}


class TelefonGame(DemoGame):
    def __init__(self, seed: Optional[str] = None, bot: Optional[str] = None, record_to: Optional[str] = None,
                 room_id: str = "", players: int = 4, human_seats: Optional[Sequence[int]] = None,
                 teams: bool = True, draw: int = 2, knockout: bool = True, dominant: int = DEFAULT_DOMINANT):
        self.knockout = bool(knockout)
        self.dominant = dominant if dominant in DOMINANT_CHOICES else DEFAULT_DOMINANT
        self.tel_teams = bool(teams) and players == 4
        self.tel_draw = draw if players != 4 else 2       # 4 kişide bazar yok
        self.last_points = 0                               # son oynayışın yazdırdığı puan
        super().__init__(seed=seed, bot=bot or TEL_BOT, room_id=room_id, players=players, human_seats=human_seats,
                         teams=teams, draw=draw if draw in (1, 2) else 2,
                         record_to=record_to if record_to is not None else record_path_tel())
        self.draw = self.tel_draw
        self.series = [0] * self.match.nsides             # genel skor (maç başına 1 ya da 2, dominant)

    def _new_match(self):
        return TelefonMatch(self.seed, self.players, teams=self.tel_teams, draw=self.tel_draw,
                            knockout=self.knockout, dominant=self.dominant)

    # -- yayın yardımcıları
    def move_dict(self, mv: Move) -> dict:
        d = tel_move_to_dict(mv)
        d["points"] = self.last_points
        return d

    def board_payload(self) -> dict:
        b = self.round.board
        return {"board": [list(t) for t in b.line], "arms": {"up": [list(t) for t in b.up], "down": [list(t) for t in b.down]},
                "spinner": b.spin if b.spin is not None else -1}

    def human_move(self, player: int, data: dict) -> Move:
        r = self.round
        if r is None or r.is_over or r.current_player != player or player in self.taken_over:
            raise IllegalMove("Şimdi senin sıran değil!")
        if self.must_draw(player):
            raise IllegalMove("Önce bazardan çek")
        mv = tel_move_from_dict(data, board_empty=not r.board.line)
        self._apply(mv)
        return mv

    def _apply(self, mv: Move) -> None:
        n = len(self.round.plays)
        super()._apply(mv)
        self.last_points = self.round.plays[-1][1] if len(self.round.plays) > n else 0

    def _finish_round(self) -> None:
        r = self.round
        meta = {"match_seed": self.seed, "round_no": self.match.round_no, "human_seats": list(self.human_seats),
                "bots": self.bot, "match_before": self.match_before, "room": self.room_id,
                "bot_takeover": sorted(self.round_takeover), "redeals": self.match.last_redeals,
                "dominant": self.dominant}
        rec = record_tel(r, meta)
        self.records.append(rec)
        if self.record_to:
            import json
            d = os.path.dirname(self.record_to)
            if d:
                os.makedirs(d, exist_ok=True)
            with open(self.record_to, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self.match.apply_result(r.result)
        self.last_result = r.result
        if self.match.winner is not None:
            self.series[self.match.winner] += self.match.series_points

    def visible_hand(self, player: int) -> list:
        wait = set(self.pending.get(player, ()))
        return [t for t in self.round.hand(player) if t not in wait]

    def public_match(self) -> dict:
        m, r = self.match, self.round
        live = list(m.score)
        if r is not None and not r.is_over:                # tur içinde yazılanlar canlı görünür
            live = [a + b for a, b in zip(live, r.side_points)]
        return {**m.public_state(), "score": live, "pending": [0] * m.nsides, "unlocked": [True] * m.nsides,
                "series": list(self.series)}

    def state_for(self, player: int, names: dict, seat_names: Optional[dict] = None) -> dict:
        r = self.round
        moves = []
        if (r is not None and not r.is_over and r.current_player == player and player not in self.taken_over
                and not self.must_draw(player)):
            moves = [tel_move_to_dict(m) for m in r.legal_moves()]
        waiting = sum(len(v) for v in self.pending.values())
        sizes = list(r.hand_sizes()) if r else [7] * self.players
        for p, v in self.pending.items():
            sizes[p] -= len(v)
        b = r.board if r else None
        line = b.line if b else []
        ends = {s: b.end(s) for s in b.open_sides()} if b and line else {}
        return {
            "type": "game_state",
            "game": "telefon",
            "num_players": self.players,
            "teams": self.tel_teams,
            "draw": self.draw,
            "boneyard_size": len(r.boneyard) + waiting if r is not None and self.players < 4 else 0,
            "must_draw": self.must_draw(player),
            "board": [list(t) for t in line],
            "arms": {"up": [list(t) for t in b.up], "down": [list(t) for t in b.down]} if b else {"up": [], "down": []},
            "spinner": b.spin if b and b.spin is not None else -1,
            "spinner_open": bool(b and b.spinner_open),
            "ends": ends,
            "your_hand": [list(t) for t in self.visible_hand(player)] if r else [],
            "your_index": player,
            "current_player": r.current_player if r else -1,
            "is_your_turn": bool(moves),
            "legal_moves": moves,
            "left_val": ends.get("L", -1),
            "right_val": ends.get("R", -1),
            "hand_sizes": sizes,
            "pass_count": r.consecutive_passes if r else 0,
            "is_game_over": self.round_over,
            "team_scores": self.public_match()["score"],
            "round_points": list(r.side_points) if r else [0] * self.match.nsides,
            "players": names,
            "seat_names": seat_names if seat_names is not None else {},
            "bot_seats": list(self.bot_controlled()),
            "missing_numbers": [[False] * 7 for _ in range(self.players)],
            "match": self.public_match(),
        }

    def round_over_message(self) -> dict:
        r, res, m = self.round, self.last_result, self.match
        names = ({0: "Takım A", 1: "Takım B"} if self.tel_teams else {i: f"P{i + 1}" for i in range(self.players)})
        if self.team_labels is not None:
            names = dict(enumerate(self.team_labels[:m.nsides]))
        if res.reason == "knockout":
            line1 = f"Tur {m.round_no}: {names[res.winner]} 35 yazdı, nokaut"
        elif res.winner is None:
            line1 = f"Tur {m.round_no}: kapandı, eşitlik (+{res.pot_add} havuza)"
        else:
            how = "bitirdi" if res.reason == "out" else "kapanma"
            line1 = f"Tur {m.round_no}: {names[res.winner]} kazandı, {how}, {res.points} puan"
        board = " - ".join(f"{names[i]} {s}" for i, s in enumerate(m.score))
        line2 = f"Maç: {board} (hedef {m.target})"
        if m.winner is not None:
            line2 = f"MAÇ BİTTİ: {names[m.winner]} kazandı ({m.series_points}-0)! {board}"
        elif m.extra_round:
            line2 += " · ek tur"
        return {
            "type": "game_over",
            "game": "telefon",
            "team_a_score": res.totals[0],
            "team_b_score": res.totals[1],
            "counted": list(res.totals),
            "teams": self.tel_teams,
            "winner": line1 + "\n" + line2,
            "hands": [[list(t) for t in r.hand(i)] for i in range(self.players)],
            "num_players": self.players,
            "reason": res.reason,
            "round_winner_team": res.winner,
            "match": self.public_match(),
            "match_winner": m.winner,
            "round_no": m.round_no,
            "points": res.points,
            "pot_add": res.pot_add if res.winner is None else 0,
            "waiting13": 0,
            "round_points": list(res.side_points),
            "series_points": m.series_points if m.winner is not None else 0,
            "series": list(self.series),
            "extra_round": m.extra_round,
        }
