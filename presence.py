"""
presence.py - çevrimiçi durum ve arkadaşı masaya çağırma (Ü3, A-19)
===================================================================
Uygulama açıkken hesap sunucuya ayrı bir canlı bağlantı açar (`/api/live`). Yalnız arkadaşlar birbirinin çevrimiçi
olup olmadığını görür; hangi masada olduğu gösterilmez. Kayıt bellekte (kalıcı değil): sunucu yeniden başlayınca
istemciler yeniden bağlanır.

    WS   /api/live    ilk mesaj {"type": "auth", "secret"} -> {"type": "hello", "online": [arkadaş kodları]}
                      sonra sunucudan: {"type": "presence", "code", "online"}, {"type": "invite", "from", "from_code", "table"}
                      istemciden: {"type": "ping"} -> {"type": "pong"}
    POST /api/invite  {"code": arkadaş kodu, "table_token": masadaki koltuğun jetonu} -> {"sent": true}

Çağrı kuralları: çağıran o masada oturuyor olmalı (koltuk jetonu, roomhub.find_seat), masa özel, oyun başlamamış,
boş koltuk var; çağrılan arkadaşı ve çevrimiçi; aynı kişiyi INVITE_GAP sn'de bir kez.
"""

import asyncio
import json
import time
from typing import Dict, Optional, Set, Tuple

from fastapi import APIRouter, Body, Header, HTTPException, WebSocket, WebSocketDisconnect

import accounts
import roomhub

router = APIRouter(prefix="/api")

INVITE_GAP = 15.0
AUTH_TIMEOUT = 10.0

# hesap id -> açık canlı bağlantıları (aynı hesap birden çok sekme/cihaz)
online: Dict[str, Set[WebSocket]] = {}
# (çağıran id, çağrılan id) -> son çağrı anı
_last_invite: Dict[Tuple[str, str], float] = {}


def is_online(uid: str) -> bool:
    return bool(online.get(uid))


async def _send(ws: WebSocket, msg: dict) -> None:
    try:
        await ws.send_text(json.dumps(msg, ensure_ascii=False))
    except Exception:
        pass


async def _send_user(uid: str, msg: dict) -> int:
    socks = list(online.get(uid, ()))
    for ws in socks:
        await _send(ws, msg)
    return len(socks)


async def _announce(user: dict, on: bool) -> None:
    """Çevrimiçi arkadaşlara bu hesabın durumunu bildir."""
    friends = await asyncio.to_thread(accounts.store().friends, user["id"])
    for f in friends:
        if is_online(f["id"]):
            await _send_user(f["id"], {"type": "presence", "code": user["friend_code"], "online": on})


@router.websocket("/live")
async def live(ws: WebSocket):
    await ws.accept()
    try:
        first = json.loads(await asyncio.wait_for(ws.receive_text(), AUTH_TIMEOUT))
        secret = first.get("secret") if isinstance(first, dict) and first.get("type") == "auth" else None
    except Exception:
        secret = None
    user = await asyncio.to_thread(accounts.store().user_by_secret, secret) if secret else None
    if not user:
        await _send(ws, {"type": "error", "reason": "auth_required"})
        try:
            await ws.close(code=4401)
        except Exception:
            pass
        return
    uid = user["id"]
    socks = online.setdefault(uid, set())
    first_sock = not socks
    socks.add(ws)
    try:
        friends = await asyncio.to_thread(accounts.store().friends, uid)
        await _send(ws, {"type": "hello", "online": [f["friend_code"] for f in friends if is_online(f["id"])]})
        if first_sock:
            await _announce(user, True)
        while True:
            msg = json.loads(await ws.receive_text())
            if isinstance(msg, dict) and msg.get("type") == "ping":
                await _send(ws, {"type": "pong"})
    except WebSocketDisconnect:
        pass
    except Exception as ex:
        print(f"[live] Hata: {ex}")
    finally:
        socks = online.get(uid, set())
        socks.discard(ws)
        if not socks:
            online.pop(uid, None)
            # ayrı görev: kapanan bağlantının görevi iptal edilse de bildirim gider
            asyncio.create_task(_announce_quiet(user, False))


async def _announce_quiet(user: dict, on: bool) -> None:
    try:
        await _announce(user, on)
    except Exception as ex:
        print(f"[live] Bildirim hatası: {ex}")


@router.post("/invite")
async def invite(body: dict = Body(...), authorization: Optional[str] = Header(None)):
    me = await asyncio.to_thread(accounts._me, authorization)
    friend = await asyncio.to_thread(accounts.store().user_by_code, body.get("code"))
    if not friend or friend["id"] not in {f["id"] for f in await asyncio.to_thread(accounts.store().friends, me["id"])}:
        raise HTTPException(404, "friend_not_found")
    seat = roomhub.find_seat(body.get("table_token") if isinstance(body.get("table_token"), str) else None)
    if seat is None:
        raise HTTPException(400, "no_table")
    room_id, room, _slot = seat
    if not room.private or room.game_started or not room.open_seats():
        raise HTTPException(400, "no_table")
    if not is_online(friend["id"]):
        raise HTTPException(400, "friend_offline")
    key = (me["id"], friend["id"])
    now = time.monotonic()
    if now - _last_invite.get(key, -INVITE_GAP) < INVITE_GAP:
        raise HTTPException(429, "too_soon")
    _last_invite[key] = now
    await _send_user(friend["id"], {"type": "invite", "from": me["name"], "from_code": me["friend_code"], "table": room_id})
    return {"sent": True}
