"""
accounts.py - hesap ve arkadaş HTTP uçları (Ü3), uygulama geneli; oyun katmanına dokunmaz.
==========================================================================================
Kimlik: `Authorization: Bearer <gizli anahtar>` (misafir hesabı açılırken bir kez verilir, istemci saklar).
Başkasına yalnız ad ve arkadaş kodu gösterilir; iç kimlik (id) ve anahtar hiç dışarı çıkmaz.

    POST   /api/guest              {"name"}  -> {"secret", "user"}   yeni misafir hesabı
    GET    /api/me                           -> {"user"}
    PATCH  /api/me                 {"name"}  -> {"user"}
    DELETE /api/me                           -> {}                  hesabı ve arkadaşlıkları sil
    GET    /api/friends                      -> {"friends": [{"name", "friend_code", "online"}]}
    POST   /api/friends            {"code"}  -> {"friend"}          kodla ekle (iki yönlü, A-19); yanlış kod sınırı 429
    DELETE /api/friends/{code}               -> {}

Çevrimiçi durum ve masaya çağırma: presence.py.
"""

import threading
import time
from typing import Dict, List, Optional

from fastapi import APIRouter, Body, Header, HTTPException

from store import Store, StoreError

router = APIRouter(prefix="/api")
_store: Optional[Store] = None

# Kod tahminine karşı (A-19): bir hesap BAD_CODE_WINDOW sn içinde en çok BAD_CODE_MAX yanlış arkadaş kodu girebilir
BAD_CODE_MAX = 10
BAD_CODE_WINDOW = 600.0
_bad_codes: Dict[str, List[float]] = {}
_bad_lock = threading.Lock()


def _too_many_bad(uid: str, add: bool = False) -> bool:
    now = time.monotonic()
    with _bad_lock:
        lst = [t for t in _bad_codes.get(uid, []) if now - t < BAD_CODE_WINDOW]
        if add:
            lst.append(now)
        if lst:
            _bad_codes[uid] = lst
        else:
            _bad_codes.pop(uid, None)
        return len(lst) >= BAD_CODE_MAX


def use_store(s: Optional[Store]) -> None:
    """Testler bellek içi depo takar; canlıda ilk istekte DATABASE_URL'den kurulur."""
    global _store
    _store = s


def store() -> Store:
    global _store
    if _store is None:
        _store = Store()
    return _store


def public(u: dict) -> dict:
    return {"name": u["name"], "friend_code": u["friend_code"]}


def _me(authorization: Optional[str]) -> dict:
    scheme, _, secret = (authorization or "").partition(" ")
    u = store().user_by_secret(secret.strip()) if scheme.lower() == "bearer" else None
    if not u:
        raise HTTPException(401, "auth_required")
    return u


def _bad(e: StoreError):
    status = 404 if e.code == "friend_not_found" else 400
    return HTTPException(status, e.code)


@router.post("/guest")
def create_guest(body: dict = Body(...)):
    try:
        u, secret = store().create_guest(body.get("name"))
    except StoreError as e:
        raise _bad(e)
    return {"secret": secret, "user": public(u)}


@router.get("/me")
def get_me(authorization: Optional[str] = Header(None)):
    return {"user": public(_me(authorization))}


@router.patch("/me")
def patch_me(body: dict = Body(...), authorization: Optional[str] = Header(None)):
    u = _me(authorization)
    try:
        return {"user": public(store().rename(u["id"], body.get("name")))}
    except StoreError as e:
        raise _bad(e)


@router.delete("/me")
def delete_me(authorization: Optional[str] = Header(None)):
    store().delete_user(_me(authorization)["id"])
    return {}


@router.get("/friends")
def list_friends(authorization: Optional[str] = Header(None)):
    import presence  # döngüsel içe aktarma olmasın (presence accounts'u kullanır)
    return {"friends": [{**public(f), "online": presence.is_online(f["id"])}
                        for f in store().friends(_me(authorization)["id"])]}


@router.post("/friends")
def add_friend(body: dict = Body(...), authorization: Optional[str] = Header(None)):
    u = _me(authorization)
    if _too_many_bad(u["id"]):
        raise HTTPException(429, "too_many")
    try:
        return {"friend": public(store().add_friend(u["id"], body.get("code")))}
    except StoreError as e:
        if e.code == "friend_not_found":
            _too_many_bad(u["id"], add=True)
        raise _bad(e)


@router.delete("/friends/{code}")
def remove_friend(code: str, authorization: Optional[str] = Header(None)):
    store().remove_friend(_me(authorization)["id"], code)
    return {}
