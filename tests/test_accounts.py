"""
Hesap ve arkadaş testleri (Ü3, store.py + accounts.py). Yerelde SQLite; Postgres (Neon) adresi DATABASE_URL ile.

T-HS1 Depo: misafir hesabı, anahtarla bulma (anahtarın kendisi saklanmaz), ad temizleme/geçersiz ad, yeniden açınca
      kayıt kalır (kalıcılık), arkadaş kodu tek ve okunaklı.
T-HS2 Arkadaşlar: kodla ekleme iki yönlü, tekrar ekleme çift kayıt yapmaz, kendini ve bilinmeyen kodu eklemez,
      küçük harf/boşluklu kod kabul, silme iki yönden, hesap silinince arkadaşlıkları da gider.
T-HS3 HTTP: /api/guest, /api/me (anahtarsız/yanlış anahtar 401), ad değiştirme, arkadaş ekle/listele/sil;
      yanıtlarda iç kimlik ve anahtar özeti yok.
T-HS4 DATABASE_URL Postgres ise canlı veritabanında aynı akış (adres yoksa atlanır).
"""

import os
import sqlite3
import tempfile
import unittest

import store as store_mod
from store import CODE_ALPHABET, CODE_LEN, Store, StoreError, secret_hash


def _mem():
    return Store("sqlite:///:memory:")


def test_HS1_guest_and_persistence():
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "sub", "app.db")
        s = Store("sqlite:///" + path)
        u, secret = s.create_guest("  Murad   Əli ")
        assert u["name"] == "Murad Əli", u
        assert len(u["friend_code"]) == CODE_LEN and all(c in CODE_ALPHABET for c in u["friend_code"])
        assert s.user_by_secret(secret)["id"] == u["id"]
        assert s.user_by_secret(secret + "x") is None and s.user_by_secret("") is None and s.user_by_secret(None) is None
        s.close()
        # anahtarın kendisi veritabanında yok, yalnız özeti
        raw = sqlite3.connect(path)
        subs = [r[0] for r in raw.execute("SELECT subject FROM identities")]
        dump = "\n".join(raw.iterdump())
        raw.close()
        assert subs == [secret_hash(secret)] and secret not in dump
        # yeniden açınca kayıt duruyor
        s2 = Store("sqlite:///" + path)
        assert s2.user_by_secret(secret)["name"] == "Murad Əli"
        assert s2.rename(u["id"], "Yeni")["name"] == "Yeni"
        s2.close()
    s = _mem()
    for bad in ("", "   ", "x" * 21, "a\x00b", None, 5):
        try:
            s.create_guest(bad)
        except StoreError as e:
            assert e.code == "name_invalid"
        else:
            raise AssertionError(f"geçersiz ad kabul edildi: {bad!r}")
    assert s.create_guest("x" * 20)[0]["name"] == "x" * 20
    codes = {s.create_guest("a")[0]["friend_code"] for _ in range(50)}
    assert len(codes) == 50


def test_HS2_friends():
    s = _mem()
    a, _ = s.create_guest("Ali")
    b, _ = s.create_guest("Banu")
    c, _ = s.create_guest("Cavid")
    assert s.add_friend(a["id"], " " + b["friend_code"].lower() + " ")["id"] == b["id"]
    s.add_friend(b["id"], a["friend_code"])            # tekrar (öbür yönden): çift kayıt yok
    assert [f["id"] for f in s.friends(a["id"])] == [b["id"]]
    assert [f["id"] for f in s.friends(b["id"])] == [a["id"]]
    assert s.friends(c["id"]) == []
    for code, err in ((a["friend_code"], "friend_self"), ("ZZZZZZ", "friend_not_found"), ("", "friend_not_found")):
        try:
            s.add_friend(a["id"], code)
        except StoreError as e:
            assert e.code == err, (code, e.code)
        else:
            raise AssertionError(code)
    s.add_friend(a["id"], c["friend_code"])
    assert [f["name"] for f in s.friends(a["id"])] == ["Banu", "Cavid"]
    s.remove_friend(b["id"], a["friend_code"])         # silme iki yönden
    assert [f["id"] for f in s.friends(a["id"])] == [c["id"]] and s.friends(b["id"]) == []
    s.delete_user(c["id"])
    assert s.friends(a["id"]) == [] and s.get_user(c["id"]) is None
    old = store_mod.FRIENDS_MAX
    store_mod.FRIENDS_MAX = 1
    try:
        s.add_friend(a["id"], b["friend_code"])
        d, _ = s.create_guest("Dilan")
        try:
            s.add_friend(d["id"], a["friend_code"])
        except StoreError as e:
            assert e.code == "friends_full"
        else:
            raise AssertionError("sınır yok")
    finally:
        store_mod.FRIENDS_MAX = old


def _client():
    from fastapi.testclient import TestClient
    import accounts
    import main
    accounts.use_store(_mem())
    return TestClient(main.app), accounts


def test_HS3_http():
    c, accounts = _client()
    try:
        assert c.get("/api/me").status_code == 401
        assert c.get("/api/me", headers={"Authorization": "Bearer yok"}).status_code == 401
        assert c.post("/api/guest", json={"name": ""}).status_code == 400
        r = c.post("/api/guest", json={"name": "Ali"})
        assert r.status_code == 200, r.text
        j = r.json()
        sa = j["secret"]
        assert set(j["user"]) == {"name", "friend_code"}, j
        ha = {"Authorization": f"Bearer {sa}"}
        assert c.get("/api/me", headers=ha).json()["user"]["name"] == "Ali"
        assert c.get("/api/me", headers={"Authorization": sa}).status_code == 401     # şemasız
        assert c.patch("/api/me", headers=ha, json={"name": "Ali B"}).json()["user"]["name"] == "Ali B"
        assert c.patch("/api/me", headers=ha, json={"name": "x" * 30}).status_code == 400
        b = c.post("/api/guest", json={"name": "Banu"}).json()
        hb = {"Authorization": f"Bearer {b['secret']}"}
        assert c.post("/api/friends", headers=ha, json={"code": "ZZZZZZ"}).status_code == 404
        r = c.post("/api/friends", headers=ha, json={"code": b["user"]["friend_code"]})
        assert r.status_code == 200 and r.json()["friend"] == b["user"], r.text
        fl = c.get("/api/friends", headers=hb).json()["friends"]
        assert fl == [{"name": "Ali B", "friend_code": j["user"]["friend_code"]}], fl
        for body in (r.text, c.get("/api/friends", headers=hb).text, c.get("/api/me", headers=ha).text):
            assert '"id"' not in body and secret_hash(sa) not in body and sa not in body
        assert c.post("/api/friends", json={"code": b["user"]["friend_code"]}).status_code == 401
        assert c.delete(f"/api/friends/{j['user']['friend_code']}", headers=hb).status_code == 200
        assert c.get("/api/friends", headers=ha).json()["friends"] == []
        assert c.delete("/api/me", headers=hb).status_code == 200
        assert c.get("/api/me", headers=hb).status_code == 401
    finally:
        accounts.use_store(None)


def test_HS4_postgres_if_configured():
    url = os.environ.get("DATABASE_URL", "")
    if not url.startswith(("postgres://", "postgresql://")):
        raise unittest.SkipTest("DATABASE_URL Postgres değil")
    s = Store(url)
    a, sa = s.create_guest("hs4-a")
    b, _ = s.create_guest("hs4-b")
    try:
        assert s.user_by_secret(sa)["id"] == a["id"]
        s.add_friend(a["id"], b["friend_code"])
        s.add_friend(a["id"], b["friend_code"])
        assert [f["id"] for f in s.friends(b["id"])] == [a["id"]]
        # Neon uyuyunca bağlantı düşer: kapalı bağlantıda bir kez yeniden bağlanır
        s._conn.close()
        assert s.user_by_secret(sa)["id"] == a["id"]
        # gerçek SQL hatası yeniden bağlanmayla gizlenmez
        try:
            s._exec("SELECT * FROM yok_tablo")
        except Exception as e:
            assert type(e).__name__ == "UndefinedTable", type(e).__name__
        else:
            raise AssertionError("SQL hatası yutuldu")
    finally:
        s.delete_user(a["id"])
        s.delete_user(b["id"])
        s.close()


def test_HS5_reconnect_when_connection_dropped():
    """T-HS5 Postgres yolu sahte bağlantıyla (Neon adresi gerekmez): düşmüş bağlantıda bir kez yeniden bağlanır;
    açık bağlantıdaki SQL hatası yeniden bağlanmayla gizlenmez."""

    class Wrap:                                   # %s yer tutuculu sürücüyü SQLite üstünde taklit eder
        def __init__(self):
            self.c = sqlite3.connect(":memory:", isolation_level=None)
            self.closed = False

        def cursor(self):
            cur = self.c.cursor()
            ex = cur.execute

            class C:
                description = None

                def execute(_, sql, args=()):
                    ex(sql.replace("%s", "?"), args)
                    C.description = cur.description

                def fetchall(_):
                    return cur.fetchall()

                def close(_):
                    cur.close()
            return C()

    class Dead:
        closed = True

        def cursor(self):
            raise ConnectionError("bağlantı düştü")

    s = _mem()
    s.postgres = True
    made = []
    s._pg_connect = lambda: made.append(Wrap()) or made[-1]
    s._conn = Dead()
    s._exec(store_mod.SCHEMA[0])                  # yeniden bağlanıp tabloyu kurar
    assert len(made) == 1
    for q in store_mod.SCHEMA[1:]:
        s._exec(q)
    u, sec = s.create_guest("Ali")
    assert s.user_by_secret(sec)["id"] == u["id"] and len(made) == 1
    try:
        s._exec("SELECT * FROM yok_tablo")
    except sqlite3.OperationalError:
        pass
    else:
        raise AssertionError("SQL hatası yutuldu")
    assert len(made) == 1                          # açık bağlantıda yeniden bağlanma yok
