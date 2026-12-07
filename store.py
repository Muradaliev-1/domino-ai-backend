"""
store.py - kalıcı kayıt (Ü3): hesap, giriş kimlikleri, arkadaşlar.
=====================================================================
Oyundan bağımsız (uygulama geneli, A-10). Oda/oyun durumu burada değil, bellekte kalır.

Veritabanı: `DATABASE_URL` (Neon Postgres, A-18) ya da yerelde/testte SQLite dosyası. SQL iki tarafta da geçerli
yazılır (ON CONFLICT, TEXT/BIGINT); yer tutucu `?`, Postgres'te `%s`'ye çevrilir. psycopg yalnız Postgres adresinde
içe aktarılır.

Misafir hesabı: sunucu rastgele bir gizli anahtar üretir, istemci saklar; veritabanında anahtarın kendisi değil
SHA-256 özeti tutulur (veritabanı sızsa da anahtar sızmaz). Apple/Google girişi sonra aynı `identities` tablosuna
(provider, subject) satırı olarak eklenir.

Arkadaş kodu: her hesabın 6 karakterli herkese açık kodu; arkadaş ekleme bu kodla. Ekleme iki yönlü kaydedilir
(kodu paylaşmak onay sayılır; istek/onay akışı açık soru U-15).
"""

import hashlib
import os
import secrets
import sqlite3
import threading
import time
from typing import List, Optional

CODE_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"   # karışan harfler (I, O, 0, 1) yok
CODE_LEN = 6
NAME_MAX = 20
FRIENDS_MAX = 200

SCHEMA = [
    """CREATE TABLE IF NOT EXISTS users (
        id TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        friend_code TEXT NOT NULL UNIQUE,
        created_at BIGINT NOT NULL,
        last_seen BIGINT NOT NULL
    )""",
    """CREATE TABLE IF NOT EXISTS identities (
        provider TEXT NOT NULL,
        subject TEXT NOT NULL,
        user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
        created_at BIGINT NOT NULL,
        PRIMARY KEY (provider, subject)
    )""",
    """CREATE TABLE IF NOT EXISTS friends (
        user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
        friend_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
        created_at BIGINT NOT NULL,
        PRIMARY KEY (user_id, friend_id)
    )""",
]


class StoreError(ValueError):
    """İstemcinin düzeltebileceği hata (geçersiz ad, bilinmeyen kod...). `code` istemcide çeviri anahtarı."""

    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


def clean_name(name) -> str:
    """Görünen ad: baştaki/sondaki boşluk atılır, iç boşluklar teke iner, 1..NAME_MAX karakter, kontrol karakteri yok."""
    if not isinstance(name, str):
        raise StoreError("name_invalid")
    n = " ".join(name.split())
    if not n or len(n) > NAME_MAX or any(ord(c) < 32 or ord(c) == 127 for c in n):
        raise StoreError("name_invalid")
    return n


def secret_hash(secret: str) -> str:
    return hashlib.sha256(secret.encode("utf-8")).hexdigest()


def norm_code(code) -> str:
    return "".join(ch for ch in str(code or "").upper() if ch.isalnum())


class Store:
    def __init__(self, url: Optional[str] = None):
        url = url or os.environ.get("DATABASE_URL") or "sqlite:///data/app.db"
        self.postgres = url.startswith(("postgres://", "postgresql://"))
        self._lock = threading.Lock()
        self._url = url
        if self.postgres:
            self._conn = self._pg_connect()
        else:
            path = url[len("sqlite:///"):] if url.startswith("sqlite:///") else url
            if path != ":memory:" and os.path.dirname(path):
                os.makedirs(os.path.dirname(path), exist_ok=True)
            self._conn = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
            self._conn.execute("PRAGMA foreign_keys = ON")
        for s in SCHEMA:
            self._exec(s)

    # --- alt katman ---
    def _exec(self, sql: str, args: tuple = ()) -> list:
        if self.postgres:
            sql = sql.replace("?", "%s")
        with self._lock:
            try:
                return self._run(sql, args)
            except Exception as e:
                # Neon boşta kalınca hesaplamayı uyutur, açık bağlantı düşer: bir kez yeniden bağlan ve tekrarla.
                # Bağlantı açıksa hata gerçek bir SQL hatasıdır, tekrarlanmaz.
                if not self.postgres or not self._conn.closed:
                    raise
                print(f"[store] Postgres bağlantısı düşmüş ({type(e).__name__}), yeniden bağlanılıyor")
                self._conn = self._pg_connect()
                return self._run(sql, args)

    def _pg_connect(self):
        import psycopg  # yalnız Postgres adresinde gerekir (requirements.txt)
        return psycopg.connect(self._url, autocommit=True)

    def _run(self, sql: str, args: tuple) -> list:
        cur = self._conn.cursor()
        try:
            cur.execute(sql, args)
            return cur.fetchall() if cur.description else []
        finally:
            cur.close()

    def close(self):
        self._conn.close()

    @staticmethod
    def _user(row) -> Optional[dict]:
        if not row:
            return None
        return {"id": row[0], "name": row[1], "friend_code": row[2]}

    def _new_code(self) -> str:
        while True:
            c = "".join(secrets.choice(CODE_ALPHABET) for _ in range(CODE_LEN))
            if not self._exec("SELECT 1 FROM users WHERE friend_code = ?", (c,)):
                return c

    # --- hesap ---
    def create_guest(self, name) -> tuple:
        """Yeni misafir hesabı: (kullanıcı, gizli anahtar). Anahtar yalnız burada döner, saklanmaz."""
        n = clean_name(name)
        uid = secrets.token_hex(12)
        secret = secrets.token_urlsafe(32)
        now = int(time.time())
        self._exec("INSERT INTO users (id, name, friend_code, created_at, last_seen) VALUES (?, ?, ?, ?, ?)",
                   (uid, n, self._new_code(), now, now))
        self._exec("INSERT INTO identities (provider, subject, user_id, created_at) VALUES (?, ?, ?, ?)",
                   ("guest", secret_hash(secret), uid, now))
        return self.get_user(uid), secret

    def get_user(self, uid: str) -> Optional[dict]:
        rows = self._exec("SELECT id, name, friend_code FROM users WHERE id = ?", (uid,))
        return self._user(rows[0] if rows else None)

    def user_by_secret(self, secret) -> Optional[dict]:
        if not isinstance(secret, str) or not secret:
            return None
        rows = self._exec("SELECT u.id, u.name, u.friend_code FROM identities i JOIN users u ON u.id = i.user_id "
                          "WHERE i.provider = ? AND i.subject = ?", ("guest", secret_hash(secret)))
        u = self._user(rows[0] if rows else None)
        if u:
            self._exec("UPDATE users SET last_seen = ? WHERE id = ?", (int(time.time()), u["id"]))
        return u

    def user_by_code(self, code) -> Optional[dict]:
        rows = self._exec("SELECT id, name, friend_code FROM users WHERE friend_code = ?", (norm_code(code),))
        return self._user(rows[0] if rows else None)

    def rename(self, uid: str, name) -> dict:
        self._exec("UPDATE users SET name = ? WHERE id = ?", (clean_name(name), uid))
        return self.get_user(uid)

    def delete_user(self, uid: str) -> None:
        """Hesabı ve ona bağlı her şeyi sil (kimlikler, iki yöndeki arkadaşlıklar)."""
        self._exec("DELETE FROM friends WHERE user_id = ? OR friend_id = ?", (uid, uid))
        self._exec("DELETE FROM identities WHERE user_id = ?", (uid,))
        self._exec("DELETE FROM users WHERE id = ?", (uid,))

    # --- arkadaşlar ---
    def add_friend(self, uid: str, code) -> dict:
        other = self.user_by_code(code)
        if not other:
            raise StoreError("friend_not_found")
        if other["id"] == uid:
            raise StoreError("friend_self")
        if len(self.friends(uid)) >= FRIENDS_MAX or len(self.friends(other["id"])) >= FRIENDS_MAX:
            raise StoreError("friends_full")
        now = int(time.time())
        for a, b in ((uid, other["id"]), (other["id"], uid)):
            self._exec("INSERT INTO friends (user_id, friend_id, created_at) VALUES (?, ?, ?) "
                       "ON CONFLICT (user_id, friend_id) DO NOTHING", (a, b, now))
        return other

    def remove_friend(self, uid: str, code) -> None:
        other = self.user_by_code(code)
        if not other:
            return
        self._exec("DELETE FROM friends WHERE (user_id = ? AND friend_id = ?) OR (user_id = ? AND friend_id = ?)",
                   (uid, other["id"], other["id"], uid))

    def friends(self, uid: str) -> List[dict]:
        rows = self._exec("SELECT u.id, u.name, u.friend_code FROM friends f JOIN users u ON u.id = f.friend_id "
                          "WHERE f.user_id = ? ORDER BY u.name, u.friend_code", (uid,))
        return [self._user(r) for r in rows]
