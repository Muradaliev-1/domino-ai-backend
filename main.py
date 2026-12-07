"""
main.py - Domino AI Backend
===========================
FastAPI + WebSocket ile gerçek zamanlı domino oyunu. 2 insan (P1, P3 = Takım A) vs 2 bot (P2, P4 = Takım B).

Katmanlar (Ü1): roomhub.py oda katmanı (oyundan bağımsız: oda, koltuk, davet kodu, eşleşme, yeniden bağlanma,
bot devralma); domino_session.py dominonun bu katmana takılan kısmı; game.py oyun mantığı (testlenebilir).
Motor, kurallar ve bot: uygulamanın kendi `domino` paketi (tez reposundan çatallandı, kaynak commit DOMINO_VERSION, A-11).
Bot gizli elleri görmez: yalnız kendi gözlemi + yasal hamleler + public maç durumu (game.bot_decide).

Çalıştırma:
    pip install -r requirements.txt
    uvicorn main:app --host 0.0.0.0 --port 8000

Ortam değişkenleri (isteğe bağlı): DOMINO_BOT (varsayılan: game.DEFAULT_BOT), DOMINO_RECORD_PATH
(varsayılan records/demo.jsonl), DOMINO_BOT_DELAY (bot hamlesinden sonra bekleme, sn, varsayılan 0.8),
DOMINO_RECONNECT_GRACE (kopan koltuğun tutulduğu süre, sn, varsayılan 60).
DATABASE_URL (hesap/arkadaş kaydı; Neon Postgres adresi, yoksa yerel SQLite data/app.db, A-18).
"""

import os
from typing import Optional
from pathlib import Path

from fastapi import FastAPI, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, PlainTextResponse

import accounts
import presence
import domino_session
import roomhub
from domino_session import DominoRoom, same_player  # noqa: F401  (testler main.same_player kullanır)
from game import bot_name, domino_version, record_path
from roomhub import CODE_ALPHABET, rooms, waiting_rooms  # noqa: F401

# domino oda katmanına takılı (ikinci oyun gelince oyun seçimine göre)
roomhub.install(DominoRoom)
GameRoom = DominoRoom


app = FastAPI(title="Domino AI")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# Ü3 hesap ve arkadaşlar (uygulama geneli, kalıcı kayıt: store.py)
app.include_router(accounts.router)
app.include_router(presence.router)              # çevrimiçi durum, masaya çağırma (A-19)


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
                             level: Optional[str] = None, teams: Optional[str] = None, draw: Optional[str] = None,
                             game: Optional[str] = None, knockout: Optional[str] = None, dominant: Optional[str] = None):
    # domino seçenekleri: yapay zekâ seviyesi (A-12), takımlı/takımsız ve çekiş (F-08), oyun türü ve Telefon ayarları
    # (F-07); oda katmanı yalnız taşır
    await roomhub.serve(ws, player_name, token=token, mode=mode, create=create, code=code, opts={"level": level, "teams": teams, "draw": draw,
                                                                                    "game": game, "knockout": knockout,
                                                                                    "dominant": dominant})


# Frontend static dosyaları (build sonrası)
frontend_path = Path("frontend/dist")
if frontend_path.exists():
    app.mount("/assets", StaticFiles(directory=str(frontend_path / "assets")), name="assets")

    @app.get("/{full_path:path}")
    async def serve_frontend(full_path: str):
        return FileResponse(str(frontend_path / "index.html"))
