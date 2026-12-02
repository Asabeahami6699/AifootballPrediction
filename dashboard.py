#!/usr/bin/env python3
"""
dashboard.py - Interactive web dashboard for edge.py (Top-5 European Leagues
xG + Dixon-Coles + Elo match predictor, walk-forward backtest & bankroll tracker).

Run:
    python dashboard.py
    # Then open http://127.0.0.1:8000
"""
import argparse
import base64
from contextlib import asynccontextmanager
import datetime as dt
import json
import os
# Prevent OpenBLAS/OMP multi-thread futex contention on low-vCPU cloud containers (e.g. Render 0.1 vCPU)
for _blas_var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_blas_var, "1")
from pathlib import Path
import secrets
import threading
import uuid

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
import uvicorn

import alerts
import db
import edge
import match_intel
import specials
import tracker

APP_DIR = Path(__file__).resolve().parent
STATIC_DIR = APP_DIR / "static"
BETS_FILE = edge.CACHE / "bets.json"

# In-memory warm cache so UI interactions are instantaneous
_lock = threading.Lock()
_refresh_lock = threading.Lock()
_state = {
    "hist": None,
    "live": None,
    "upcoming": None,
    "ratings": None,
    "predictions": None,
    "backtests": {},
    "loaded_at": None,
    "auto_refresh_min": max(5, int(os.environ.get("AUTO_REFRESH_MIN", "30"))),
    "next_auto_run": None,
    "warming": False,
    "ready": False,
    "stage": "starting",
    "last_error": None,
}


def _startup_and_scheduler():
    """Background warmup on boot + 30-min automated refresh & settlement loop."""
    _state["warming"] = True
    try:
        print("[startup] Warming up 27-league models & live predictions...", flush=True)
        _ensure_loaded()
        _state["ready"] = True
        _state["last_error"] = None
        print(
            f"[startup] Ready! {len(_state['hist']):,} matches loaded · "
            f"auto-refresh every {_state['auto_refresh_min']}m (next at {_state['next_auto_run']})",
            flush=True,
        )
    except Exception as e:
        _state["last_error"] = str(e)
        print(f"[startup] Warmup error: {e}", flush=True)
    finally:
        _state["warming"] = False

    _auto_scheduler_loop(_state["auto_refresh_min"])


@asynccontextmanager
async def _lifespan(app: FastAPI):
    t = threading.Thread(target=_startup_and_scheduler, daemon=True)
    t.start()
    yield


app = FastAPI(title="ProtocolGH AI Odds — Football Value & xG Predictor", lifespan=_lifespan)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.middleware("http")
async def _optional_basic_auth(request: Request, call_next):
    """
    Protect the dashboard with HTTP Basic Auth whenever APP_PASSWORD env var is set.
    Leaves /health open for cloud platform health checks, and stays open locally when unset.
    """
    pw = os.environ.get("APP_PASSWORD", "").strip()
    if not pw or request.url.path in ("/health", "/favicon.ico", "/manifest.webmanifest", "/apple-touch-icon.png", "/sw.js") or request.url.path.startswith("/static/"):
        return await call_next(request)

    expected_user = os.environ.get("APP_USER", "admin").strip() or "admin"
    auth = request.headers.get("Authorization", "")
    if auth.startswith("Basic "):
        try:
            decoded = base64.b64decode(auth[6:]).decode("utf-8")
            u, p = decoded.split(":", 1)
            if secrets.compare_digest(u, expected_user) and secrets.compare_digest(p, pw):
                return await call_next(request)
        except Exception:
            pass

    return Response(
        content="Authentication required",
        status_code=401,
        headers={"WWW-Authenticate": 'Basic realm="ProtocolGH AI Odds"'},
    )


def _ensure_loaded(force=False, force_intel=False):
    # Fast lock-free path when models & predictions are already warm in memory
    if not force and _state["ready"] and _state["hist"] is not None:
        return
    with _refresh_lock:
        if not force and _state["ready"] and _state["hist"] is not None:
            return
        _state["stage"] = "1/5 Loading 27-league historical match data & xG..."
        hist = edge.load_history(6)
        _state["stage"] = "2/5 Fitting 27-league Dixon-Coles & xG-Elo models..."
        live = edge.fit_live_models(
            hist,
            use_cache=True,
            fast_boot=(not force),
            progress_cb=lambda msg: _state.__setitem__("stage", msg),
        )
        _state["stage"] = "3/5 Computing team power ratings & bookmaker odds..."
        upcoming = edge.compute_upcoming_data(hist, live_state=live, use_cache=True)
        ratings = edge.compute_team_ratings(hist, live_state=live, use_cache=True)
        _state["stage"] = "4/5 Fetching live ESPN schedules, odds & daily predictions..."
        predictions = edge.compute_daily_predictions(
            hist, live_state=live, days_ahead=7, use_cache=True, force_intel=force_intel
        )
        team_logos = match_intel.get_team_logos(hist)
        now = dt.datetime.now()
        with _lock:
            _state["hist"] = hist
            _state["live"] = live
            _state["upcoming"] = upcoming
            _state["ratings"] = ratings
            _state["predictions"] = predictions
            _state["team_logos"] = team_logos
            _state["backtests"] = {}
            _state["loaded_at"] = now.strftime("%Y-%m-%d %H:%M")
            _state["next_auto_run"] = (now + dt.timedelta(minutes=_state["auto_refresh_min"])).strftime("%H:%M")
            _state["ready"] = True
            _state["stage"] = "ready"

        # Run Supabase ledger locking, settlement & daily alerts right after serving is live!
        def _post_boot_sync():
            try:
                tracker.record_predictions(predictions)
                tracker.settle_predictions(hist)
                bk_now = _compute_bankroll_summary(_load_bankroll_raw())["current_bankroll"]
                specials.record_daily_specials(predictions, bankroll=bk_now)
                specials.settle_special_slips(hist)
                alerts.maybe_send_scheduled_alert(predictions, bankroll=bk_now)
            except Exception as e:
                print(f"[tracker] post-boot sync warning: {e}", flush=True)

        threading.Thread(target=_post_boot_sync, daemon=True, name="post-boot-sync").start()


def _refresh_predictions_only(force_intel=True):
    """
    Non-blocking automated refresh: computes fresh schedules, odds, injuries &
    settled results completely outside _lock, then swaps references atomically
    so visitors NEVER wait behind a background refresh.
    """
    _ensure_loaded()
    with _refresh_lock:
        hist = _state["hist"]
        live = _state["live"]
        upcoming = edge.compute_upcoming_data(hist, live_state=live, use_cache=True)
        predictions = edge.compute_daily_predictions(
            hist, live_state=live, days_ahead=7, use_cache=True, force_intel=force_intel
        )
        try:
            tracker.record_predictions(predictions)
            tracker.settle_predictions(hist)
            bk_now = _compute_bankroll_summary(_load_bankroll_raw())["current_bankroll"]
            specials.record_daily_specials(predictions, bankroll=bk_now)
            specials.settle_special_slips(hist)
            alerts.maybe_send_scheduled_alert(predictions, bankroll=bk_now)
        except Exception as e:
            print(f"[tracker] auto-settle warning: {e}", flush=True)
        now = dt.datetime.now()
        with _lock:
            _state["upcoming"] = upcoming
            _state["predictions"] = predictions
            _state["loaded_at"] = now.strftime("%Y-%m-%d %H:%M")
            _state["next_auto_run"] = (now + dt.timedelta(minutes=_state["auto_refresh_min"])).strftime("%H:%M")


def _auto_scheduler_loop(interval_min):
    """Daemon thread that automatically refreshes predictions & live team news on a schedule."""
    while True:
        threading.Event().wait(max(5, int(interval_min)) * 60)
        try:
            _refresh_predictions_only(force_intel=True)
            print(f"[auto-predict] Refreshed predictions at {_state['loaded_at']}", flush=True)
        except Exception as e:
            print(f"[auto-predict] Refresh warning: {e}", flush=True)


# ------------------------------------------------------- bankroll store ----
def _load_bankroll_raw():
    return db.load_bankroll(BETS_FILE)


def _save_bankroll_raw(data):
    db.save_bankroll(BETS_FILE, data)


def _compute_bankroll_summary(data):
    start = float(data.get("starting_bankroll", 1000.0))
    bets = list(data.get("bets", []))
    realized = 0.0
    staked_settled = 0.0
    open_exposure = 0.0
    wins = 0
    settled = 0
    equity = [{"label": "Start", "bankroll": round(start, 2), "pnl": 0.0}]
    running = start

    # Chronological equity curve for settled bets
    for b in sorted(bets, key=lambda x: (x.get("date", ""), x.get("created_at", ""))):
        st = b.get("status", "open")
        stake = float(b.get("stake", 0.0))
        odds = float(b.get("odds", 1.0))
        if st == "open":
            open_exposure += stake
        elif st == "won":
            profit = stake * (odds - 1.0)
            realized += profit
            staked_settled += stake
            wins += 1
            settled += 1
            running += profit
            equity.append({"label": b.get("match", "")[:22], "bankroll": round(running, 2), "pnl": round(realized, 2)})
        elif st == "half_won":
            profit = 0.5 * stake * (odds - 1.0)
            realized += profit
            staked_settled += 0.5 * stake
            wins += 0.5
            settled += 1
            running += profit
            equity.append({"label": b.get("match", "")[:22], "bankroll": round(running, 2), "pnl": round(realized, 2)})
        elif st == "half_lost":
            loss = 0.5 * stake
            realized -= loss
            staked_settled += loss
            settled += 1
            running -= loss
            equity.append({"label": b.get("match", "")[:22], "bankroll": round(running, 2), "pnl": round(realized, 2)})
        elif st == "lost":
            realized -= stake
            staked_settled += stake
            settled += 1
            running -= stake
            equity.append({"label": b.get("match", "")[:22], "bankroll": round(running, 2), "pnl": round(realized, 2)})

    roi = (realized / staked_settled) if staked_settled > 0 else 0.0
    win_rate = (wins / settled) if settled > 0 else 0.0
    return {
        "starting_bankroll": round(start, 2),
        "current_bankroll": round(start + realized, 2),
        "available_bankroll": round(start + realized - open_exposure, 2),
        "realized_pnl": round(realized, 2),
        "open_exposure": round(open_exposure, 2),
        "staked_settled": round(staked_settled, 2),
        "roi": round(roi, 4),
        "win_rate": round(win_rate, 4),
        "wins": wins,
        "settled_count": settled,
        "open_count": sum(1 for b in bets if b.get("status") == "open"),
        "equity_curve": equity,
        "bets": list(reversed(bets)),
    }


# ----------------------------------------------------------- API schemas ---
class BankrollUpdate(BaseModel):
    starting_bankroll: float = Field(..., gt=0)


class BetCreate(BaseModel):
    date: str
    league: str
    match: str
    market: str = Field(default="1x2", pattern="^(1x2|ou25|ah|special)$")
    pick: str = Field(..., pattern="^(H|D|A|1X|X2|O1\\.5|O2\\.5|U2\\.5|U3\\.5|BTTS|AH-H|AH-A|SPECIAL)$")
    line: float | None = None
    odds: float = Field(..., gt=1.0)
    stake: float = Field(..., gt=0)
    model_prob: float | None = None
    market_prob: float | None = None
    ev: float | None = None
    notes: str = ""


class BetPatch(BaseModel):
    status: str | None = Field(default=None, pattern="^(open|won|half_won|lost|half_lost|void)$")
    notes: str | None = None
    odds: float | None = Field(default=None, gt=1.0)
    stake: float | None = Field(default=None, gt=0)


class SlipSelection(BaseModel):
    match_id: str
    pick_code: str = Field(..., pattern="^(H|A|1X|X2|O1\\.5|O2\\.5|U3\\.5|BTTS)$")


class CustomSlipEval(BaseModel):
    selections: list[SlipSelection] = []
    bankroll: float = Field(default=1000.0, gt=0)


class CustomSlipSave(BaseModel):
    title: str = "My Custom Special"
    selections: list[SlipSelection]
    stake: float | None = Field(default=None, gt=0)
    bankroll: float = Field(default=1000.0, gt=0)
    also_log_bankroll: bool = True


class AlertSendReq(BaseModel):
    channel: str = Field(default="all", pattern="^(all|telegram|discord)$")
    window: str = Field(default="today", pattern="^(today|today_plus|week)$")
    bankroll: float | None = None


class WhatsAppConfigReq(BaseModel):
    channel_url: str = ""
    channel_name: str = "ProtocolGH AI Odds"


# --------------------------------------------------------------- routes ----
@app.get("/health")
def api_health():
    return {
        "status": "ready" if _state["ready"] else ("warming" if _state["warming"] else "starting"),
        "stage": _state.get("stage", "starting"),
        "loaded_at": _state["loaded_at"],
        "next_auto_run": _state["next_auto_run"],
        "leagues": len(edge.LEAGUES),
        "storage": db.get_status(BETS_FILE, tracker.LEDGER_FILE),
        "error": _state["last_error"],
    }


@app.get("/api/db/status")
def api_db_status():
    return db.get_status(BETS_FILE, tracker.LEDGER_FILE, force=True)


@app.post("/api/db/sync")
def api_db_sync():
    return db.get_status(BETS_FILE, tracker.LEDGER_FILE, force=True)


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/favicon.ico")
def favicon():
    return FileResponse(STATIC_DIR / "favicon.ico", media_type="image/x-icon")


@app.get("/apple-touch-icon.png")
def apple_touch_icon():
    return FileResponse(STATIC_DIR / "apple-touch-icon.png", media_type="image/png")


@app.get("/manifest.webmanifest")
def web_manifest():
    return FileResponse(STATIC_DIR / "manifest.webmanifest", media_type="application/manifest+json")


@app.get("/sw.js")
def service_worker():
    return FileResponse(
        STATIC_DIR / "sw.js",
        media_type="application/javascript",
        headers={"Service-Worker-Allowed": "/", "Cache-Control": "no-cache"},
    )


@app.get("/api/overview")
def api_overview():
    if not _state["ready"] and _state["warming"]:
        return JSONResponse(
            status_code=503,
            content={"warming": True, "stage": _state.get("stage", "warming"), "detail": f"Warming up: {_state.get('stage', '27-league models')}"},
        )
    _ensure_loaded()
    _state["ready"] = True
    hist = _state["hist"]
    return {
        "loaded_at": _state["loaded_at"],
        "next_auto_run": _state["next_auto_run"],
        "auto_refresh_min": _state["auto_refresh_min"],
        "model_version": edge.MODEL_VERSION,
        "history_matches": len(hist),
        "xg_coverage": round(float(100.0 * hist["xgH"].notna().mean()), 1),
        "leagues": edge.LEAGUES,
        "fixtures": _state["upcoming"],
        "predictions": _state["predictions"],
        "ratings": _state["ratings"],
        "team_logos": _state.get("team_logos") or {"by_league": {}, "by_name": {}},
        "bankroll": _compute_bankroll_summary(_load_bankroll_raw()),
    }


@app.get("/api/predictions")
def api_predictions():
    _ensure_loaded()
    return {
        **_state["predictions"],
        "auto_refresh_min": _state["auto_refresh_min"],
        "next_auto_run": _state["next_auto_run"],
    }


@app.post("/api/predictions/refresh")
def api_predictions_refresh():
    _refresh_predictions_only(force_intel=True)
    return {
        **_state["predictions"],
        "auto_refresh_min": _state["auto_refresh_min"],
        "next_auto_run": _state["next_auto_run"],
    }


@app.get("/api/specials")
def api_specials(window: str = "today_plus", bankroll: float | None = None):
    if window not in ("today", "today_plus", "week"):
        window = "today_plus"
    _ensure_loaded()
    if bankroll is None or bankroll <= 0:
        bk = _compute_bankroll_summary(_load_bankroll_raw())
        bankroll = bk["current_bankroll"]
    return specials.build_daily_specials(_state["predictions"], window=window, bankroll=bankroll)


@app.get("/api/specials/history")
def api_specials_history():
    _ensure_loaded()
    return specials.get_specials_history(_state["hist"], settle_now=False)


@app.post("/api/specials/settle")
def api_specials_settle():
    _ensure_loaded()
    bk_now = _compute_bankroll_summary(_load_bankroll_raw())["current_bankroll"]
    specials.record_daily_specials(_state["predictions"], bankroll=bk_now)
    return specials.get_specials_history(_state["hist"], settle_now=True)


@app.delete("/api/specials/history/{slip_key:path}")
def api_specials_delete(slip_key: str):
    ok = specials.delete_tracked_slip(slip_key)
    if not ok:
        raise HTTPException(status_code=404, detail="Tracked slip not found")
    return specials.get_specials_history(_state["hist"], settle_now=False)


@app.get("/api/specials/catalog")
def api_specials_catalog(window: str = "today_plus"):
    if window not in ("today", "today_plus", "week"):
        window = "today_plus"
    _ensure_loaded()
    return specials.get_builder_catalog(_state["predictions"], window=window)


@app.post("/api/specials/evaluate")
def api_specials_evaluate(payload: CustomSlipEval):
    _ensure_loaded()
    sels = [s.model_dump() for s in payload.selections]
    return specials.evaluate_custom_slip(_state["predictions"], sels, bankroll=payload.bankroll)


@app.post("/api/specials/custom")
def api_specials_custom_save(payload: CustomSlipSave):
    _ensure_loaded()
    sels = [s.model_dump() for s in payload.selections]
    rec = specials.save_custom_slip(
        _state["predictions"],
        sels,
        title=payload.title,
        stake=payload.stake,
        bankroll=payload.bankroll,
    )
    if not rec:
        raise HTTPException(status_code=400, detail="Add at least 1 valid leg to save a custom slip.")

    bankroll_summary = None
    if payload.also_log_bankroll:
        bk_data = _load_bankroll_raw()
        leg_summary = " | ".join(f"{l['home']} v {l['away']}: {l['pick']} (@{l['odds']})" for l in rec["legs"])
        bk_data["bets"].append({
            "id": uuid.uuid4().hex[:10],
            "created_at": dt.datetime.now().isoformat(timespec="seconds"),
            "date": rec["legs"][0]["date"] if rec["legs"] else rec["date"],
            "league": "MIX",
            "match": f"{rec['title']} ({len(rec['legs'])} legs)",
            "market": "special",
            "pick": "SPECIAL",
            "line": None,
            "odds": rec["combined_odds"],
            "stake": rec["stake"],
            "model_prob": rec["combined_prob"],
            "market_prob": None,
            "ev": None,
            "status": "open",
            "notes": leg_summary[:280],
        })
        _save_bankroll_raw(bk_data)
        bankroll_summary = _compute_bankroll_summary(bk_data)

    return {
        "saved": rec,
        "history": specials.get_specials_history(_state["hist"], settle_now=False),
        "bankroll": bankroll_summary,
    }


@app.get("/api/alerts/status")
def api_alerts_status(window: str = "today"):
    if window not in ("today", "today_plus", "week"):
        window = "today"
    _ensure_loaded()
    bk_now = _compute_bankroll_summary(_load_bankroll_raw())["current_bankroll"]
    return alerts.get_alert_status(_state["predictions"], bankroll=bk_now, window=window)


@app.post("/api/alerts/whatsapp")
def api_alerts_whatsapp_save(payload: WhatsAppConfigReq):
    url = (payload.channel_url or "").strip()
    if url and not (
        url.startswith("https://whatsapp.com/channel/")
        or url.startswith("https://www.whatsapp.com/channel/")
        or url.startswith("https://chat.whatsapp.com/")
        or url.startswith("https://wa.me/")
    ):
        raise HTTPException(
            status_code=400,
            detail="Please enter a valid WhatsApp link starting with https://whatsapp.com/channel/ (or https://chat.whatsapp.com/ or https://wa.me/).",
        )
    alerts.save_whatsapp_config(url, payload.channel_name)
    _ensure_loaded()
    bk_now = _compute_bankroll_summary(_load_bankroll_raw())["current_bankroll"]
    return alerts.get_alert_status(_state["predictions"], bankroll=bk_now, window="today")


@app.post("/api/alerts/send")
def api_alerts_send(payload: AlertSendReq):
    _ensure_loaded()
    bk_now = payload.bankroll if (payload.bankroll and payload.bankroll > 0) else _compute_bankroll_summary(_load_bankroll_raw())["current_bankroll"]
    return alerts.send_daily_alert(_state["predictions"], bankroll=bk_now, channel=payload.channel, window=payload.window)


@app.get("/api/tracker")
def api_tracker():
    _ensure_loaded()
    return tracker.get_tracker_report(_state["hist"], pred_pack=_state["predictions"])


@app.post("/api/tracker/settle")
def api_tracker_settle():
    _ensure_loaded()
    return tracker.get_tracker_report(_state["hist"], pred_pack=_state["predictions"])


@app.get("/api/backtest")
def api_backtest(test_seasons: int = 3, market: str = "1x2"):
    if market not in ("1x2", "ou25", "ah"):
        raise HTTPException(status_code=400, detail="market must be one of: 1x2, ou25, ah")
    test_seasons = max(1, min(int(test_seasons), 4))
    _ensure_loaded()
    key = (test_seasons, market)
    with _lock:
        if key not in _state["backtests"]:
            _state["backtests"][key] = edge.compute_backtest_data(
                _state["hist"], test_seasons=test_seasons, use_cache=True, market=market
            )
        return _state["backtests"][key]


@app.get("/api/brief")
def api_brief(league: str, date: str, home: str, away: str, force: bool = False):
    if league not in edge.LEAGUES:
        raise HTTPException(status_code=400, detail=f"Unknown league: {league}")
    return match_intel.get_match_brief(league, date, home, away, force=force)


@app.post("/api/refresh")
def api_refresh():
    _ensure_loaded(force=True)
    return {"status": "ok", "loaded_at": _state["loaded_at"], "fixtures": len(_state["upcoming"])}


@app.get("/api/bets")
def api_get_bets():
    return _compute_bankroll_summary(_load_bankroll_raw())


@app.post("/api/bankroll")
def api_update_bankroll(payload: BankrollUpdate):
    data = _load_bankroll_raw()
    data["starting_bankroll"] = round(float(payload.starting_bankroll), 2)
    _save_bankroll_raw(data)
    return _compute_bankroll_summary(data)


@app.post("/api/bets")
def api_create_bet(payload: BetCreate):
    data = _load_bankroll_raw()
    bet = {
        "id": uuid.uuid4().hex[:10],
        "created_at": dt.datetime.now().isoformat(timespec="seconds"),
        "date": payload.date,
        "league": payload.league,
        "match": payload.match,
        "market": payload.market,
        "pick": payload.pick,
        "line": payload.line,
        "odds": round(float(payload.odds), 2),
        "stake": round(float(payload.stake), 2),
        "model_prob": payload.model_prob,
        "market_prob": payload.market_prob,
        "ev": payload.ev,
        "status": "open",
        "notes": payload.notes.strip(),
    }
    data["bets"].append(bet)
    _save_bankroll_raw(data)
    return _compute_bankroll_summary(data)


@app.patch("/api/bets/{bet_id}")
def api_patch_bet(bet_id: str, payload: BetPatch):
    data = _load_bankroll_raw()
    for b in data["bets"]:
        if b["id"] == bet_id:
            if payload.status is not None:
                b["status"] = payload.status
            if payload.notes is not None:
                b["notes"] = payload.notes.strip()
            if payload.odds is not None:
                b["odds"] = round(float(payload.odds), 2)
            if payload.stake is not None:
                b["stake"] = round(float(payload.stake), 2)
            _save_bankroll_raw(data)
            return _compute_bankroll_summary(data)
    raise HTTPException(status_code=404, detail="Bet not found")


@app.delete("/api/bets/{bet_id}")
def api_delete_bet(bet_id: str):
    data = _load_bankroll_raw()
    before = len(data["bets"])
    data["bets"] = [b for b in data["bets"] if b["id"] != bet_id]
    if len(data["bets"]) == before:
        raise HTTPException(status_code=404, detail="Bet not found")
    _save_bankroll_raw(data)
    return _compute_bankroll_summary(data)


def main():
    default_port = int(os.environ.get("PORT", "8000"))
    default_host = os.environ.get("HOST", "0.0.0.0" if "PORT" in os.environ else "127.0.0.1")
    ap = argparse.ArgumentParser(description="Run the Edge football analytics web dashboard.")
    ap.add_argument("--host", default=default_host)
    ap.add_argument("--port", type=int, default=default_port)
    ap.add_argument("--refresh-min", type=int, default=_state["auto_refresh_min"], help="Automated prediction refresh interval in minutes")
    args = ap.parse_args()
    _state["auto_refresh_min"] = max(5, int(args.refresh_min))
    print(f"Starting Edge dashboard on http://{args.host}:{args.port} (auto-refresh every {_state['auto_refresh_min']}m)", flush=True)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
