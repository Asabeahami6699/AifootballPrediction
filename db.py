"""
db.py - Supabase persistence layer supporting BOTH:
  1) Supabase REST API (SUPABASE_URL + SUPABASE_SECRET_KEY) — recommended
  2) Direct PostgreSQL connection string (DATABASE_URL / SUPABASE_DB_URL)

Includes automatic one-time migration from local JSON files (data/bets.json &
data/prediction_history.json) plus seamless local JSON fallback if tables are
not yet created or offline.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import threading
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

from dotenv import load_dotenv
import requests

_ROOT = Path(__file__).resolve().parent
load_dotenv(_ROOT / ".env", override=False)

try:
    import psycopg
    from psycopg.types.json import Jsonb
except ImportError:  # pragma: no cover
    psycopg = None
    Jsonb = None

_db_lock = threading.Lock()
_initialized = False
_active_mode: str | None = None   # "supabase_rest" | "supabase_pg" | None
_schema_ready = False
_last_error: str | None = None

_PLACEHOLDER_MARKERS = (
    "[YOUR-PASSWORD]",
    "YOUR-PASSWORD",
    "YOUR_PASSWORD",
    "[PROJECT-REF]",
    "YOUR_PROJECT_REF",
    "<password>",
    "<ref>",
)


# ----------------------------------------------------------- config checks ----
def _supabase_url() -> str:
    return (os.environ.get("SUPABASE_URL") or "").strip().rstrip("/")


def _supabase_secret_key() -> str:
    return (
        os.environ.get("SUPABASE_SECRET_KEY")
        or os.environ.get("SUPABASE_SERVICE_ROLE_KEY")
        or os.environ.get("SUPABASE_SERVICE_KEY")
        or ""
    ).strip()


def _raw_pg_dsn() -> str:
    return (os.environ.get("DATABASE_URL") or os.environ.get("SUPABASE_DB_URL") or "").strip()


def is_rest_configured() -> bool:
    url = _supabase_url()
    key = _supabase_secret_key()
    if not url or not key or len(key) < 10:
        return False
    if not url.lower().startswith("https://"):
        return False
    return True


def is_pg_configured() -> bool:
    url = _raw_pg_dsn()
    if not url or psycopg is None:
        return False
    low = url.lower()
    if not (low.startswith("postgres://") or low.startswith("postgresql://")):
        return False
    if any(m.lower() in low for m in _PLACEHOLDER_MARKERS):
        return False
    return True


def is_configured() -> bool:
    return is_rest_configured() or is_pg_configured()


def _rest_headers(prefer: str | None = None) -> dict:
    key = _supabase_secret_key()
    h = {
        "apikey": key,
        "Content-Type": "application/json",
    }
    # Legacy JWT keys (eyJ...) require Authorization: Bearer; new sb_secret_ keys authenticate via apikey header
    if key.startswith("eyJ"):
        h["Authorization"] = f"Bearer {key}"
    if prefer:
        h["Prefer"] = prefer
    return h


def _rest_url(table: str) -> str:
    return f"{_supabase_url()}/rest/v1/{table}"


def _normalized_dsn() -> str:
    url = _raw_pg_dsn()
    if url.startswith("postgres://"):
        url = "postgresql://" + url[len("postgres://"):]
    parsed = urlparse(url)
    qs = dict(parse_qsl(parsed.query, keep_blank_values=True))
    host = (parsed.hostname or "").lower()
    if ("supabase.co" in host or "supabase.com" in host) and "sslmode" not in qs:
        qs["sslmode"] = "require"
    return urlunparse(parsed._replace(query=urlencode(qs)))


def _connect_pg():
    return psycopg.connect(_normalized_dsn(), connect_timeout=8)


def _read_json(path: Path):
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            pass
    return None


def _write_json(path: Path, data) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    except Exception:
        pass


# ----------------------------------------------------------- PG schema ----
def _ensure_pg_schema(conn) -> None:
    sql_path = _ROOT / "supabase_schema.sql"
    sql = sql_path.read_text(encoding="utf-8")
    with conn.cursor() as cur:
        cur.execute(sql)
    conn.commit()


# ----------------------------------------------------------- REST helpers ----
def _rest_check_schema() -> tuple[bool, str | None]:
    """Verify Supabase REST auth and confirm required tables exist."""
    try:
        r = requests.get(
            f"{_supabase_url()}/rest/v1/",
            headers=_rest_headers(),
            timeout=10,
        )
        if not r.ok:
            return False, f"Supabase REST HTTP {r.status_code}: {r.text[:180]}"
        paths = set((r.json().get("paths") or {}).keys())
        required = {"/bankroll_settings", "/bets", "/prediction_history", "/app_meta"}
        missing = sorted(t.lstrip("/") for t in (required - paths))
        if missing:
            return False, f"Connected to Supabase, waiting for tables: {', '.join(missing)}. Run supabase_schema.sql once in Supabase SQL Editor."
        return True, None
    except Exception as e:
        return False, str(e)


def _rest_write_bankroll(data: dict) -> None:
    start = float(data.get("starting_bankroll", 1000.0))
    bets = list(data.get("bets") or [])

    r = requests.post(
        _rest_url("bankroll_settings") + "?on_conflict=id",
        headers=_rest_headers("resolution=merge-duplicates,return=minimal"),
        json=[{"id": 1, "starting_bankroll": start}],
        timeout=10,
    )
    r.raise_for_status()

    # Sync deletions: fetch existing remote IDs and delete removed ones
    existing = requests.get(_rest_url("bets") + "?select=id", headers=_rest_headers(), timeout=10)
    existing.raise_for_status()
    remote_ids = {row["id"] for row in existing.json()}
    local_ids = {str(b["id"]) for b in bets if b.get("id")}
    to_del = sorted(remote_ids - local_ids)
    for bid in to_del:
        dr = requests.delete(_rest_url("bets"), params={"id": f"eq.{bid}"}, headers=_rest_headers(), timeout=10)
        dr.raise_for_status()

    if bets:
        rows = [
            {
                "id": str(b.get("id", "")),
                "created_at": str(b.get("created_at", "")),
                "date": str(b.get("date", "")),
                "league": str(b.get("league", "")),
                "match": str(b.get("match", "")),
                "market": str(b.get("market", "")),
                "pick": str(b.get("pick", "")),
                "line": b.get("line"),
                "odds": float(b.get("odds", 1.0)),
                "stake": float(b.get("stake", 0.0)),
                "model_prob": b.get("model_prob"),
                "market_prob": b.get("market_prob"),
                "ev": b.get("ev"),
                "status": str(b.get("status", "open")),
                "notes": str(b.get("notes", "")),
            }
            for b in bets
        ]
        ur = requests.post(
            _rest_url("bets") + "?on_conflict=id",
            headers=_rest_headers("resolution=merge-duplicates,return=minimal"),
            json=rows,
            timeout=15,
        )
        ur.raise_for_status()


def _rest_read_bankroll() -> dict:
    sr = requests.get(_rest_url("bankroll_settings") + "?id=eq.1&select=starting_bankroll", headers=_rest_headers(), timeout=10)
    sr.raise_for_status()
    srows = sr.json()
    start = float(srows[0]["starting_bankroll"]) if srows else 1000.0

    br = requests.get(_rest_url("bets") + "?select=*&order=date.asc,created_at.asc", headers=_rest_headers(), timeout=10)
    br.raise_for_status()
    bets = []
    for row in br.json():
        bets.append({
            "id": row["id"],
            "created_at": row["created_at"],
            "date": row["date"],
            "league": row["league"],
            "match": row["match"],
            "market": row["market"],
            "pick": row["pick"],
            "line": row.get("line"),
            "odds": row["odds"],
            "stake": row["stake"],
            "model_prob": row.get("model_prob"),
            "market_prob": row.get("market_prob"),
            "ev": row.get("ev"),
            "status": row["status"],
            "notes": row.get("notes") or "",
        })
    return {"starting_bankroll": start, "bets": bets}


def _rest_write_ledger(data: dict) -> None:
    records = data.get("records") or {}
    rows = [
        {
            "pred_key": str(k),
            "match_date": str(rec.get("date", "")),
            "league": str(rec.get("league", "")),
            "home": str(rec.get("home", "")),
            "away": str(rec.get("away", "")),
            "status": str(rec.get("status", "pending")),
            "payload": rec,
        }
        for k, rec in records.items()
    ]
    # Upsert in clean batches of 100
    for i in range(0, len(rows), 100):
        chunk = rows[i:i + 100]
        r = requests.post(
            _rest_url("prediction_history") + "?on_conflict=pred_key",
            headers=_rest_headers("resolution=merge-duplicates,return=minimal"),
            json=chunk,
            timeout=20,
        )
        r.raise_for_status()

    mr = requests.post(
        _rest_url("app_meta") + "?on_conflict=key",
        headers=_rest_headers("resolution=merge-duplicates,return=minimal"),
        json=[{"key": "last_settled", "value": data.get("last_settled")}],
        timeout=10,
    )
    mr.raise_for_status()


def _rest_read_ledger() -> dict:
    # Paginate cleanly in case >1000 historical predictions accumulate over seasons
    records = {}
    offset = 0
    page_size = 1000
    while True:
        h = _rest_headers()
        h["Range"] = f"{offset}-{offset + page_size - 1}"
        r = requests.get(_rest_url("prediction_history") + "?select=pred_key,payload", headers=h, timeout=15)
        r.raise_for_status()
        batch = r.json()
        for row in batch:
            p = row["payload"]
            records[row["pred_key"]] = p if isinstance(p, dict) else json.loads(p)
        if len(batch) < page_size:
            break
        offset += page_size

    mr = requests.get(_rest_url("app_meta") + "?key=eq.last_settled&select=value", headers=_rest_headers(), timeout=10)
    mr.raise_for_status()
    mrows = mr.json()
    last_settled = mrows[0]["value"] if mrows else None
    return {"records": records, "last_settled": last_settled}


# ----------------------------------------------------------- PG helpers ----
def _pg_write_bankroll(conn, data: dict) -> None:
    start = float(data.get("starting_bankroll", 1000.0))
    bets = list(data.get("bets") or [])
    keep_ids = [str(b["id"]) for b in bets if b.get("id")]
    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO bankroll_settings (id, starting_bankroll, updated_at)
            VALUES (1, %s, NOW())
            ON CONFLICT (id) DO UPDATE SET starting_bankroll = EXCLUDED.starting_bankroll, updated_at = NOW();
            """,
            (start,),
        )
        if keep_ids:
            cur.execute("DELETE FROM bets WHERE id <> ALL(%s)", (keep_ids,))
        else:
            cur.execute("DELETE FROM bets")
        for b in bets:
            cur.execute(
                """
                INSERT INTO bets (
                    id, created_at, date, league, match, market, pick, line,
                    odds, stake, model_prob, market_prob, ev, status, notes
                ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                ON CONFLICT (id) DO UPDATE SET
                    date = EXCLUDED.date, league = EXCLUDED.league, match = EXCLUDED.match,
                    market = EXCLUDED.market, pick = EXCLUDED.pick, line = EXCLUDED.line,
                    odds = EXCLUDED.odds, stake = EXCLUDED.stake, model_prob = EXCLUDED.model_prob,
                    market_prob = EXCLUDED.market_prob, ev = EXCLUDED.ev,
                    status = EXCLUDED.status, notes = EXCLUDED.notes;
                """,
                (
                    str(b.get("id", "")), str(b.get("created_at", "")), str(b.get("date", "")),
                    str(b.get("league", "")), str(b.get("match", "")), str(b.get("market", "")),
                    str(b.get("pick", "")), b.get("line"), float(b.get("odds", 1.0)),
                    float(b.get("stake", 0.0)), b.get("model_prob"), b.get("market_prob"),
                    b.get("ev"), str(b.get("status", "open")), str(b.get("notes", "")),
                ),
            )
    conn.commit()


def _pg_write_ledger(conn, data: dict) -> None:
    records = data.get("records") or {}
    last_settled = data.get("last_settled")
    with conn.cursor() as cur:
        for k, rec in records.items():
            cur.execute(
                """
                INSERT INTO prediction_history (
                    pred_key, match_date, league, home, away, status, payload, updated_at
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, NOW())
                ON CONFLICT (pred_key) DO UPDATE SET
                    match_date = EXCLUDED.match_date, league = EXCLUDED.league,
                    home = EXCLUDED.home, away = EXCLUDED.away,
                    status = EXCLUDED.status, payload = EXCLUDED.payload, updated_at = NOW();
                """,
                (
                    str(k), str(rec.get("date", "")), str(rec.get("league", "")),
                    str(rec.get("home", "")), str(rec.get("away", "")),
                    str(rec.get("status", "pending")), Jsonb(rec),
                ),
            )
        cur.execute(
            """
            INSERT INTO app_meta (key, value) VALUES ('last_settled', %s)
            ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value;
            """,
            (last_settled,),
        )
    conn.commit()


# ----------------------------------------------------------- init & sync ----
def _init_if_needed(bets_file: Path | None = None, ledger_file: Path | None = None, force: bool = False) -> bool:
    """Initialize Supabase backend (REST API or Postgres) and auto-seed local data if remote is empty."""
    global _initialized, _active_mode, _schema_ready, _last_error
    if not is_configured():
        return False
    if _initialized and _schema_ready and not force:
        return True

    with _db_lock:
        if _initialized and _schema_ready and not force:
            return True

        # 1) Prefer Supabase REST API when SUPABASE_URL + SUPABASE_SECRET_KEY are set
        if is_rest_configured():
            ok, err = _rest_check_schema()
            if ok:
                _active_mode = "supabase_rest"
                _schema_ready = True
                _last_error = None
                try:
                    if bets_file and bets_file.exists():
                        rem_bk = _rest_read_bankroll()
                        if not rem_bk["bets"]:
                            loc_bk = _read_json(bets_file)
                            if isinstance(loc_bk, dict) and (loc_bk.get("bets") or float(loc_bk.get("starting_bankroll", 1000.0)) != 1000.0):
                                _rest_write_bankroll(loc_bk)
                    if ledger_file and ledger_file.exists():
                        rem_ld = _rest_read_ledger()
                        if not rem_ld["records"]:
                            loc_ld = _read_json(ledger_file)
                            if isinstance(loc_ld, dict) and loc_ld.get("records"):
                                _rest_write_ledger(loc_ld)
                    _initialized = True
                    print("[db] Connected to Supabase via REST API (SUPABASE_URL + SUPABASE_SECRET_KEY).", flush=True)
                    return True
                except Exception as e:
                    _last_error = str(e)
                    print(f"[db] Supabase REST sync warning: {e}", flush=True)
                    return False
            else:
                _active_mode = "supabase_rest"
                _schema_ready = False
                _last_error = err
                if not is_pg_configured():
                    return False

        # 2) Direct PostgreSQL connection string (DATABASE_URL)
        if is_pg_configured():
            try:
                with _connect_pg() as conn:
                    _ensure_pg_schema(conn)
                    if bets_file and bets_file.exists():
                        with conn.cursor() as cur:
                            cur.execute("SELECT COUNT(*) FROM bets")
                            if cur.fetchone()[0] == 0:
                                loc_bk = _read_json(bets_file)
                                if isinstance(loc_bk, dict) and (loc_bk.get("bets") or float(loc_bk.get("starting_bankroll", 1000.0)) != 1000.0):
                                    _pg_write_bankroll(conn, loc_bk)
                    if ledger_file and ledger_file.exists():
                        with conn.cursor() as cur:
                            cur.execute("SELECT COUNT(*) FROM prediction_history")
                            if cur.fetchone()[0] == 0:
                                loc_ld = _read_json(ledger_file)
                                if isinstance(loc_ld, dict) and loc_ld.get("records"):
                                    _pg_write_ledger(conn, loc_ld)
                _active_mode = "supabase_pg"
                _schema_ready = True
                _initialized = True
                _last_error = None
                print("[db] Connected to Supabase PostgreSQL via DATABASE_URL.", flush=True)
                return True
            except Exception as e:
                _last_error = str(e)
                print(f"[db] Supabase PG connection failed: {e}", flush=True)
                return False

    return False


# ----------------------------------------------------------- public I/O ----
def load_bankroll(bets_file: Path) -> dict:
    global _last_error
    if _init_if_needed(bets_file=bets_file):
        try:
            if _active_mode == "supabase_rest":
                return _rest_read_bankroll()
            if _active_mode == "supabase_pg":
                with _connect_pg() as conn, conn.cursor() as cur:
                    cur.execute("SELECT starting_bankroll FROM bankroll_settings WHERE id = 1")
                    row = cur.fetchone()
                    start = float(row[0]) if row else 1000.0
                    cur.execute(
                        "SELECT id, created_at, date, league, match, market, pick, line, "
                        "odds, stake, model_prob, market_prob, ev, status, notes FROM bets ORDER BY date ASC, created_at ASC"
                    )
                    bets = [
                        {
                            "id": r[0], "created_at": r[1], "date": r[2], "league": r[3],
                            "match": r[4], "market": r[5], "pick": r[6], "line": r[7],
                            "odds": r[8], "stake": r[9], "model_prob": r[10], "market_prob": r[11],
                            "ev": r[12], "status": r[13], "notes": r[14] or "",
                        }
                        for r in cur.fetchall()
                    ]
                return {"starting_bankroll": start, "bets": bets}
        except Exception as e:
            _last_error = str(e)
            print(f"[db] load_bankroll fallback to JSON: {e}", flush=True)

    data = _read_json(bets_file)
    if isinstance(data, dict) and "bets" in data:
        return data
    return {"starting_bankroll": 1000.0, "bets": []}


def save_bankroll(bets_file: Path, data: dict) -> None:
    global _last_error
    _write_json(bets_file, data)
    if _init_if_needed(bets_file=bets_file):
        try:
            if _active_mode == "supabase_rest":
                _rest_write_bankroll(data)
            elif _active_mode == "supabase_pg":
                with _connect_pg() as conn:
                    _pg_write_bankroll(conn, data)
            _last_error = None
        except Exception as e:
            _last_error = str(e)
            print(f"[db] save_bankroll warning (saved to local JSON): {e}", flush=True)


def load_ledger(ledger_file: Path) -> dict:
    global _last_error
    if _init_if_needed(ledger_file=ledger_file):
        try:
            if _active_mode == "supabase_rest":
                return _rest_read_ledger()
            if _active_mode == "supabase_pg":
                with _connect_pg() as conn, conn.cursor() as cur:
                    cur.execute("SELECT pred_key, payload FROM prediction_history")
                    records = {k: (p if isinstance(p, dict) else json.loads(p)) for k, p in cur.fetchall()}
                    cur.execute("SELECT value FROM app_meta WHERE key = 'last_settled'")
                    row = cur.fetchone()
                return {"records": records, "last_settled": row[0] if row else None}
        except Exception as e:
            _last_error = str(e)
            print(f"[db] load_ledger fallback to JSON: {e}", flush=True)

    data = _read_json(ledger_file)
    if isinstance(data, dict) and isinstance(data.get("records"), dict):
        return data
    return {"records": {}, "last_settled": None}


def save_ledger(ledger_file: Path, data: dict) -> None:
    global _last_error
    _write_json(ledger_file, data)
    if _init_if_needed(ledger_file=ledger_file):
        try:
            if _active_mode == "supabase_rest":
                _rest_write_ledger(data)
            elif _active_mode == "supabase_pg":
                with _connect_pg() as conn:
                    _pg_write_ledger(conn, data)
            _last_error = None
        except Exception as e:
            _last_error = str(e)
            print(f"[db] save_ledger warning (saved to local JSON): {e}", flush=True)


def get_status(bets_file: Path | None = None, ledger_file: Path | None = None, force: bool = False) -> dict:
    configured = is_configured()
    ready = _init_if_needed(bets_file=bets_file, ledger_file=ledger_file, force=force) if configured else False
    return {
        "backend": _active_mode if ready else "local_json",
        "configured": configured,
        "connected": bool(ready or (_active_mode == "supabase_rest" and _last_error and "waiting for tables" in _last_error)),
        "schema_ready": bool(ready and _schema_ready),
        "supabase_url": _supabase_url() if is_rest_configured() else None,
        "error": _last_error if configured and not ready else None,
    }


# -------------------------------------------------- generic JSON meta I/O ----
def load_meta_json(key: str, fallback_file: Path, default):
    """Load a structured JSON document from Supabase `app_meta` (or local JSON fallback)."""
    global _last_error
    if _init_if_needed():
        try:
            if _active_mode == "supabase_rest":
                r = requests.get(
                    _rest_url("app_meta"),
                    params={"key": f"eq.{key}", "select": "value"},
                    headers=_rest_headers(),
                    timeout=10,
                )
                r.raise_for_status()
                rows = r.json()
                if rows and rows[0].get("value"):
                    return json.loads(rows[0]["value"])
            elif _active_mode == "supabase_pg":
                with _connect_pg() as conn, conn.cursor() as cur:
                    cur.execute("SELECT value FROM app_meta WHERE key = %s", (key,))
                    row = cur.fetchone()
                    if row and row[0]:
                        return json.loads(row[0])
        except Exception as e:
            _last_error = str(e)
            print(f"[db] load_meta_json({key}) fallback to JSON: {e}", flush=True)

    local = _read_json(fallback_file)
    if local is not None:
        return local
    return json.loads(json.dumps(default))


def save_meta_json(key: str, fallback_file: Path, data) -> None:
    """Save a structured JSON document to local mirror + Supabase `app_meta`."""
    global _last_error
    _write_json(fallback_file, data)
    if _init_if_needed():
        try:
            raw = json.dumps(data, separators=(",", ":"))
            if _active_mode == "supabase_rest":
                r = requests.post(
                    _rest_url("app_meta") + "?on_conflict=key",
                    headers=_rest_headers("resolution=merge-duplicates,return=minimal"),
                    json=[{"key": key, "value": raw}],
                    timeout=15,
                )
                r.raise_for_status()
            elif _active_mode == "supabase_pg":
                with _connect_pg() as conn, conn.cursor() as cur:
                    cur.execute(
                        "INSERT INTO app_meta (key, value) VALUES (%s, %s) "
                        "ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value;",
                        (key, raw),
                    )
                    conn.commit()
            _last_error = None
        except Exception as e:
            _last_error = str(e)
            print(f"[db] save_meta_json({key}) warning (saved locally): {e}", flush=True)

