"""
xg_data.py - Free per-match xG and non-penalty xG (npxG) loader for the top-5
European leagues from the open 11footy dataset (GitHub Releases).

Each league archive is downloaded once and distilled into a tiny (~150 KB)
per-match summary CSV under data/xg_<league>.csv (cached for 7 days).
"""
from difflib import SequenceMatcher
import io
import os
from pathlib import Path
import re
import sys
import time
import unicodedata
import zipfile

import numpy as np
import pandas as pd
import requests

CACHE = Path(os.environ.get("EDGE_DATA", "data"))
CACHE.mkdir(exist_ok=True)

LEAGUE_SLUGS = {
    "E0": "england.premier-league",
    "SP1": "spain.la-liga",
    "D1": "germany.bundesliga",
    "I1": "italy.serie-a",
    "F1": "france.ligue-1",
}
RELEASE_BASE = "https://github.com/fm-devlab/11footy-dataset/releases/latest/download"


def _norm(name):
    s = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"[^a-z0-9 ]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _name_sim(a, b):
    na, nb = _norm(a), _norm(b)
    if na == nb:
        return 1.0
    if na in nb or nb in na:
        return 0.90
    ta, tb = set(na.split()), set(nb.split())
    tok = len(ta & tb) / max(len(ta | tb), 1)
    seq = SequenceMatcher(None, na, nb).ratio()
    return max(seq, 0.5 * seq + 0.5 * tok)


def fetch_league_xg(code, max_age_days=7, force=False, min_date="2020-07-01"):
    """Download and cache compact per-match xG / npxG / big-chance summary for one league."""
    slug = LEAGUE_SLUGS.get(code)
    if not slug:
        return pd.DataFrame()
    out = CACHE / f"xg_{code}.csv"
    if not force and out.exists() and (time.time() - out.stat().st_mtime) < max_age_days * 86400:
        return pd.read_csv(out, parse_dates=["Date"])

    # Fast cloud cold-start: use bundled compact pre-aggregated xG cache (avoids 100MB shots.csv RAM spikes)
    seed_xg = Path(__file__).resolve().parent / "seed_cache" / f"xg_{code}.csv"
    if not force and not out.exists() and seed_xg.exists():
        try:
            CACHE.mkdir(parents=True, exist_ok=True)
            out.write_bytes(seed_xg.read_bytes())
            return pd.read_csv(out, parse_dates=["Date"])
        except Exception:
            return pd.read_csv(seed_xg, parse_dates=["Date"])

    url = f"{RELEASE_BASE}/{slug}.csv.zip"
    print(f"Fetching xG dataset for {code} ({slug})...", file=sys.stderr, flush=True)
    try:
        r = requests.get(url, timeout=30, headers={"User-Agent": "edge-py/2.0"})
        r.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(r.content)) as z:
            matches = pd.read_csv(
                z.open("matches.csv"),
                usecols=["match_id", "local_date", "home_team_id", "away_team_id", "home_goals", "away_goals"],
                low_memory=False,
            )
            teams = pd.read_csv(
                z.open("teams.csv"),
                usecols=["team_id", "name"],
                low_memory=False,
            )
            shots = pd.read_csv(
                z.open("shots.csv"),
                usecols=["match_id", "team_id", "is_penalty", "xg"],
                low_memory=False,
            )
    except Exception as e:
        print(f"warning: could not fetch xG for {code}: {e}", file=sys.stderr)
        if out.exists():
            return pd.read_csv(out, parse_dates=["Date"])
        return pd.DataFrame()

    recent = matches[(matches["local_date"] >= min_date) & matches["home_goals"].notna()].copy()
    s = shots[shots["match_id"].isin(recent["match_id"]) & shots["xg"].notna()].copy()
    s["npxg"] = np.where(s["is_penalty"].fillna(0) == 0, s["xg"], 0.0)
    s["big_chance"] = ((s["is_penalty"].fillna(0) == 0) & (s["xg"] >= 0.30)).astype(float)
    agg = s.groupby(["match_id", "team_id"], as_index=False)[["xg", "npxg", "big_chance"]].sum()

    tmap = dict(zip(teams["team_id"], teams["name"]))
    recent["HomeTeam_xg"] = recent["home_team_id"].map(tmap)
    recent["AwayTeam_xg"] = recent["away_team_id"].map(tmap)

    m = (
        recent.merge(agg, left_on=["match_id", "home_team_id"], right_on=["match_id", "team_id"], how="left")
        .rename(columns={"xg": "xgH", "npxg": "npxgH", "big_chance": "bcH"})
        .drop(columns=["team_id"])
    )
    m = (
        m.merge(agg, left_on=["match_id", "away_team_id"], right_on=["match_id", "team_id"], how="left")
        .rename(columns={"xg": "xgA", "npxg": "npxgA", "big_chance": "bcA"})
        .drop(columns=["team_id"])
    )
    has_xg = m["xgH"].notna() | m["xgA"].notna()
    m = m[has_xg].copy()
    m[["xgH", "xgA", "npxgH", "npxgA", "bcH", "bcA"]] = m[["xgH", "xgA", "npxgH", "npxgA", "bcH", "bcA"]].fillna(0.0)
    m["Date"] = pd.to_datetime(m["local_date"], errors="coerce")
    m = m.dropna(subset=["Date"])
    cols = ["Date", "HomeTeam_xg", "AwayTeam_xg", "home_goals", "away_goals", "xgH", "xgA", "npxgH", "npxgA", "bcH", "bcA"]
    m[cols].to_csv(out, index=False)
    return m[cols].reset_index(drop=True)


def attach_xg(hist, max_age_days=7, force=False):
    """
    Join tracked xG / npxG / big-chances onto football-data.co.uk history by
    matching (league, date +- 1 day, exact scoreline, highest team-name similarity).
    """
    n = len(hist)
    xgH = np.full(n, np.nan)
    xgA = np.full(n, np.nan)
    npxgH = np.full(n, np.nan)
    npxgA = np.full(n, np.nan)
    bcH = np.full(n, np.nan)
    bcA = np.full(n, np.nan)

    for code in sorted(hist["league"].unique()):
        xg_df = fetch_league_xg(code, max_age_days=max_age_days, force=force)
        if xg_df.empty:
            continue

        # Index xG rows by (date_ordinal, hg, ag) for O(1) candidate lookup
        buckets = {}
        for row in xg_df.itertuples():
            ord_d = row.Date.toordinal()
            key = (ord_d, int(row.home_goals), int(row.away_goals))
            buckets.setdefault(key, []).append(row)

        lg_idx = hist.index[hist["league"] == code]
        for idx in lg_idx:
            r = hist.loc[idx]
            ord_d = r["Date"].toordinal()
            hg, ag = int(r["FTHG"]), int(r["FTAG"])
            cands = []
            for delta in (0, -1, 1):
                cands.extend(buckets.get((ord_d + delta, hg, ag), ()))
            if not cands:
                continue
            best_row, best_score = None, -1.0
            for c in cands:
                sh = _name_sim(r["HomeTeam"], c.HomeTeam_xg)
                sa = _name_sim(r["AwayTeam"], c.AwayTeam_xg)
                score = sh + sa
                if score > best_score:
                    best_score = score
                    best_row = c
            if best_row is not None and best_score >= 0.85:
                xgH[idx] = best_row.xgH
                xgA[idx] = best_row.xgA
                npxgH[idx] = best_row.npxgH
                npxgA[idx] = best_row.npxgA
                bcH[idx] = best_row.bcH
                bcA[idx] = best_row.bcA

    xg_cols = pd.DataFrame(
        {"xgH": xgH, "xgA": xgA, "npxgH": npxgH, "npxgA": npxgA, "bcH": bcH, "bcA": bcA},
        index=hist.index,
    )
    return pd.concat([hist, xg_cols], axis=1)
