#!/usr/bin/env python3
"""
edge.py - football (soccer) odds analysis for the top-5 European leagues.

Data    : football-data.co.uk (results, match stats & bookmaker/exchange odds)
          + 11footy open dataset (tracked shot-coordinate xG & non-penalty xG)
Markets : 1X2 (Match Result), Over/Under 2.5 Goals, Asian Handicap (incl. quarter-lines)
Model   : Two-stage walk-forward model (zero look-ahead):
            Stage 1 (per league):
              - Composite Goals + xG Dixon-Coles attack/defence model
                (time & season decay, promoted-team prior, red-card downweight,
                 low-score correlation rho)
              - Opponent-adjusted non-penalty xG (npxG), Shots-on-Target & Total Shots
              - Dynamic xG-blended Elo ratings with summer mean-reversion
            Stage 2 (cross-league):
              - L2-regularized multinomial (1X2) & binary (O/U 2.5, Asian Handicap)
                logistic calibration fit strictly on past out-of-sample Stage-1 rows
Test    : walk-forward backtest vs. Opening, Best-Price (Max), and Sharp/Exchange
          Closing odds, with calibration bins and Closing Line Value (CLV)
Output  : value flags for upcoming fixtures with conservative Kelly sizing

Setup   : pip install pandas numpy scipy requests
Run     : python edge.py backtest --market all
          python edge.py upcoming --bankroll 1000
"""
import argparse
import datetime as dt
import hashlib
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from scipy.optimize import minimize
from scipy.stats import poisson

import xg_data

LEAGUES = {
    # Top-5 European 1st Divisions (shot-tracked xG + full shots + odds)
    "E0": "Premier League",
    "SP1": "La Liga",
    "D1": "Bundesliga",
    "I1": "Serie A",
    "F1": "Ligue 1",
    # European 1st Divisions (standard mmz4281 shots + odds)
    "N1": "Eredivisie",
    "P1": "Liga Portugal",
    "B1": "Belgian Pro League",
    "T1": "Süper Lig",
    "SC0": "Scottish Premiership",
    "G1": "Greek Super League",
    # European 1st Divisions (football-data.co.uk/new/ results + closing/avg odds)
    "AUT": "Austrian Bundesliga",
    "DNK": "Danish Superliga",
    "SWZ": "Swiss Super League",
    "SWE": "Allsvenskan",
    "NOR": "Eliteserien",
    "POL": "Ekstraklasa",
    "ROU": "Romanian Liga I",
    "FIN": "Veikkausliiga",
    "IRL": "League of Ireland",
    "RUS": "Russian Premier League",
    # European 2nd Divisions (standard mmz4281 shots + odds)
    "E1": "Championship",
    "D2": "2. Bundesliga",
    "SP2": "La Liga 2",
    "I2": "Serie B",
    "F2": "Ligue 2",
    "SC1": "Scottish Championship",
}
EXTRA_NEW_LEAGUES = {"AUT", "DNK", "SWZ", "SWE", "NOR", "POL", "ROU", "FIN", "IRL", "RUS"}
BASE = "https://www.football-data.co.uk"
CACHE = Path(os.environ.get("EDGE_DATA", "data"))
CACHE.mkdir(exist_ok=True)

# 1X2 odds preference sets
SHARP_CLOSE_SETS = [
    ("BFECH", "BFECD", "BFECA"),
    ("PSCH", "PSCD", "PSCA"),
    ("AvgCH", "AvgCD", "AvgCA"),
    ("AvgH", "AvgD", "AvgA"),
]
OPEN_SETS = [
    ("BFEH", "BFED", "BFEA"),
    ("AvgH", "AvgD", "AvgA"),
    ("B365H", "B365D", "B365A"),
]
MAX_OPEN_SETS = [
    ("MaxH", "MaxD", "MaxA"),
    ("BFEH", "BFED", "BFEA"),
    ("AvgH", "AvgD", "AvgA"),
    ("B365H", "B365D", "B365A"),
]

# Over/Under 2.5 odds preference sets
OU_CLOSE_SETS = [
    ("BFEC>2.5", "BFEC<2.5"),
    ("AvgC>2.5", "AvgC<2.5"),
    ("Avg>2.5", "Avg<2.5"),
]
OU_OPEN_SETS = [
    ("BFE>2.5", "BFE<2.5"),
    ("Avg>2.5", "Avg<2.5"),
    ("B365>2.5", "B365<2.5"),
]
OU_MAX_OPEN_SETS = [
    ("Max>2.5", "Max<2.5"),
    ("BFE>2.5", "BFE<2.5"),
    ("Avg>2.5", "Avg<2.5"),
]

# Asian Handicap odds preference sets
AH_CLOSE_SETS = [
    ("BFECAHH", "BFECAHA"),
    ("AvgCAHH", "AvgCAHA"),
    ("AvgAHH", "AvgAHA"),
]
AH_OPEN_SETS = [
    ("BFEAHH", "BFEAHA"),
    ("AvgAHH", "AvgAHA"),
    ("B365AHH", "B365AHA"),
]
AH_MAX_OPEN_SETS = [
    ("MaxAHH", "MaxAHA"),
    ("BFEAHH", "BFEAHA"),
    ("AvgAHH", "AvgAHA"),
]

STAGE2_FEATURES = [
    "b_lH", "b_lD", "b_lA",
    "npxg_sum",
    "sot_diff",
    "sh_diff",
    "xg_elo_diff",
    "promo_diff",
]
OU_FEATURES = ["ou_logit", "npxg_sum", "sot_sum", "sh_sum"]
AH_FEATURES = ["ah_logit", "ah_line", "xg_elo_diff"]

CALIBRATOR_L2 = 400.0
OU_CALIBRATOR_L2 = 200.0
AH_CALIBRATOR_L2 = 1500.0
MODEL_VERSION = "v6-27lg-eu-1st-2nd"


# ----------------------------------------------------------------- data ----
def fetch(url, name, max_age_h=24):
    path = CACHE / name
    if not (path.exists() and time.time() - path.stat().st_mtime < max_age_h * 3600):
        r = requests.get(url, timeout=30)
        r.raise_for_status()
        path.write_bytes(r.content)
    try:
        return pd.read_csv(path, encoding="utf-8-sig", on_bad_lines="skip")
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="latin-1", on_bad_lines="skip")


def season_codes(n):
    t = dt.date.today()
    start = t.year if t.month >= 8 else t.year - 1
    return [f"{y % 100:02d}{(y + 1) % 100:02d}" for y in range(start - n + 1, start + 1)]


def extract_odds_tuple(df, odds_sets, k, min_ov=0.985, max_ov=1.25):
    cols_out = [pd.Series(np.nan, index=df.index, dtype=float) for _ in range(k)]
    for grp in odds_sets:
        if not set(grp) <= set(df.columns):
            continue
        vals = df[list(grp)].apply(pd.to_numeric, errors="coerce")
        valid = vals.notna().all(axis=1) & (vals > 1.01).all(axis=1)
        ov = (1.0 / vals.where(valid)).sum(axis=1)
        ok = cols_out[0].isna() & valid & (ov >= min_ov) & (ov <= max_ov)
        if ok.any():
            for j, c in enumerate(grp):
                cols_out[j][ok] = vals.loc[ok, c]
    return cols_out


def add_odds_columns(d):
    ocH, ocD, ocA = extract_odds_tuple(d, SHARP_CLOSE_SETS, 3, min_ov=0.985, max_ov=1.20)
    ooH, ooD, ooA = extract_odds_tuple(d, OPEN_SETS, 3, min_ov=0.985, max_ov=1.20)
    omH, omD, omA = extract_odds_tuple(d, MAX_OPEN_SETS, 3, min_ov=0.94, max_ov=1.20)

    ouCO, ouCU = extract_odds_tuple(d, OU_CLOSE_SETS, 2, min_ov=0.985, max_ov=1.18)
    ouOO, ouOU = extract_odds_tuple(d, OU_OPEN_SETS, 2, min_ov=0.985, max_ov=1.18)
    ouMO, ouMU = extract_odds_tuple(d, OU_MAX_OPEN_SETS, 2, min_ov=0.94, max_ov=1.18)

    ahCH, ahCA = extract_odds_tuple(d, AH_CLOSE_SETS, 2, min_ov=0.985, max_ov=1.15)
    ahOH, ahOA = extract_odds_tuple(d, AH_OPEN_SETS, 2, min_ov=0.985, max_ov=1.15)
    ahMH, ahMA = extract_odds_tuple(d, AH_MAX_OPEN_SETS, 2, min_ov=0.94, max_ov=1.15)

    ah_open_line = pd.to_numeric(d["AHh"], errors="coerce") if "AHh" in d.columns else pd.Series(np.nan, index=d.index)
    ah_close_line = pd.to_numeric(d["AHCh"], errors="coerce") if "AHCh" in d.columns else ah_open_line.copy()
    ah_close_line = ah_close_line.fillna(ah_open_line)

    extra = pd.DataFrame(
        {
            "closeH": ocH, "closeD": ocD, "closeA": ocA,
            "openH": ooH, "openD": ooD, "openA": ooA,
            "maxOpenH": omH, "maxOpenD": omD, "maxOpenA": omA,
            "ouCloseO": ouCO, "ouCloseU": ouCU,
            "ouOpenO": ouOO, "ouOpenU": ouOU,
            "ouMaxOpenO": ouMO, "ouMaxOpenU": ouMU,
            "ahOpenLine": ah_open_line, "ahCloseLine": ah_close_line,
            "ahCloseH": ahCH, "ahCloseA": ahCA,
            "ahOpenH": ahOH, "ahOpenA": ahOA,
            "ahMaxOpenH": ahMH, "ahMaxOpenA": ahMA,
        },
        index=d.index,
    )
    return pd.concat([d, extra], axis=1)


def load_history(n_seasons, refresh_xg=False):
    from concurrent.futures import ThreadPoolExecutor

    valid_seasons = season_codes(n_seasons)
    valid_set = set(valid_seasons)
    std_tasks = [(s, code) for s in valid_seasons for code in LEAGUES if code not in EXTRA_NEW_LEAGUES]
    new_codes = [code for code in LEAGUES if code in EXTRA_NEW_LEAGUES]

    cur_season_code = valid_seasons[-1]

    def _get_std(sc):
        s, code = sc
        try:
            # Past seasons never change — cache permanently; refresh current season every 24h
            age_h = 24 if s == cur_season_code else (24 * 365)
            df = fetch(f"{BASE}/mmz4281/{s}/{code}.csv", f"{s}_{code}.csv", max_age_h=age_h)
            return pd.concat(
                [df, pd.DataFrame({"league": code, "season": s}, index=df.index)],
                axis=1,
            )
        except Exception as e:
            print(f"skip {s} {code}: {e}", file=sys.stderr)
            return None

    def _get_new(code):
        try:
            df = fetch(f"{BASE}/new/{code}.csv", f"new_{code}.csv")
            # Normalize column names from football-data.co.uk/new/ to standard schema
            df = df.rename(columns={
                "Home": "HomeTeam",
                "Away": "AwayTeam",
                "HG": "FTHG",
                "AG": "FTAG",
                "Res": "FTR",
            })
            # Drop empty unnamed trailing columns
            df = df[[c for c in df.columns if not str(c).startswith("Unnamed:")]]
            dt_ser = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce")
            # Map calendar date to standard European Aug-Jul season code YYZZ
            yr = dt_ser.dt.year
            mo = dt_ser.dt.month
            start_yr = np.where(mo >= 8, yr, yr - 1)
            seas = pd.Series(
                [f"{int(y) % 100:02d}{(int(y) + 1) % 100:02d}" if not pd.isna(y) else "" for y in start_yr],
                index=df.index,
            )
            keep = seas.isin(valid_set)
            if not keep.any():
                return None
            df = df.loc[keep].copy()
            # Provide opening/max fallbacks from closing average/max so 1X2 benchmarks work seamlessly
            if "AvgH" not in df.columns and {"AvgCH", "AvgCD", "AvgCA"} <= set(df.columns):
                df["AvgH"], df["AvgD"], df["AvgA"] = df["AvgCH"], df["AvgCD"], df["AvgCA"]
            if "MaxH" not in df.columns and {"MaxCH", "MaxCD", "MaxCA"} <= set(df.columns):
                df["MaxH"], df["MaxD"], df["MaxA"] = df["MaxCH"], df["MaxCD"], df["MaxCA"]
            return pd.concat(
                [df, pd.DataFrame({"Div": code, "league": code, "season": seas.loc[keep]}, index=df.index)],
                axis=1,
            )
        except Exception as e:
            print(f"skip new {code}: {e}", file=sys.stderr)
            return None

    with ThreadPoolExecutor(max_workers=12) as ex:
        f_std = [ex.submit(_get_std, t) for t in std_tasks]
        f_new = [ex.submit(_get_new, c) for c in new_codes]
        frames = [f.result() for f in (f_std + f_new) if f.result() is not None]
    if not frames:
        sys.exit("No data downloaded. Check your internet connection.")
    d = pd.concat(frames, ignore_index=True)
    d = d.dropna(subset=["HomeTeam", "AwayTeam", "FTHG", "FTAG"])
    d["Date"] = pd.to_datetime(d["Date"], dayfirst=True, errors="coerce")
    d = d.dropna(subset=["Date"]).sort_values("Date").reset_index(drop=True)
    for col in ("FTHG", "FTAG", "HS", "AS", "HST", "AST", "HR", "AR"):
        if col in d.columns:
            d[col] = pd.to_numeric(d[col], errors="coerce")
    d = pd.concat(
        [
            d,
            pd.DataFrame(
                {
                    "FTHG_cap": d["FTHG"].clip(upper=4),
                    "FTAG_cap": d["FTAG"].clip(upper=4),
                },
                index=d.index,
            ),
        ],
        axis=1,
    )
    d = add_odds_columns(d)
    return xg_data.attach_xg(d, force=refresh_xg)


def market_probs(O):
    inv = 1.0 / O
    return inv / inv.sum(axis=1, keepdims=True)


def impute_xg_strict(train):
    """Impute missing xG / npxG strictly from training rows that have tracked xG (zero look-ahead)."""
    sub = train.copy()
    miss = sub["xgH"].isna() | sub["xgA"].isna() | sub["npxgH"].isna() | sub["npxgA"].isna()
    if miss.any():
        ok = sub.dropna(subset=["xgH", "xgA", "npxgH", "npxgA", "HST", "AST", "HS", "AS", "FTHG_cap", "FTAG_cap"])
        if len(ok) >= 50:
            X_ok = np.vstack([
                np.column_stack([ok["HST"], (ok["HS"] - ok["HST"]).clip(lower=0), ok["FTHG_cap"]]),
                np.column_stack([ok["AST"], (ok["AS"] - ok["AST"]).clip(lower=0), ok["FTAG_cap"]]),
            ])
            m_sub = sub.loc[miss]
            Xh = np.column_stack([
                m_sub["HST"].fillna(0),
                (m_sub["HS"].fillna(0) - m_sub["HST"].fillna(0)).clip(lower=0),
                m_sub["FTHG_cap"].fillna(0),
            ])
            Xa = np.column_stack([
                m_sub["AST"].fillna(0),
                (m_sub["AS"].fillna(0) - m_sub["AST"].fillna(0)).clip(lower=0),
                m_sub["FTAG_cap"].fillna(0),
            ])
            for col_h, col_a in (("xgH", "xgA"), ("npxgH", "npxgA")):
                y_ok = np.concatenate([ok[col_h].to_numpy(float), ok[col_a].to_numpy(float)])
                w, *_ = np.linalg.lstsq(X_ok, y_ok, rcond=None)
                sub.loc[miss, col_h] = np.clip(Xh @ w, 0.05, 6.0)
                sub.loc[miss, col_a] = np.clip(Xa @ w, 0.05, 6.0)
        else:
            # Empirically calibrated zero-lookahead shot-to-xG fallback for leagues without tracked xG
            m_sub = sub.loc[miss]
            hst = m_sub["HST"].fillna(0).to_numpy(float) if "HST" in m_sub.columns else np.zeros(len(m_sub))
            hs = m_sub["HS"].fillna(0).to_numpy(float) if "HS" in m_sub.columns else hst
            ast = m_sub["AST"].fillna(0).to_numpy(float) if "AST" in m_sub.columns else np.zeros(len(m_sub))
            as_ = m_sub["AS"].fillna(0).to_numpy(float) if "AS" in m_sub.columns else ast
            gh = m_sub["FTHG_cap"].fillna(0).to_numpy(float)
            ga = m_sub["FTAG_cap"].fillna(0).to_numpy(float)
            oh = np.clip(hs - hst, 0.0, None)
            oa = np.clip(as_ - ast, 0.0, None)
            has_sh = (hs > 0) | (as_ > 0)
            sub.loc[miss, "xgH"] = np.where(has_sh, np.clip(-0.070 + 0.1080 * hst + 0.0624 * oh + 0.3495 * gh, 0.05, 6.0), gh)
            sub.loc[miss, "xgA"] = np.where(has_sh, np.clip(-0.070 + 0.1080 * ast + 0.0624 * oa + 0.3495 * ga, 0.05, 6.0), ga)
            sub.loc[miss, "npxgH"] = np.where(has_sh, np.clip(-0.0811 + 0.1036 * hst + 0.0616 * oh + 0.2896 * gh, 0.05, 6.0), gh)
            sub.loc[miss, "npxgA"] = np.where(has_sh, np.clip(-0.0811 + 0.1036 * ast + 0.0616 * oa + 0.2896 * ga, 0.05, 6.0), ga)

    sub = pd.concat(
        [
            sub,
            pd.DataFrame(
                {
                    "blendH": 0.35 * sub["FTHG_cap"].to_numpy(float) + 0.65 * sub["xgH"].to_numpy(float),
                    "blendA": 0.35 * sub["FTAG_cap"].to_numpy(float) + 0.65 * sub["xgA"].to_numpy(float),
                },
                index=sub.index,
            ),
        ],
        axis=1,
    )
    return sub


# ----------------------------------------------------------- stage 1 model --
def _logit(p):
    p = np.clip(p, 1e-6, 1.0 - 1e-6)
    return np.log(p / (1.0 - p))


def dixon_coles_matrix(lh, la, rho, maxg=10):
    g = np.arange(maxg + 1)
    m = np.outer(poisson.pmf(g, lh), poisson.pmf(g, la))
    if rho != 0.0:
        m[0, 0] *= max(1.0 - lh * la * rho, 1e-6)
        m[1, 0] *= max(1.0 + la * rho, 1e-6)
        m[0, 1] *= max(1.0 + lh * rho, 1e-6)
        m[1, 1] *= max(1.0 - rho, 1e-6)
    m /= m.sum()
    return m


def dixon_coles_probs(lh, la, rho, maxg=10):
    m = dixon_coles_matrix(lh, la, rho, maxg=maxg)
    return np.array([np.tril(m, -1).sum(), np.trace(m), np.triu(m, 1).sum()])


def ou25_prob_from_matrix(m):
    g = np.arange(m.shape[0])
    tot = g[:, None] + g[None, :]
    return float(m[tot >= 3].sum())


def ah_stats_from_matrix(m, line):
    """
    Exact quarter-ball Asian Handicap probability breakdown for home handicap `line`.
    Returns (p_eff_home, risk_fraction):
      EV(Home AH @ O_H) = risk * (p_eff * O_H - 1)
      EV(Away AH @ O_A) = risk * ((1 - p_eff) * O_A - 1)
    """
    if line is None or np.isnan(line):
        return np.nan, np.nan
    g = np.arange(m.shape[0])
    s = (g[:, None] - g[None, :]) + float(line)
    p_win = float(m[s >= 0.499].sum())
    p_hwin = float(m[(s > 0.001) & (s < 0.499)].sum())
    p_hloss = float(m[(s < -0.001) & (s > -0.499)].sum())
    p_loss = float(m[s <= -0.499].sum())
    W = p_win + 0.5 * p_hwin
    L = p_loss + 0.5 * p_hloss
    risk = max(W + L, 1e-6)
    return float(W / risk), float(risk)


def ah_settle_arrays(fthg, ftag, lines):
    """
    Vectorized exact Asian Handicap settlement weights for home handicap `lines`.
    Returns (w_home, l_home):
      Home profit @ O_H = w_home * (O_H - 1) - l_home
      Away profit @ O_A = l_home * (O_A - 1) - w_home
      Resolution weight = w_home + l_home  (1.0 full, 0.5 half, 0.0 push)
    """
    s = (fthg - ftag) + lines
    w_home = np.where(s >= 0.499, 1.0, np.where(s > 0.001, 0.5, 0.0))
    l_home = np.where(s <= -0.499, 1.0, np.where(s < -0.001, 0.5, 0.0))
    return w_home, l_home


class PoissonStrengthModel:
    """
    Time- and season-decayed Poisson/Quasi-Poisson attack/defence model with:
      - promoted-team shrinkage prior
      - red-card match downweighting
      - optional Dixon-Coles low-score correlation parameter (rho)
    """

    def __init__(
        self,
        half_life=400,
        season_decay=0.84,
        reg=2.5,
        promo_prior=-0.20,
        use_dc=True,
        rho_reg=5.0,
        red_weight=0.75,
        col_h="blendH",
        col_a="blendA",
    ):
        self.half_life = half_life
        self.season_decay = season_decay
        self.reg = reg
        self.promo_prior = promo_prior
        self.use_dc = use_dc
        self.rho_reg = rho_reg
        self.red_weight = red_weight
        self.col_h = col_h
        self.col_a = col_a

    def fit(self, df, as_of, current_season=None, prev_teams=None):
        sub = df.dropna(subset=[self.col_h, self.col_a])
        teams = sorted(set(sub.HomeTeam) | set(sub.AwayTeam))
        idx = {t: i for i, t in enumerate(teams)}
        n = len(teams)
        hi = sub.HomeTeam.map(idx).to_numpy()
        ai = sub.AwayTeam.map(idx).to_numpy()
        hg = sub[self.col_h].to_numpy(float)
        ag = sub[self.col_a].to_numpy(float)

        days = np.maximum((as_of - sub.Date).dt.days.to_numpy(float), 0.0)
        w = 0.5 ** (days / self.half_life)
        if current_season is not None and self.season_decay < 1.0:
            s_order = sorted(sub.season.unique())
            cur_idx = s_order.index(current_season) if current_season in s_order else len(s_order)
            s_diff = np.array([max(cur_idx - s_order.index(s), 0) for s in sub.season])
            w = w * (self.season_decay ** s_diff)
        if self.red_weight < 1.0 and "HR" in sub.columns and "AR" in sub.columns:
            rc = (sub["HR"].fillna(0).to_numpy() + sub["AR"].fillna(0).to_numpy()) > 0
            w = np.where(rc, w * self.red_weight, w)

        att0 = np.zeros(n)
        dfn0 = np.zeros(n)
        if prev_teams is not None and self.promo_prior != 0.0:
            for t, i in idx.items():
                if t not in prev_teams:
                    att0[i] = self.promo_prior
                    dfn0[i] = self.promo_prior

        reg = self.reg

        def nll(p):
            att, dfn, home, mu = p[:n], p[n:2 * n], p[2 * n], p[2 * n + 1]
            lh = mu + home + att[hi] - dfn[ai]
            la = mu + att[ai] - dfn[hi]
            mh, ma = np.exp(lh), np.exp(la)
            f = np.sum(w * (mh - hg * lh)) + np.sum(w * (ma - ag * la))
            da, dd = att - att0, dfn - dfn0
            f += reg * (da @ da + dd @ dd)
            gh, ga = w * (mh - hg), w * (ma - ag)
            g = np.zeros_like(p)
            g[:n] = np.bincount(hi, gh, n) + np.bincount(ai, ga, n) + 2 * reg * da
            g[n:2 * n] = -np.bincount(ai, gh, n) - np.bincount(hi, ga, n) + 2 * reg * dd
            g[2 * n] = gh.sum()
            g[2 * n + 1] = gh.sum() + ga.sum()
            return f, g

        p0 = np.zeros(2 * n + 2)
        p0[:n], p0[n:2 * n] = att0, dfn0
        p0[2 * n + 1] = np.log(np.mean(np.r_[hg, ag]) + 1e-9)
        res = minimize(nll, p0, jac=True, method="L-BFGS-B")
        p = res.x
        self.att = dict(zip(teams, p[:n]))
        self.dfn = dict(zip(teams, p[n:2 * n]))
        self.home, self.mu = float(p[2 * n]), float(p[2 * n + 1])

        self.rho = 0.0
        if self.use_dc:
            hg_i = sub["FTHG"].to_numpy(int)
            ag_i = sub["FTAG"].to_numpy(int)
            mh = np.exp(self.mu + self.home + p[:n][hi] - p[n:2 * n][ai])
            ma = np.exp(self.mu + p[:n][ai] - p[n:2 * n][hi])
            m00 = (hg_i == 0) & (ag_i == 0)
            m10 = (hg_i == 1) & (ag_i == 0)
            m01 = (hg_i == 0) & (ag_i == 1)
            m11 = (hg_i == 1) & (ag_i == 1)

            def rho_nll(r):
                r = r[0]
                t00 = 1.0 - mh[m00] * ma[m00] * r
                t10 = 1.0 + ma[m10] * r
                t01 = 1.0 + mh[m01] * r
                t11 = 1.0 - r
                if (t00 <= 1e-6).any() or (t10 <= 1e-6).any() or (t01 <= 1e-6).any() or t11 <= 1e-6:
                    return 1e9
                val = -(
                    np.sum(w[m00] * np.log(t00))
                    + np.sum(w[m10] * np.log(t10))
                    + np.sum(w[m01] * np.log(t01))
                    + np.sum(w[m11]) * np.log(t11)
                )
                return val + self.rho_reg * (r ** 2)

            r_res = minimize(rho_nll, [-0.05], bounds=[(-0.20, 0.20)], method="L-BFGS-B")
            self.rho = float(r_res.x[0])
        return self

    def log_rates(self, home, away):
        ah = self.att.get(home, self.promo_prior)
        dh = self.dfn.get(home, self.promo_prior)
        aa = self.att.get(away, self.promo_prior)
        da = self.dfn.get(away, self.promo_prior)
        return self.mu + self.home + ah - da, self.mu + aa - dh

    def matrix(self, home, away):
        llh, lla = self.log_rates(home, away)
        return dixon_coles_matrix(np.exp(llh), np.exp(lla), self.rho if self.use_dc else 0.0)

    def probs(self, home, away):
        m = self.matrix(home, away)
        return np.array([np.tril(m, -1).sum(), np.trace(m), np.triu(m, 1).sum()])

    def to_dict(self):
        return {
            "promo_prior": float(self.promo_prior),
            "use_dc": bool(self.use_dc),
            "home": round(float(self.home), 5),
            "mu": round(float(self.mu), 5),
            "rho": round(float(self.rho), 5),
            "att": {k: round(float(v), 5) for k, v in self.att.items()},
            "dfn": {k: round(float(v), 5) for k, v in self.dfn.items()},
        }

    @classmethod
    def from_dict(cls, d):
        obj = cls(promo_prior=float(d["promo_prior"]), use_dc=bool(d["use_dc"]))
        obj.home = float(d["home"])
        obj.mu = float(d["mu"])
        obj.rho = float(d["rho"])
        obj.att = {k: float(v) for k, v in d["att"].items()}
        obj.dfn = {k: float(v) for k, v in d["dfn"].items()}
        return obj


class XGEloTracker:
    """Sequential Elo updated with 35% actual result + 65% npxG expected result."""

    def __init__(self, k=24.0, home_adv=55.0, promo_elo=1410.0, summer_revert=0.25, xg_weight=0.65):
        self.k = k
        self.home_adv = home_adv
        self.promo_elo = promo_elo
        self.summer_revert = summer_revert
        self.xg_weight = xg_weight
        self.ratings = {}
        self.prev_season = None
        self.prev_teams = set()
        self.cur_teams = set()

    def _handle_season(self, season):
        if self.prev_season is not None and season != self.prev_season:
            for t in list(self.ratings):
                self.ratings[t] = (1.0 - self.summer_revert) * self.ratings[t] + self.summer_revert * 1500.0
            self.prev_teams = self.cur_teams
            self.cur_teams = set()
        self.prev_season = season

    def pre_match_features(self, home, away, season):
        self._handle_season(season)
        h_promo = 1.0 if (self.prev_teams and home not in self.prev_teams) else 0.0
        a_promo = 1.0 if (self.prev_teams and away not in self.prev_teams) else 0.0
        rh = self.ratings.get(home, self.promo_elo if h_promo else 1500.0)
        ra = self.ratings.get(away, self.promo_elo if a_promo else 1500.0)
        return (rh + self.home_adv - ra) / 400.0, h_promo - a_promo

    def update(self, home, away, fthg, ftag, npxgh, npxga, season):
        self._handle_season(season)
        self.cur_teams.add(home)
        self.cur_teams.add(away)
        h_promo = 1.0 if (self.prev_teams and home not in self.prev_teams) else 0.0
        a_promo = 1.0 if (self.prev_teams and away not in self.prev_teams) else 0.0
        rh = self.ratings.get(home, self.promo_elo if h_promo else 1500.0)
        ra = self.ratings.get(away, self.promo_elo if a_promo else 1500.0)
        exp_h = 1.0 / (1.0 + 10.0 ** ((ra - (rh + self.home_adv)) / 400.0))
        act_h = 1.0 if fthg > ftag else (0.5 if fthg == ftag else 0.0)
        if not (pd.isna(npxgh) or pd.isna(npxga)):
            p_xg = dixon_coles_probs(max(float(npxgh), 0.05), max(float(npxga), 0.05), -0.06)
            x_score = p_xg[0] + 0.5 * p_xg[1]
            score = (1.0 - self.xg_weight) * act_h + self.xg_weight * x_score
            diff = abs(float(npxgh) - float(npxga))
            mag = np.log1p(diff) if diff > 0.3 else 1.0
        else:
            score = act_h
            gd = abs(fthg - ftag)
            mag = np.log1p(gd) if gd > 0 else 1.0
        delta = self.k * mag * (score - exp_h)
        self.ratings[home] = rh + delta
        self.ratings[away] = ra - delta

    def to_dict(self):
        return {
            "k": float(self.k),
            "home_adv": float(self.home_adv),
            "promo_elo": float(self.promo_elo),
            "summer_revert": float(self.summer_revert),
            "xg_weight": float(self.xg_weight),
            "prev_season": self.prev_season,
            "prev_teams": sorted(self.prev_teams),
            "cur_teams": sorted(self.cur_teams),
            "ratings": {k: round(float(v), 3) for k, v in self.ratings.items()},
        }

    @classmethod
    def from_dict(cls, d):
        obj = cls(
            k=float(d["k"]),
            home_adv=float(d["home_adv"]),
            promo_elo=float(d["promo_elo"]),
            summer_revert=float(d["summer_revert"]),
            xg_weight=float(d["xg_weight"]),
        )
        obj.prev_season = d.get("prev_season")
        obj.prev_teams = set(d.get("prev_teams") or [])
        obj.cur_teams = set(d.get("cur_teams") or [])
        obj.ratings = {k: float(v) for k, v in (d.get("ratings") or {}).items()}
        return obj


class LeagueStage1:
    """Bundle of per-league Stage-1 strength models (Goals+xG DC, npxG, SOT, Shots)."""

    def fit(self, train_raw, as_of, current_season, prev_teams):
        train = impute_xg_strict(train_raw)
        self.blend_dc = PoissonStrengthModel(
            half_life=400, season_decay=0.84, reg=2.5, promo_prior=-0.20,
            use_dc=True, col_h="blendH", col_a="blendA",
        ).fit(train, as_of, current_season, prev_teams)
        self.npxg = PoissonStrengthModel(
            half_life=400, season_decay=0.84, reg=2.5, promo_prior=-0.20,
            use_dc=False, col_h="npxgH", col_a="npxgA",
        ).fit(train, as_of, current_season, prev_teams)
        has_sot = "HST" in train.columns and "AST" in train.columns and train[["HST", "AST"]].notna().all(axis=1).sum() >= 30
        has_sh = "HS" in train.columns and "AS" in train.columns and train[["HS", "AS"]].notna().all(axis=1).sum() >= 30
        self.sot = PoissonStrengthModel(
            half_life=270, season_decay=0.80, reg=2.0, promo_prior=-0.16,
            use_dc=False, col_h="HST", col_a="AST",
        ).fit(train, as_of, current_season, prev_teams) if has_sot else None
        self.shots = PoissonStrengthModel(
            half_life=270, season_decay=0.80, reg=2.0, promo_prior=-0.14,
            use_dc=False, col_h="HS", col_a="AS",
        ).fit(train, as_of, current_season, prev_teams) if has_sh else None
        return self

    def match_features(self, home, away, xg_elo_diff, promo_diff, ah_open_line=np.nan, ah_close_line=np.nan):
        m = self.blend_dc.matrix(home, away)
        pb = np.array([np.tril(m, -1).sum(), np.trace(m), np.triu(m, 1).sum()])
        ou_p = ou25_prob_from_matrix(m)
        ah_open_p, ah_open_r = ah_stats_from_matrix(m, ah_open_line)
        ah_close_p, ah_close_r = ah_stats_from_matrix(m, ah_close_line)
        llh_np, lla_np = self.npxg.log_rates(home, away)
        if self.sot is not None:
            llh_sot, lla_sot = self.sot.log_rates(home, away)
            sot_diff, sot_sum = llh_sot - lla_sot, llh_sot + lla_sot
        else:
            sot_diff, sot_sum = 0.0, 2.95
        if self.shots is not None:
            llh_sh, lla_sh = self.shots.log_rates(home, away)
            sh_diff, sh_sum = llh_sh - lla_sh, llh_sh + lla_sh
        else:
            sh_diff, sh_sum = 0.0, 4.95
        return {
            "b_pH": float(pb[0]), "b_pD": float(pb[1]), "b_pA": float(pb[2]),
            "b_lH": float(np.log(np.clip(pb[0], 1e-6, 1.0))),
            "b_lD": float(np.log(np.clip(pb[1], 1e-6, 1.0))),
            "b_lA": float(np.log(np.clip(pb[2], 1e-6, 1.0))),
            "ou_p": float(ou_p),
            "ou_logit": float(_logit(ou_p)),
            "ah_line": float(ah_open_line) if not pd.isna(ah_open_line) else np.nan,
            "ah_p": float(ah_open_p) if not pd.isna(ah_open_p) else np.nan,
            "ah_risk": float(ah_open_r) if not pd.isna(ah_open_r) else np.nan,
            "ah_logit": float(_logit(ah_open_p)) if not pd.isna(ah_open_p) else np.nan,
            "ah_close_p": float(ah_close_p) if not pd.isna(ah_close_p) else np.nan,
            "ah_close_risk": float(ah_close_r) if not pd.isna(ah_close_r) else np.nan,
            "npxg_sum": llh_np + lla_np,
            "sot_diff": sot_diff,
            "sot_sum": sot_sum,
            "sh_diff": sh_diff,
            "sh_sum": sh_sum,
            "xg_elo_diff": xg_elo_diff,
            "promo_diff": promo_diff,
        }

    def to_dict(self):
        return {
            "blend_dc": self.blend_dc.to_dict(),
            "npxg": self.npxg.to_dict(),
            "sot": self.sot.to_dict() if self.sot is not None else None,
            "shots": self.shots.to_dict() if self.shots is not None else None,
        }

    @classmethod
    def from_dict(cls, d):
        obj = cls()
        obj.blend_dc = PoissonStrengthModel.from_dict(d["blend_dc"])
        obj.npxg = PoissonStrengthModel.from_dict(d["npxg"])
        obj.sot = PoissonStrengthModel.from_dict(d["sot"]) if d.get("sot") else None
        obj.shots = PoissonStrengthModel.from_dict(d["shots"]) if d.get("shots") else None
        return obj


# ----------------------------------------------------------- stage 2 models -
class MultinomialCalibrator:
    """L2-regularized 3-class softmax calibrator mapping Stage-1 signals to calibrated H/D/A probs."""

    def __init__(self, features=STAGE2_FEATURES, l2=CALIBRATOR_L2):
        self.features = list(features)
        self.l2 = l2

    def fit(self, df):
        X = df[self.features].to_numpy(float)
        y = df["y"].to_numpy(int)
        self.mu = X.mean(axis=0)
        self.sd = X.std(axis=0) + 1e-9
        Xs = (X - self.mu) / self.sd
        n, d = Xs.shape
        Xb = np.column_stack([np.ones(n), Xs])
        l2 = self.l2

        def loss_grad(w):
            W = w.reshape(d + 1, 3)
            Z = Xb @ W
            Z -= Z.max(axis=1, keepdims=True)
            E = np.exp(Z)
            P = E / E.sum(axis=1, keepdims=True)
            ll = -np.mean(np.log(np.clip(P[np.arange(n), y], 1e-12, 1.0)))
            reg_term = 0.5 * l2 / n * np.sum(W[1:] ** 2)
            G = P.copy()
            G[np.arange(n), y] -= 1.0
            dW = (Xb.T @ G) / n
            dW[1:] += (l2 / n) * W[1:]
            return ll + reg_term, dW.ravel()

        res = minimize(loss_grad, np.zeros((d + 1) * 3), jac=True, method="L-BFGS-B")
        self.W = res.x.reshape(d + 1, 3)
        return self

    def predict(self, df):
        X = df[self.features].to_numpy(float)
        Xs = (X - self.mu) / self.sd
        Xb = np.column_stack([np.ones(len(Xs)), Xs])
        Z = Xb @ self.W
        Z -= Z.max(axis=1, keepdims=True)
        E = np.exp(Z)
        return E / E.sum(axis=1, keepdims=True)

    def to_dict(self):
        return {
            "features": list(self.features),
            "l2": float(self.l2),
            "mu": [float(x) for x in self.mu],
            "sd": [float(x) for x in self.sd],
            "W": [[float(v) for v in row] for row in self.W],
        }

    @classmethod
    def from_dict(cls, d):
        obj = cls(features=d["features"], l2=d["l2"])
        obj.mu = np.array(d["mu"], dtype=float)
        obj.sd = np.array(d["sd"], dtype=float)
        obj.W = np.array(d["W"], dtype=float)
        return obj


class BinaryCalibrator:
    """Weighted L2-regularized binary logistic calibrator for Over/Under 2.5 and Asian Handicap."""

    def __init__(self, features, l2=250.0):
        self.features = list(features)
        self.l2 = l2

    def fit(self, df, y_col, weight_col=None):
        cols = self.features + [y_col] + ([weight_col] if weight_col else [])
        sub = df.dropna(subset=cols)
        X = sub[self.features].to_numpy(float)
        y = sub[y_col].to_numpy(float)
        sw = sub[weight_col].to_numpy(float) if weight_col else np.ones(len(sub))
        ok = sw > 0
        X, y, sw = X[ok], y[ok], sw[ok]
        self.mu = X.mean(axis=0)
        self.sd = X.std(axis=0) + 1e-9
        Xs = (X - self.mu) / self.sd
        n, d = Xs.shape
        w_sum = float(sw.sum())
        Xb = np.column_stack([np.ones(n), Xs])
        l2 = self.l2

        def loss_grad(beta):
            z = np.clip(Xb @ beta, -30.0, 30.0)
            p = 1.0 / (1.0 + np.exp(-z))
            ll = -np.sum(sw * (y * np.log(np.clip(p, 1e-12, 1.0)) + (1.0 - y) * np.log(np.clip(1.0 - p, 1e-12, 1.0)))) / w_sum
            reg_term = 0.5 * l2 / w_sum * float(beta[1:] @ beta[1:])
            g = (Xb.T @ (sw * (p - y))) / w_sum
            g[1:] += (l2 / w_sum) * beta[1:]
            return ll + reg_term, g

        res = minimize(loss_grad, np.zeros(d + 1), jac=True, method="L-BFGS-B")
        self.beta = res.x
        return self

    def predict(self, df):
        X = df[self.features].to_numpy(float)
        Xs = (X - self.mu) / self.sd
        Xb = np.column_stack([np.ones(len(Xs)), Xs])
        z = np.clip(Xb @ self.beta, -30.0, 30.0)
        p1 = 1.0 / (1.0 + np.exp(-z))
        return np.column_stack([p1, 1.0 - p1])

    def to_dict(self):
        return {
            "features": list(self.features),
            "l2": float(self.l2),
            "mu": [float(x) for x in self.mu],
            "sd": [float(x) for x in self.sd],
            "beta": [float(x) for x in self.beta],
        }

    @classmethod
    def from_dict(cls, d):
        obj = cls(features=d["features"], l2=d["l2"])
        obj.mu = np.array(d["mu"], dtype=float)
        obj.sd = np.array(d["sd"], dtype=float)
        obj.beta = np.array(d["beta"], dtype=float)
        return obj


def build_stage1_dataset(hist, burn_in_seasons=2, step_days=14, use_cache=True, verbose=True):
    """Generate strictly out-of-sample Stage-1 features across 1X2, O/U 2.5, and Asian Handicap."""
    all_seasons = sorted(hist.season.unique())
    if len(all_seasons) <= burn_in_seasons:
        sys.exit(f"Need more than {burn_in_seasons} seasons of history; only found {all_seasons}.")
    eval_seasons = all_seasons[burn_in_seasons:]

    # Cache Stage-1 walk-forward dataset per model version for 7 days (avoid 4-min daily rebuilds;
    # live league Dixon-Coles & xG-Elo models still refit on 100% of latest matches every boot in ~5s)
    sig_str = f"{MODEL_VERSION}|{all_seasons}|{len(LEAGUES)}|{step_days}"
    sig = hashlib.sha1(sig_str.encode()).hexdigest()[:12]
    cache_path = CACHE / f"stage1_{sig}.csv"
    if use_cache and cache_path.exists() and (time.time() - cache_path.stat().st_mtime) < 7 * 86400:
        df = pd.read_csv(cache_path, parse_dates=["Date"])
        df["season"] = df["season"].astype(str)
        return df

    records = []
    for code, name in LEAGUES.items():
        lg = hist[hist.league == code].sort_values("Date").reset_index(drop=True)
        lg_seasons = sorted(lg.season.unique())
        tracker = XGEloTracker()
        xged_list, pd_list = [], []
        for r in lg.itertuples():
            ed, pdiff = tracker.pre_match_features(r.HomeTeam, r.AwayTeam, r.season)
            xged_list.append(ed)
            pd_list.append(pdiff)
            tracker.update(r.HomeTeam, r.AwayTeam, r.FTHG, r.FTAG, r.npxgH, r.npxgA, r.season)
        lg = pd.concat(
            [lg, pd.DataFrame({"xg_elo_diff": xged_list, "promo_diff": pd_list})],
            axis=1,
        )

        sub_eval = lg[lg.season.isin(eval_seasons)]
        if sub_eval.empty:
            continue
        t, end = sub_eval.Date.min(), sub_eval.Date.max()
        while t <= end:
            chunk = sub_eval[(sub_eval.Date >= t) & (sub_eval.Date < t + pd.Timedelta(days=step_days))]
            train = lg[lg.Date < t]
            if len(chunk) and len(train) > 300:
                cur_s = chunk.season.iloc[0]
                si = lg_seasons.index(cur_s)
                prev_t = (
                    set(lg[lg.season == lg_seasons[si - 1]].HomeTeam)
                    | set(lg[lg.season == lg_seasons[si - 1]].AwayTeam)
                    if si > 0
                    else None
                )
                s1 = LeagueStage1().fit(train, t, cur_s, prev_t)
                for r in chunk.itertuples():
                    f = s1.match_features(
                        r.HomeTeam, r.AwayTeam, r.xg_elo_diff, r.promo_diff,
                        ah_open_line=r.ahOpenLine, ah_close_line=r.ahCloseLine,
                    )
                    w_ah, l_ah = (
                        ah_settle_arrays(np.array([r.FTHG]), np.array([r.FTAG]), np.array([r.ahOpenLine]))
                        if not pd.isna(r.ahOpenLine)
                        else (np.array([0.0]), np.array([0.0]))
                    )
                    res_w = float(w_ah[0] + l_ah[0])
                    f.update(
                        {
                            "Date": r.Date,
                            "season": r.season,
                            "league": code,
                            "FTHG": int(r.FTHG),
                            "FTAG": int(r.FTAG),
                            "y": 0 if r.FTHG > r.FTAG else (1 if r.FTHG == r.FTAG else 2),
                            "y_ou": 1 if (r.FTHG + r.FTAG) >= 3 else 0,
                            "y_ah": 1.0 if w_ah[0] > 0 else 0.0,
                            "w_ah": res_w,
                            "closeH": r.closeH, "closeD": r.closeD, "closeA": r.closeA,
                            "openH": r.openH, "openD": r.openD, "openA": r.openA,
                            "maxOpenH": r.maxOpenH, "maxOpenD": r.maxOpenD, "maxOpenA": r.maxOpenA,
                            "ouCloseO": r.ouCloseO, "ouCloseU": r.ouCloseU,
                            "ouOpenO": r.ouOpenO, "ouOpenU": r.ouOpenU,
                            "ouMaxOpenO": r.ouMaxOpenO, "ouMaxOpenU": r.ouMaxOpenU,
                            "ahOpenLine": r.ahOpenLine, "ahCloseLine": r.ahCloseLine,
                            "ahCloseH": r.ahCloseH, "ahCloseA": r.ahCloseA,
                            "ahOpenH": r.ahOpenH, "ahOpenA": r.ahOpenA,
                            "ahMaxOpenH": r.ahMaxOpenH, "ahMaxOpenA": r.ahMaxOpenA,
                        }
                    )
                    records.append(f)
            t += pd.Timedelta(days=step_days)
        if verbose:
            print(f"  stage-1 done {name}")

    df = pd.DataFrame(records).sort_values("Date").reset_index(drop=True)
    if use_cache and len(df):
        df.to_csv(cache_path, index=False)
    return df


# ------------------------------------------------------------- backtest ----
def eval_bets(P, O, y, edge, M_close=None):
    ev = P * O - 1.0
    best = ev.argmax(axis=1)
    bev = ev.max(axis=1)
    mask = bev > edge
    if not mask.any():
        return 0, 0.0, 0.0
    won = best[mask] == y[mask]
    profit = np.where(won, O[mask, best[mask]] - 1.0, -1.0)
    clv = float((M_close[mask, best[mask]] * O[mask, best[mask]] - 1.0).mean()) if M_close is not None else 0.0
    return int(mask.sum()), float(profit.mean()), clv


def _downsample_curve(cum, dates_str, max_pts=120):
    if len(cum) == 0:
        return []
    step = max(len(cum) // max_pts, 1)
    idx_pts = list(range(0, len(cum), step))
    if idx_pts[-1] != len(cum) - 1:
        idx_pts.append(len(cum) - 1)
    return [{"bet": int(i + 1), "date": str(dates_str[i]), "pnl": round(float(cum[i]), 2)} for i in idx_pts]


def _load_seed_calibrators():
    """Load tiny pre-fitted Stage-2 calibrator weights for instant cloud cold-start."""
    import json
    candidates = [
        CACHE / "stage2_calibrators.json",
        Path(__file__).resolve().parent / "seed_cache" / "stage2_calibrators.json",
    ]
    for p in candidates:
        if p.exists():
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
                if d.get("model_version") == MODEL_VERSION and "1x2" in d and "ou25" in d and "ah" in d:
                    return (
                        MultinomialCalibrator.from_dict(d["1x2"]),
                        BinaryCalibrator.from_dict(d["ou25"]),
                        BinaryCalibrator.from_dict(d["ah"]),
                    )
            except Exception:
                pass
    return None


def _save_seed_calibrators(cal_1x2, cal_ou, cal_ah, target_path=None):
    import json
    payload = {
        "model_version": MODEL_VERSION,
        "1x2": cal_1x2.to_dict(),
        "ou25": cal_ou.to_dict(),
        "ah": cal_ah.to_dict(),
    }
    p = target_path or (CACHE / "stage2_calibrators.json")
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    except Exception:
        pass


def _load_seed_live_models():
    """Load pre-fitted 27-league Stage-1 + xG-Elo + Stage-2 bundle for instant cloud cold-start."""
    import gzip, json
    candidates = [
        CACHE / "live_models_seed.json.gz",
        Path(__file__).resolve().parent / "seed_cache" / "live_models_seed.json.gz",
    ]
    for p in candidates:
        if p.exists():
            try:
                with gzip.open(p, "rt", encoding="utf-8") as fh:
                    d = json.load(fh)
                if d.get("model_version") != MODEL_VERSION:
                    continue
                cals = d.get("calibrators") or {}
                lms = d.get("league_models") or {}
                elos = d.get("league_elos") or {}
                if not ({"1x2", "ou25", "ah"} <= set(cals.keys())):
                    continue
                if not all(c in lms and c in elos for c in LEAGUES):
                    continue
                cal_dict = {
                    "1x2": MultinomialCalibrator.from_dict(cals["1x2"]),
                    "ou25": BinaryCalibrator.from_dict(cals["ou25"]),
                    "ah": BinaryCalibrator.from_dict(cals["ah"]),
                }
                lm_dict = {c: LeagueStage1.from_dict(lms[c]) for c in LEAGUES}
                elo_dict = {c: XGEloTracker.from_dict(elos[c]) for c in LEAGUES}
                return {
                    "calibrators": cal_dict,
                    "league_models": lm_dict,
                    "league_elos": elo_dict,
                    "cur_season": d.get("cur_season") or season_codes(1)[0],
                    "league_max_date": d.get("league_max_date") or {},
                }
            except Exception:
                pass
    return None


def _save_seed_live_models(cal_dict, league_models, league_elos, cur_season, league_max_date, target_path=None):
    import gzip, json
    payload = {
        "model_version": MODEL_VERSION,
        "cur_season": cur_season,
        "league_max_date": league_max_date,
        "calibrators": {
            "1x2": cal_dict["1x2"].to_dict(),
            "ou25": cal_dict["ou25"].to_dict(),
            "ah": cal_dict["ah"].to_dict(),
        },
        "league_models": {c: league_models[c].to_dict() for c in LEAGUES if c in league_models},
        "league_elos": {c: league_elos[c].to_dict() for c in LEAGUES if c in league_elos},
    }
    p = target_path or (CACHE / "live_models_seed.json.gz")
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(p, "wt", encoding="utf-8", compresslevel=6) as fh:
            json.dump(payload, fh, separators=(",", ":"))
    except Exception:
        pass


def fit_live_models(hist, use_cache=True, fast_boot=False, progress_cb=None):
    """Fit Stage-2 calibrators (1X2, O/U 2.5, AH) and current Stage-1 + xG-Elo models up to today."""
    cur_season = season_codes(1)[0]
    seed_bundle = _load_seed_live_models() if use_cache else None
    if seed_bundle is not None and fast_boot:
        if progress_cb:
            progress_cb("2/5 Loaded pre-fitted 27-league Dixon-Coles & xG-Elo models")
        return (
            seed_bundle["calibrators"],
            seed_bundle["league_models"],
            seed_bundle["league_elos"],
            cur_season,
        )

    if seed_bundle is not None:
        cal_dict = seed_bundle["calibrators"]
        league_models = dict(seed_bundle["league_models"])
        league_elos = dict(seed_bundle["league_elos"])
        seed_dates = dict(seed_bundle.get("league_max_date") or {})
    else:
        seeded = _load_seed_calibrators() if use_cache else None
        if seeded is not None:
            cal_1x2, cal_ou, cal_ah = seeded
        else:
            s1_df = build_stage1_dataset(hist, burn_in_seasons=2, step_days=14, use_cache=use_cache, verbose=False)
            cal_1x2 = MultinomialCalibrator().fit(s1_df)
            cal_ou = BinaryCalibrator(OU_FEATURES, l2=OU_CALIBRATOR_L2).fit(s1_df, y_col="y_ou")
            cal_ah = BinaryCalibrator(AH_FEATURES, l2=AH_CALIBRATOR_L2).fit(s1_df, y_col="y_ah", weight_col="w_ah")
            _save_seed_calibrators(cal_1x2, cal_ou, cal_ah)
        cal_dict = {"1x2": cal_1x2, "ou25": cal_ou, "ah": cal_ah}
        league_models = {}
        league_elos = {}
        seed_dates = {}

    today = pd.Timestamp.today().normalize()
    new_dates = {}
    refitted_any = False
    codes = list(LEAGUES.keys())
    for idx_c, code in enumerate(codes, 1):
        lg = hist[hist.league == code].sort_values("Date").reset_index(drop=True)
        max_dt = str(lg["Date"].max().date()) if len(lg) else ""
        new_dates[code] = max_dt
        if use_cache and code in league_models and code in league_elos and seed_dates.get(code) == max_dt:
            continue
        if progress_cb:
            progress_cb(f"2/5 Fitting league {idx_c}/{len(codes)} ({code})...")
        lg_seasons = sorted(lg.season.unique())
        prev_s = lg_seasons[-2] if (len(lg_seasons) >= 2 and lg_seasons[-1] == cur_season) else lg_seasons[-1]
        prev_t = set(lg[lg.season == prev_s].HomeTeam) | set(lg[lg.season == prev_s].AwayTeam)
        league_models[code] = LeagueStage1().fit(lg, today, cur_season, prev_t)
        tracker = XGEloTracker()
        for r in lg.itertuples():
            tracker.update(r.HomeTeam, r.AwayTeam, r.FTHG, r.FTAG, r.npxgH, r.npxgA, r.season)
        league_elos[code] = tracker
        refitted_any = True
    if refitted_any or seed_bundle is None:
        _save_seed_live_models(cal_dict, league_models, league_elos, cur_season, new_dates)
    return cal_dict, league_models, league_elos, cur_season


def compute_backtest_data(hist, test_seasons=3, step_days=14, use_cache=True, market="1x2"):
    """
    Return structured JSON-friendly walk-forward backtest report for market in {'1x2', 'ou25', 'ah'}.
    Zero look-ahead in both Stage 1 and Stage 2 calibration.
    """
    if use_cache:
        import json
        seed_bt = Path(__file__).resolve().parent / "seed_cache" / "backtest_seed.json"
        if seed_bt.exists():
            try:
                bt_all = json.loads(seed_bt.read_text(encoding="utf-8"))
                key = f"{market}_{test_seasons}"
                if bt_all.get("model_version") == MODEL_VERSION and key in (bt_all.get("reports") or {}):
                    return bt_all["reports"][key]
            except Exception:
                pass
    xg_cov = float(100.0 * hist["xgH"].notna().mean()) if "xgH" in hist.columns else 0.0
    s1_df = build_stage1_dataset(hist, burn_in_seasons=2, step_days=step_days, use_cache=use_cache, verbose=False)
    seasons = sorted(s1_df.season.unique())[-test_seasons:]
    test_df = s1_df[s1_df.season.isin(seasons)].copy()

    if market == "1x2":
        req = ["closeH", "openH", "maxOpenH"]
        test_df = test_df.dropna(subset=req).reset_index(drop=True)
        P_cal = np.zeros((len(test_df), 3))
        t, end = test_df.Date.min(), test_df.Date.max()
        while t <= end:
            mask = (test_df.Date >= t) & (test_df.Date < t + pd.Timedelta(days=step_days))
            if mask.any():
                tr = s1_df[s1_df.Date < t]
                if len(tr) >= 300:
                    cal = MultinomialCalibrator().fit(tr)
                    P_cal[mask.to_numpy()] = cal.predict(test_df.loc[mask])
                else:
                    P_cal[mask.to_numpy()] = test_df.loc[mask, ["b_pH", "b_pD", "b_pA"]].to_numpy()
            t += pd.Timedelta(days=step_days)

        y = test_df["y"].to_numpy(int)
        n = len(y)
        onehot = np.eye(3)[y]
        P_raw = test_df[["b_pH", "b_pD", "b_pA"]].to_numpy()
        O_open = test_df[["openH", "openD", "openA"]].to_numpy()
        O_max = test_df[["maxOpenH", "maxOpenD", "maxOpenA"]].to_numpy()
        O_close = test_df[["closeH", "closeD", "closeA"]].to_numpy()
        M_open = market_probs(O_open)
        M_close = market_probs(O_close)
        outcome_labels = ("Home", "Draw", "Away")
        weights = np.ones(n)
        bins_cfg = [(0.0, 0.15), (0.15, 0.25), (0.25, 0.35), (0.35, 0.50), (0.50, 0.65), (0.65, 1.01)]
        market_title = "1X2 Match Result"
        is_ah = False

    elif market == "ou25":
        req = ["ouCloseO", "ouOpenO", "ouMaxOpenO"]
        test_df = test_df.dropna(subset=req).reset_index(drop=True)
        P_cal = np.zeros((len(test_df), 2))
        t, end = test_df.Date.min(), test_df.Date.max()
        while t <= end:
            mask = (test_df.Date >= t) & (test_df.Date < t + pd.Timedelta(days=step_days))
            if mask.any():
                tr = s1_df[s1_df.Date < t]
                if len(tr) >= 300:
                    cal = BinaryCalibrator(OU_FEATURES, l2=OU_CALIBRATOR_L2).fit(tr, y_col="y_ou")
                    P_cal[mask.to_numpy()] = cal.predict(test_df.loc[mask])
                else:
                    p_ov = test_df.loc[mask, "ou_p"].to_numpy()
                    P_cal[mask.to_numpy()] = np.column_stack([p_ov, 1.0 - p_ov])
            t += pd.Timedelta(days=step_days)

        # Class 0 = Over 2.5, Class 1 = Under 2.5
        y = np.where(test_df["y_ou"].to_numpy(int) == 1, 0, 1)
        n = len(y)
        onehot = np.eye(2)[y]
        p_ov_raw = test_df["ou_p"].to_numpy()
        P_raw = np.column_stack([p_ov_raw, 1.0 - p_ov_raw])
        O_open = test_df[["ouOpenO", "ouOpenU"]].to_numpy()
        O_max = test_df[["ouMaxOpenO", "ouMaxOpenU"]].to_numpy()
        O_close = test_df[["ouCloseO", "ouCloseU"]].to_numpy()
        M_open = market_probs(O_open)
        M_close = market_probs(O_close)
        outcome_labels = ("Over 2.5", "Under 2.5")
        weights = np.ones(n)
        bins_cfg = [(0.25, 0.40), (0.40, 0.48), (0.48, 0.55), (0.55, 0.62), (0.62, 0.75)]
        market_title = "Over / Under 2.5 Goals"
        is_ah = False

    elif market == "ah":
        req = ["ahOpenLine", "ahCloseLine", "ahOpenH", "ahMaxOpenH", "ahCloseH", "ah_logit"]
        test_df = test_df.dropna(subset=req).reset_index(drop=True)
        P_cal = np.zeros((len(test_df), 2))
        t, end = test_df.Date.min(), test_df.Date.max()
        while t <= end:
            mask = (test_df.Date >= t) & (test_df.Date < t + pd.Timedelta(days=step_days))
            if mask.any():
                tr = s1_df[s1_df.Date < t]
                if len(tr.dropna(subset=["ah_logit"])) >= 300:
                    cal = BinaryCalibrator(AH_FEATURES, l2=AH_CALIBRATOR_L2).fit(tr, y_col="y_ah", weight_col="w_ah")
                    P_cal[mask.to_numpy()] = cal.predict(test_df.loc[mask])
                else:
                    pa = test_df.loc[mask, "ah_p"].to_numpy()
                    P_cal[mask.to_numpy()] = np.column_stack([pa, 1.0 - pa])
            t += pd.Timedelta(days=step_days)

        # Class 0 = Home covers AH, Class 1 = Away covers AH (weighted by non-push resolution w_ah)
        y = np.where(test_df["y_ah"].to_numpy(float) > 0.5, 0, 1)
        weights = test_df["w_ah"].to_numpy(float)
        n = len(y)
        onehot = np.eye(2)[y]
        p_ah_raw = test_df["ah_p"].to_numpy()
        P_raw = np.column_stack([p_ah_raw, 1.0 - p_ah_raw])
        O_open = test_df[["ahOpenH", "ahOpenA"]].to_numpy()
        O_max = test_df[["ahMaxOpenH", "ahMaxOpenA"]].to_numpy()
        O_close = test_df[["ahCloseH", "ahCloseA"]].to_numpy()
        M_open = market_probs(O_open)
        M_close = market_probs(O_close)
        # Note: closing AH line can shift by 0.25 from opening; restrict CLV comparison to same-line matches
        same_ah_line = np.abs(test_df["ahCloseLine"].to_numpy(float) - test_df["ahOpenLine"].to_numpy(float)) < 1e-6
        outcome_labels = ("Home AH", "Away AH")
        bins_cfg = [(0.30, 0.42), (0.42, 0.48), (0.48, 0.52), (0.52, 0.58), (0.58, 0.70)]
        market_title = "Asian Handicap"
        is_ah = True
    else:
        raise ValueError(f"Unknown market: {market}")

    B_10 = 0.10 * P_cal + 0.90 * M_open
    B_25 = 0.25 * P_cal + 0.75 * M_open

    w_sum = float(weights.sum())

    def ll(Q, mask=None):
        if mask is None:
            wi, yi, Qi = weights, y, Q
        else:
            wi, yi, Qi = weights[mask], y[mask], Q[mask]
        ws = float(wi.sum())
        if ws <= 0:
            return 0.0
        return float(-np.sum(wi * np.log(np.clip(Qi[np.arange(len(yi)), yi], 1e-9, 1.0))) / ws)

    def br(Q):
        return float(np.sum(weights * np.sum((Q - onehot) ** 2, axis=1)) / max(w_sum, 1e-9))

    ll_open = ll(M_open)
    ll_close = ll(M_close, same_ah_line if is_ah else None)
    models = []
    for label, Q in [
        ("Raw Goals+xG Dixon-Coles", P_raw),
        ("Calibrated (xG+DC+Shots+Elo)", P_cal),
        ("Market (Opening)", M_open),
        ("Market (Sharp Closing)", M_close),
        ("Blend 10/90 (Mod/Open)", B_10),
        ("Blend 25/75 (Mod/Open)", B_25),
    ]:
        lq = ll(Q, same_ah_line if (is_ah and label.endswith("Closing)")) else None)
        models.append({
            "name": label,
            "log_loss": round(lq, 4),
            "vs_open": round(lq - ll_open, 4),
            "vs_close": round(lq - ll_close, 4),
            "brier": round(br(Q), 4),
        })

    per_season = []
    for s in seasons:
        m = (test_df["season"] == s).to_numpy()
        lm, lo = ll(P_cal, m), ll(M_open, m)
        lc = ll(M_close, m & same_ah_line) if is_ah else ll(M_close, m)
        per_season.append({
            "season": s, "matches": int(m.sum()),
            "model": round(lm, 4), "open": round(lo, 4), "close": round(lc, 4),
            "gap_open": round(lm - lo, 4),
        })

    per_league = []
    for code, name in LEAGUES.items():
        m = (test_df["league"] == code).to_numpy()
        if not m.any():
            continue
        lm, lo = ll(P_cal, m), ll(M_open, m)
        lc = ll(M_close, m & same_ah_line) if is_ah else ll(M_close, m)
        per_league.append({
            "code": code, "name": name, "matches": int(m.sum()),
            "model": round(lm, 4), "open": round(lo, 4), "close": round(lc, 4),
            "gap_open": round(lm - lo, 4),
        })

    outcome_cal = [
        {
            "outcome": lbl,
            "actual": round(float(np.sum(weights * (y == i)) / max(w_sum, 1e-9)), 4),
            "model": round(float(np.sum(weights * P_cal[:, i]) / max(w_sum, 1e-9)), 4),
            "market": round(float(np.sum(weights * M_open[:, i]) / max(w_sum, 1e-9)), 4),
        }
        for i, lbl in enumerate(outcome_labels)
    ]

    # Reliability bins (weighted for AH so pushes are excluded cleanly)
    p_flat = P_cal.ravel()
    y_flat = onehot.ravel()
    w_flat = np.repeat(weights, P_cal.shape[1])
    reliability = []
    for b0, b1 in bins_cfg:
        m = (p_flat >= b0) & (p_flat < b1) & (w_flat > 0)
        if m.any():
            ws = float(w_flat[m].sum())
            reliability.append({
                "label": f"{int(b0*100)}–{int(min(b1, 1.0)*100)}%",
                "pred": round(float(np.sum(w_flat[m] * p_flat[m]) / ws), 4),
                "actual": round(float(np.sum(w_flat[m] * y_flat[m]) / ws), 4),
                "count": int(m.sum()),
            })

    dates_str = test_df["Date"].dt.strftime("%Y-%m-%d").to_numpy()
    odds_benchmarks = {}
    fthg_arr = test_df["FTHG"].to_numpy(float)
    ftag_arr = test_df["FTAG"].to_numpy(float)

    for key, label, O in [
        ("open", "Exchange/Avg Opening", O_open),
        ("max_open", "Best-Price Opening (Max)", O_max),
        ("close", "Sharp Closing (BFECH/AvgC)", O_close),
    ]:
        rows = []
        curves = {}
        if is_ah:
            line_arr = test_df["ahCloseLine"].to_numpy(float) if key == "close" else test_df["ahOpenLine"].to_numpy(float)
            risk_arr = test_df["ah_close_risk"].to_numpy(float) if key == "close" else test_df["ah_risk"].to_numpy(float)
            P_use = np.column_stack([test_df["ah_close_p"].to_numpy(), 1.0 - test_df["ah_close_p"].to_numpy()]) if key == "close" else P_cal
            ev = risk_arr[:, None] * (P_use * O - 1.0)
            w_h, l_h = ah_settle_arrays(fthg_arr, ftag_arr, line_arr)
            best = ev.argmax(axis=1)
            bev = ev.max(axis=1)
            for e in (0.00, 0.02, 0.05, 0.10):
                mask = bev > e
                if not mask.any():
                    rows.append({"min_edge": e, "bets": 0, "roi": 0.0, "clv": 0.0})
                    curves[f"{e:.2f}"] = []
                    continue
                b_m = best[mask]
                oh_m, oa_m = O[mask, 0], O[mask, 1]
                prof = np.where(
                    b_m == 0,
                    w_h[mask] * (oh_m - 1.0) - l_h[mask],
                    l_h[mask] * (oa_m - 1.0) - w_h[mask],
                )
                # CLV only where closing line equals bet line
                clv_mask = mask & same_ah_line
                if clv_mask.any():
                    bc = best[clv_mask]
                    clv = float((risk_arr[clv_mask] * (M_close[clv_mask, bc] * O[clv_mask, bc] - 1.0)).mean())
                else:
                    clv = 0.0
                rows.append({"min_edge": e, "bets": int(mask.sum()), "roi": round(float(prof.mean()), 4), "clv": round(clv, 4)})
                curves[f"{e:.2f}"] = _downsample_curve(np.cumsum(prof), dates_str[mask])
        else:
            ev = P_cal * O - 1.0
            best = ev.argmax(axis=1)
            bev = ev.max(axis=1)
            for e in (0.00, 0.02, 0.05, 0.10):
                mask = bev > e
                nb, r, clv = eval_bets(P_cal, O, y, e, M_close)
                rows.append({"min_edge": e, "bets": nb, "roi": round(r, 4), "clv": round(clv, 4)})
                if mask.any():
                    won = best[mask] == y[mask]
                    prof = np.where(won, O[mask, best[mask]] - 1.0, -1.0)
                    curves[f"{e:.2f}"] = _downsample_curve(np.cumsum(prof), dates_str[mask])
                else:
                    curves[f"{e:.2f}"] = []
        odds_benchmarks[key] = {"label": label, "rows": rows, "curves": curves}

    return {
        "market": market,
        "market_title": market_title,
        "matches": n,
        "seasons": seasons,
        "xg_coverage": round(xg_cov, 1),
        "models": models,
        "per_season": per_season,
        "per_league": per_league,
        "outcome_calibration": outcome_cal,
        "reliability": reliability,
        "odds_benchmarks": odds_benchmarks,
    }


def backtest(hist, test_seasons=3, step_days=14, use_cache=True, market="1x2"):
    markets = ["1x2", "ou25", "ah"] if market == "all" else [market]
    for mkt in markets:
        rep = compute_backtest_data(hist, test_seasons=test_seasons, step_days=step_days, use_cache=use_cache, market=mkt)
        print(f"\n==================== {rep['market_title'].upper()} ({rep['matches']} matches, seasons {rep['seasons']}) ====================")
        print(f"Tracked xG coverage: {rep['xg_coverage']:.1f}%\n")
        print(f"{'Model':<28}{'log-loss':>10}{'vs Open':>10}{'vs Close':>10}{'Brier':>10}   (lower = better)")
        for m in rep["models"]:
            print(f"{m['name']:<28}{m['log_loss']:>10.4f}{m['vs_open']:>+10.4f}{m['vs_close']:>+10.4f}{m['brier']:>10.4f}")

        print("\nPer-league log-loss (Calibrated Model vs Opening / Sharp Closing Market):")
        print(f"{'League':<16}{'matches':>8}{'Model':>10}{'Open':>10}{'Close':>10}{'Gap(Open)':>11}")
        for lg in rep["per_league"]:
            print(f"{lg['name']:<16}{lg['matches']:>8}{lg['model']:>10.4f}{lg['open']:>10.4f}{lg['close']:>10.4f}{lg['gap_open']:>+11.4f}")

        print("\nReliability bins (predicted prob vs actual hit rate):")
        for b in rep["reliability"]:
            print(f"  [{b['label']:>7}]: pred={b['pred']:.3f}  actual={b['actual']:.3f}  (n={b['count']})")

        print("\nFlat 1-unit bets (ROI = profit/bet; CLV = edge vs sharp closing):")
        for bm in rep["odds_benchmarks"].values():
            print(f"\n  {bm['label']}:")
            print(f"  {'min edge':<10}{'bets':>8}{'ROI':>10}{'mean CLV':>11}")
            for row in bm["rows"]:
                print(f"  {row['min_edge']:<10.2f}{row['bets']:>8}{row['roi']:>+10.3f}{row['clv']:>+11.3f}")


def compute_upcoming_data(hist, live_state=None, use_cache=True):
    """Return structured upcoming fixtures with calibrated 1X2, Over/Under 2.5, and Asian Handicap signals."""
    if live_state is None:
        live_state = fit_live_models(hist, use_cache=use_cache)
    cals, league_models, league_elos, cur_season = live_state

    fx = fetch(f"{BASE}/fixtures.csv", "fixtures.csv", max_age_h=3)
    fx = fx[fx["Div"].isin(LEAGUES)].copy()
    fx["Date"] = pd.to_datetime(fx["Date"], dayfirst=True, errors="coerce")
    fx = add_odds_columns(fx).sort_values(["Date", "Div", "HomeTeam"])

    fixtures = []
    for r in fx.dropna(subset=["openH"]).itertuples():
        code = r.Div
        ed, pdiff = league_elos[code].pre_match_features(r.HomeTeam, r.AwayTeam, cur_season)
        ah_line = float(r.ahOpenLine) if not pd.isna(r.ahOpenLine) else np.nan
        f = league_models[code].match_features(
            r.HomeTeam, r.AwayTeam, ed, pdiff, ah_open_line=ah_line, ah_close_line=ah_line
        )
        fdf = pd.DataFrame([f])
        p_1x2 = cals["1x2"].predict(fdf)[0]
        p_ou = cals["ou25"].predict(fdf)[0]
        p_ah = cals["ah"].predict(fdf)[0] if not pd.isna(ah_line) else np.array([np.nan, np.nan])

        llh, lla = league_models[code].blend_dc.log_rates(r.HomeTeam, r.AwayTeam)
        elo_h = league_elos[code].ratings.get(r.HomeTeam, league_elos[code].promo_elo)
        elo_a = league_elos[code].ratings.get(r.AwayTeam, league_elos[code].promo_elo)

        # 1X2 odds
        o_open = [float(r.openH), float(r.openD), float(r.openA)]
        o_max = [
            float(r.maxOpenH) if not pd.isna(r.maxOpenH) else o_open[0],
            float(r.maxOpenD) if not pd.isna(r.maxOpenD) else o_open[1],
            float(r.maxOpenA) if not pd.isna(r.maxOpenA) else o_open[2],
        ]
        mk_open = market_probs(np.array([o_open]))[0]
        mk_max = market_probs(np.array([o_max]))[0]

        # Over/Under 2.5 odds
        ou_block = None
        if not pd.isna(r.ouOpenO) and not pd.isna(r.ouOpenU):
            ou_o = [float(r.ouOpenO), float(r.ouOpenU)]
            ou_m = [
                float(r.ouMaxOpenO) if not pd.isna(r.ouMaxOpenO) else ou_o[0],
                float(r.ouMaxOpenU) if not pd.isna(r.ouMaxOpenU) else ou_o[1],
            ]
            ou_block = {
                "model": [round(float(p_ou[0]), 4), round(float(p_ou[1]), 4)],
                "market_open": [round(float(x), 4) for x in market_probs(np.array([ou_o]))[0]],
                "market_max": [round(float(x), 4) for x in market_probs(np.array([ou_m]))[0]],
                "odds_open": [round(x, 2) for x in ou_o],
                "odds_max": [round(x, 2) for x in ou_m],
            }

        # Asian Handicap odds
        ah_block = None
        if not pd.isna(ah_line) and not pd.isna(r.ahOpenH) and not pd.isna(r.ahOpenA):
            ah_o = [float(r.ahOpenH), float(r.ahOpenA)]
            ah_m = [
                float(r.ahMaxOpenH) if not pd.isna(r.ahMaxOpenH) else ah_o[0],
                float(r.ahMaxOpenA) if not pd.isna(r.ahMaxOpenA) else ah_o[1],
            ]
            ah_block = {
                "line": round(ah_line, 2),
                "risk": round(float(f["ah_risk"]), 4),
                "model": [round(float(p_ah[0]), 4), round(float(p_ah[1]), 4)],
                "market_open": [round(float(x), 4) for x in market_probs(np.array([ah_o]))[0]],
                "market_max": [round(float(x), 4) for x in market_probs(np.array([ah_m]))[0]],
                "odds_open": [round(x, 2) for x in ah_o],
                "odds_max": [round(x, 2) for x in ah_m],
            }

        fixtures.append({
            "id": f"{r.Date.strftime('%Y-%m-%d')}_{code}_{r.HomeTeam}_{r.AwayTeam}",
            "date": r.Date.strftime("%Y-%m-%d"),
            "time": str(getattr(r, "Time", "") or ""),
            "league": code,
            "league_name": LEAGUES[code],
            "home": r.HomeTeam,
            "away": r.AwayTeam,
            "model": [round(float(x), 4) for x in p_1x2],
            "market_open": [round(float(x), 4) for x in mk_open],
            "market_max": [round(float(x), 4) for x in mk_max],
            "odds_open": [round(x, 2) for x in o_open],
            "odds_max": [round(x, 2) for x in o_max],
            "ou25": ou_block,
            "ah": ah_block,
            "exp_goals": [round(float(np.exp(llh)), 2), round(float(np.exp(lla)), 2)],
            "elo": [round(float(elo_h), 0), round(float(elo_a), 0)],
        })
    return fixtures


def compute_team_ratings(hist, live_state=None, use_cache=True):
    """Return current-season team power ratings (xG-Elo, Attack, Defence, npxG) per league."""
    if live_state is None:
        live_state = fit_live_models(hist, use_cache=use_cache)
    _, league_models, league_elos, cur_season = live_state

    out = {}
    for code, name in LEAGUES.items():
        lg = hist[hist.league == code]
        cur_lg = lg[lg.season == cur_season]
        teams = sorted(set(cur_lg.HomeTeam) | set(cur_lg.AwayTeam)) if len(cur_lg) else sorted(league_models[code].blend_dc.att.keys())
        m_b = league_models[code].blend_dc
        m_np = league_models[code].npxg
        elo = league_elos[code]

        rows = []
        for t in teams:
            att = float(m_b.att.get(t, m_b.promo_prior))
            dfn = float(m_b.dfn.get(t, m_b.promo_prior))
            np_att = float(m_np.att.get(t, m_np.promo_prior))
            np_dfn = float(m_np.dfn.get(t, m_np.promo_prior))
            mp = int(((cur_lg.HomeTeam == t) | (cur_lg.AwayTeam == t)).sum())
            rows.append({
                "team": t,
                "elo": round(float(elo.ratings.get(t, elo.promo_elo)), 1),
                "attack": round(att, 3),
                "defence": round(dfn, 3),
                "net": round(att + dfn, 3),
                "npxg_att": round(np_att, 3),
                "npxg_def": round(np_dfn, 3),
                "matches": mp,
            })
        rows.sort(key=lambda x: x["net"], reverse=True)
        for i, row in enumerate(rows, 1):
            row["rank"] = i
        out[code] = {"code": code, "name": name, "season": cur_season, "teams": rows}
    return out


def _top_scorelines(m, k=4):
    flat = []
    for i in range(min(7, m.shape[0])):
        for j in range(min(7, m.shape[1])):
            flat.append((float(m[i, j]), f"{i}-{j}"))
    flat.sort(reverse=True)
    return [{"score": sc, "prob": round(p, 4)} for p, sc in flat[:k]]


def _fair_ah_line(m):
    best_ln, best_diff = 0.0, 99.0
    for q in range(-12, 13):
        ln = q * 0.25
        p_eff, _ = ah_stats_from_matrix(m, ln)
        diff = abs(p_eff - 0.5)
        if diff < best_diff:
            best_diff = diff
            best_ln = ln
    return round(best_ln, 2)


def _apply_matrix_shift(p_cal, p_m_base, p_m_adj):
    """Transfer a log-ratio shift from Dixon-Coles matrix onto calibrated probabilities."""
    p_cal = np.clip(np.asarray(p_cal, float), 1e-6, 1.0 - 1e-6)
    p_m_base = np.clip(np.asarray(p_m_base, float), 1e-6, 1.0 - 1e-6)
    p_m_adj = np.clip(np.asarray(p_m_adj, float), 1e-6, 1.0 - 1e-6)
    shifted = p_cal * (p_m_adj / p_m_base)
    return shifted / shifted.sum()


def compute_recent_form_stats(hist, code, team, venue=None, as_of=None, n=5):
    """
    Compute exact last-N league match performance (overall + venue-specific)
    strictly before `as_of` (zero look-ahead).
    """
    sub = hist[hist.league == code]
    if as_of is not None:
        sub = sub[sub.Date < pd.Timestamp(as_of)]
    tm = sub[(sub.HomeTeam == team) | (sub.AwayTeam == team)].tail(n)
    if len(tm) == 0:
        return {
            "n": 0, "results": [], "pts": 0, "ppg": 1.38,
            "gf": 0.0, "ga": 0.0, "gd": 0.0, "xgf": None, "xga": None,
            "venue_n": 0, "venue_ppg": 1.38, "venue_results": [],
        }

    results, pts_list, gfs, gas, xgfs, xgas = [], [], [], [], [], []
    for r in tm.itertuples(index=False):
        is_h = (r.HomeTeam == team)
        gf = float(r.FTHG if is_h else r.FTAG)
        ga = float(r.FTAG if is_h else r.FTHG)
        gfs.append(gf)
        gas.append(ga)
        if gf > ga:
            results.append("W"); pts_list.append(3)
        elif gf == ga:
            results.append("D"); pts_list.append(1)
        else:
            results.append("L"); pts_list.append(0)
        xgf = getattr(r, "xgH" if is_h else "xgA", np.nan)
        xga = getattr(r, "xgA" if is_h else "xgH", np.nan)
        if not pd.isna(xgf) and not pd.isna(xga):
            xgfs.append(float(xgf))
            xgas.append(float(xga))

    # Venue-specific last-N (home games for home team, away games for away team)
    v_res, v_pts = [], []
    if venue in ("H", "A"):
        v_sub = sub[sub.HomeTeam == team].tail(n) if venue == "H" else sub[sub.AwayTeam == team].tail(n)
        for r in v_sub.itertuples(index=False):
            gf = float(r.FTHG if venue == "H" else r.FTAG)
            ga = float(r.FTAG if venue == "H" else r.FTHG)
            if gf > ga:
                v_res.append("W"); v_pts.append(3)
            elif gf == ga:
                v_res.append("D"); v_pts.append(1)
            else:
                v_res.append("L"); v_pts.append(0)

    k = len(pts_list)
    return {
        "n": k,
        "results": results,
        "pts": int(sum(pts_list)),
        "ppg": round(sum(pts_list) / k, 2),
        "gf": round(sum(gfs) / k, 2),
        "ga": round(sum(gas) / k, 2),
        "gd": round((sum(gfs) - sum(gas)) / k, 2),
        "xgf": round(sum(xgfs) / len(xgfs), 2) if xgfs else None,
        "xga": round(sum(xgas) / len(xgas), 2) if xgas else None,
        "venue_n": len(v_pts),
        "venue_ppg": round(sum(v_pts) / len(v_pts), 2) if v_pts else round(sum(pts_list) / k, 2),
        "venue_results": v_res,
    }


def compute_h2h_stats(hist, home, away, as_of=None, max_games=10):
    """
    Compute exact Head-to-Head record between `home` and `away` from our 6-season
    historical database strictly before `as_of` (zero look-ahead).
    """
    sub = hist
    if as_of is not None:
        sub = sub[sub.Date < pd.Timestamp(as_of)]
    m = sub[
        ((sub.HomeTeam == home) & (sub.AwayTeam == away))
        | ((sub.HomeTeam == away) & (sub.AwayTeam == home))
    ].tail(max_games)
    if len(m) == 0:
        return {
            "n": 0, "home_wins": 0, "draws": 0, "away_wins": 0,
            "avg_home_goals": 0.0, "avg_away_goals": 0.0, "avg_total_goals": 0.0,
            "over25_rate": 0.0, "btts_rate": 0.0, "last_meetings": [],
        }

    hw = dr = aw = o25 = btts = 0
    hg_sum = ag_sum = 0.0
    meetings = []
    for r in m.itertuples(index=False):
        if r.HomeTeam == home:
            g_home, g_away = int(r.FTHG), int(r.FTAG)
        else:
            g_home, g_away = int(r.FTAG), int(r.FTHG)
        hg_sum += g_home
        ag_sum += g_away
        if g_home > g_away:
            hw += 1
        elif g_home == g_away:
            dr += 1
        else:
            aw += 1
        if g_home + g_away >= 3:
            o25 += 1
        if g_home >= 1 and g_away >= 1:
            btts += 1
        meetings.append({
            "date": r.Date.strftime("%Y-%m-%d"),
            "home": r.HomeTeam,
            "away": r.AwayTeam,
            "score": f"{int(r.FTHG)}-{int(r.FTAG)}",
        })

    n = len(m)
    return {
        "n": n,
        "home_wins": hw,
        "draws": dr,
        "away_wins": aw,
        "avg_home_goals": round(hg_sum / n, 2),
        "avg_away_goals": round(ag_sum / n, 2),
        "avg_total_goals": round((hg_sum + ag_sum) / n, 2),
        "over25_rate": round(o25 / n, 2),
        "btts_rate": round(btts / n, 2),
        "last_meetings": list(reversed(meetings[-4:])),
    }


def _form_and_h2h_log_deltas(form_h, form_a, h2h):
    """
    Disciplined, Bayesian-shrunk log-xG adjustments for:
      1. Recent 5-match performance & home/away venue momentum (capped +-0.065)
      2. Head-to-Head matchup dominance & scoring tempo (capped +-0.055)
    """
    # 1) Recent performance delta (overall PPG + venue PPG + goal-diff trend)
    sh_h = form_h["n"] / (form_h["n"] + 5.0) if form_h["n"] else 0.0
    sh_a = form_a["n"] / (form_a["n"] + 5.0) if form_a["n"] else 0.0
    edge_h = 0.65 * ((form_h["ppg"] - 1.38) / 1.62) + 0.35 * ((form_h["venue_ppg"] - 1.55) / 1.45)
    edge_a = 0.65 * ((form_a["ppg"] - 1.38) / 1.62) + 0.35 * ((form_a["venue_ppg"] - 1.18) / 1.82)
    rel_form = sh_h * edge_h - sh_a * edge_a
    d_form_h = float(np.clip(0.055 * rel_form, -0.065, 0.065))
    d_form_a = float(np.clip(-0.055 * rel_form, -0.065, 0.065))

    # 2) Head-to-Head shrinkage delta (home point share vs 0.50 + scoring tempo)
    n_h2h = h2h["n"]
    if n_h2h >= 2:
        shrink = n_h2h / (n_h2h + 6.0)
        h_share = (h2h["home_wins"] + 0.5 * h2h["draws"]) / n_h2h
        dom = (h_share - 0.50) * 2.0  # -1..+1
        tempo = float(np.clip((h2h["avg_total_goals"] - 2.65) * 0.035, -0.035, 0.035)) * shrink
        d_h2h_h = float(np.clip(0.055 * shrink * dom + tempo, -0.065, 0.065))
        d_h2h_a = float(np.clip(-0.055 * shrink * dom + tempo, -0.065, 0.065))
    else:
        d_h2h_h, d_h2h_a = 0.0, 0.0

    return d_form_h, d_form_a, d_h2h_h, d_h2h_a


def compute_daily_predictions(hist, live_state=None, days_ahead=7, use_cache=True, force_intel=False):
    """
    Automated daily & weekly match predictor combining:
      1. Live FotMob top-5 league schedule (always up to date, including today)
      2. Tracked xG + Dixon-Coles + npxG + Shots + xG-Elo calibrated probabilities
      3. Automated FotMob injury/suspension & rest-day/fatigue xG adjustments
      4. Backtest-optimal 30/70 Model-Market consensus whenever odds are published
      5. Exact scorelines, Over/Under 2.5, BTTS, Fair AH line, and quantified reasons
    """
    from concurrent.futures import ThreadPoolExecutor
    import match_intel

    if live_state is None:
        live_state = fit_live_models(hist, use_cache=use_cache)
    cals, league_models, league_elos, cur_season = live_state

    # Build lookup of known current-season model team names per league
    league_teams = {}
    for code in LEAGUES:
        lg = hist[(hist.league == code) & (hist.season == cur_season)]
        teams = sorted(set(lg.HomeTeam) | set(lg.AwayTeam))
        if not teams:
            teams = sorted(league_models[code].blend_dc.att.keys())
        league_teams[code] = teams

    def _map_team(code, fm_name):
        teams = league_teams[code]
        if fm_name in teams:
            return fm_name
        best = max(teams, key=lambda t: xg_data._name_sim(t, fm_name))
        return best if xg_data._name_sim(best, fm_name) >= 0.35 else fm_name

    # Index any published bookmaker odds from fixtures.csv for matching
    odds_index = {}
    try:
        up_odds = compute_upcoming_data(hist, live_state=live_state, use_cache=use_cache)
        for fx in up_odds:
            odds_index[(fx["league"], fx["home"], fx["away"])] = fx
    except Exception:
        pass

    schedule = match_intel.get_upcoming_schedule(days_ahead=days_ahead, force=force_intel)
    logo_pack = match_intel.get_team_logos(hist)
    logo_by_lg = logo_pack.get("by_league") or {}
    logo_by_name = logo_pack.get("by_name") or {}
    today_str = dt.date.today().isoformat()
    tomorrow_str = (dt.date.today() + dt.timedelta(days=1)).isoformat()
    near_cutoff = (dt.date.today() + dt.timedelta(days=4)).isoformat()

    # Fetch live FotMob injury/lineup/rest context concurrently for matches within next 4 days that have a FotMob ID
    near_items = [s for s in schedule if s["date"] <= near_cutoff and s.get("match_id")][:30]
    ctx_map = {}
    if near_items:
        def _fetch_ctx(item):
            return item["match_id"], match_intel.get_match_context(
                item["match_id"], item["date"], force=force_intel
            )
        with ThreadPoolExecutor(max_workers=8) as ex:
            for mid, ctx in ex.map(_fetch_ctx, near_items):
                if ctx:
                    ctx_map[mid] = ctx

    predictions = []
    for item in schedule:
        code = item["league"]
        home = _map_team(code, item["home_fm"])
        away = _map_team(code, item["away_fm"])
        lm = league_models[code]
        elo = league_elos[code]

        ed, pdiff = elo.pre_match_features(home, away, cur_season)
        elo_h = float(elo.ratings.get(home, elo.promo_elo))
        elo_a = float(elo.ratings.get(away, elo.promo_elo))

        # Check matching bookmaker odds from fixtures.csv (within +-3d), falling back to live ESPN DraftKings odds
        odds_fx = odds_index.get((code, home, away))
        odds_source = "Exchange/Avg"
        if odds_fx is not None:
            try:
                d_diff = abs((dt.date.fromisoformat(odds_fx["date"]) - dt.date.fromisoformat(item["date"])).days)
                if d_diff > 3:
                    odds_fx = None
            except Exception:
                odds_fx = None
        if odds_fx is None and item.get("espn_odds") and item["espn_odds"].get("odds_1x2"):
            eo = item["espn_odds"]
            o1x2 = eo["odds_1x2"]
            mk1x2 = market_probs(np.array([o1x2]))[0].tolist()
            ou_b = None
            if eo.get("odds_ou25"):
                oou = eo["odds_ou25"]
                mkou = market_probs(np.array([oou]))[0].tolist()
                ou_b = {"odds_open": oou, "odds_max": oou, "market_open": mkou, "market_max": mkou}
            ah_b = None
            if eo.get("ah"):
                oah = eo["ah"]["odds"]
                mkah = market_probs(np.array([oah]))[0].tolist()
                ah_b = {"line": eo["ah"]["line"], "odds_open": oah, "odds_max": oah, "market_open": mkah, "market_max": mkah}
            odds_fx = {
                "odds_open": o1x2,
                "odds_max": o1x2,
                "market_open": mk1x2,
                "market_max": mk1x2,
                "ou25": ou_b,
                "ah": ah_b,
            }
            odds_source = "Live DraftKings"

        ah_mkt_line = odds_fx["ah"]["line"] if (odds_fx and odds_fx.get("ah")) else np.nan
        f = lm.match_features(home, away, ed, pdiff, ah_open_line=ah_mkt_line, ah_close_line=ah_mkt_line)
        fdf = pd.DataFrame([f])

        p_1x2_cal = cals["1x2"].predict(fdf)[0]
        p_ou_cal = cals["ou25"].predict(fdf)[0]

        llh, lla = lm.blend_dc.log_rates(home, away)
        rho = lm.blend_dc.rho if lm.blend_dc.use_dc else 0.0
        xg_h_raw, xg_a_raw = float(np.exp(llh)), float(np.exp(lla))
        m_base = dixon_coles_matrix(xg_h_raw, xg_a_raw, rho)
        pb_base = np.array([np.tril(m_base, -1).sum(), np.trace(m_base), np.triu(m_base, 1).sum()])
        ou_base = ou25_prob_from_matrix(m_base)

        # Compute exact Recent 5-Match Performance (overall + venue) & Head-to-Head from 6-season history
        form_h = compute_recent_form_stats(hist, code, home, venue="H", n=5)
        form_a = compute_recent_form_stats(hist, code, away, venue="A", n=5)
        h2h = compute_h2h_stats(hist, home, away, max_games=10)
        d_form_h, d_form_a, d_h2h_h, d_h2h_a = _form_and_h2h_log_deltas(form_h, form_a, h2h)

        # Apply automated live injury/rest + recent performance + H2H xG adjustments
        ctx = ctx_map.get(item["match_id"])
        d_inj_h = float(ctx["delta_log_xg_h"]) if ctx else 0.0
        d_inj_a = float(ctx["delta_log_xg_a"]) if ctx else 0.0
        d_xg_h = d_inj_h + d_form_h + d_h2h_h
        d_xg_a = d_inj_a + d_form_a + d_h2h_a
        xg_h_adj = float(np.exp(llh + d_xg_h))
        xg_a_adj = float(np.exp(lla + d_xg_a))
        m_adj = dixon_coles_matrix(xg_h_adj, xg_a_adj, rho)
        pb_adj = np.array([np.tril(m_adj, -1).sum(), np.trace(m_adj), np.triu(m_adj, 1).sum()])
        ou_adj = ou25_prob_from_matrix(m_adj)

        p_1x2_adj = _apply_matrix_shift(p_1x2_cal, pb_base, pb_adj)
        p_ou_adj = _apply_matrix_shift(p_ou_cal, [ou_base, 1.0 - ou_base], [ou_adj, 1.0 - ou_adj])
        p_btts = float(1.0 - m_adj[0, :].sum() - m_adj[:, 0].sum() + m_adj[0, 0])
        p_o15 = float(1.0 - m_adj[0, 0] - m_adj[1, 0] - m_adj[0, 1])
        p_u35 = float(sum(m_adj[i, j] for i in range(4) for j in range(4) if i + j <= 3))
        fair_ah = _fair_ah_line(m_adj)
        scorelines = _top_scorelines(m_adj, k=4)

        # Optimal 30% Model / 70% Market consensus when odds exist
        has_odds = odds_fx is not None
        if has_odds:
            mk_1x2 = np.array(odds_fx["market_open"], float)
            p_1x2_final = 0.30 * p_1x2_adj + 0.70 * mk_1x2
            if odds_fx.get("ou25"):
                mk_ou = np.array(odds_fx["ou25"]["market_open"], float)
                p_ou_final = 0.30 * p_ou_adj + 0.70 * mk_ou
            else:
                p_ou_final = p_ou_adj
        else:
            p_1x2_final = p_1x2_adj
            p_ou_final = p_ou_adj

        # Determine headline prediction with automatic anti-loss safeguarding
        # (Straight Win ONLY for dominant, trap-free favorites; otherwise safeguard via 1X/X2 or Goals)
        pH, pD, pA = float(p_1x2_final[0]), float(p_1x2_final[1]), float(p_1x2_final[2])
        p_ov, p_un = float(p_ou_final[0]), float(p_ou_final[1])
        p_o15_c = float(np.clip(p_o15, 0.01, 0.99))
        p_u35_c = float(np.clip(p_u35, 0.01, 0.99))

        fav_is_home = pH >= pA
        fav_name = home if fav_is_home else away
        fav_p = pH if fav_is_home else pA
        dog_p = pA if fav_is_home else pH
        dc_code = "1X" if fav_is_home else "X2"
        dc_prob = fav_p + pD

        # Detect severe anti-loss traps before allowing an unprotected Straight Win
        fav_form = form_h if fav_is_home else form_a
        dog_form = form_a if fav_is_home else form_h
        trap_reasons = []
        if pD >= (0.24 if fav_is_home else 0.23):
            trap_reasons.append(f"draw risk {pD*100:.0f}%")
        if fav_form.get("n", 0) >= 3 and fav_form.get("ppg", 1.5) < 1.0:
            trap_reasons.append(f"{fav_name} cold form ({fav_form['ppg']:.2f} PPG)")
        if dog_form.get("n", 0) >= 3 and dog_form.get("ppg", 1.2) >= 2.2:
            trap_reasons.append(f"opponent hot form ({dog_form['ppg']:.2f} PPG)")
        if h2h.get("n", 0) >= 3:
            fav_h2h_w = h2h["home_wins"] if fav_is_home else h2h["away_wins"]
            if (fav_h2h_w / h2h["n"]) <= 0.25 and fav_p < 0.72:
                trap_reasons.append(f"H2H bogey ({fav_h2h_w}W in {h2h['n']})")

        # Strict Straight-Win gate: >=62% Home or >=65% Away, low draw risk, zero severe traps
        sw_floor = 0.62 if fav_is_home else 0.65
        can_straight_win = (fav_p >= sw_floor) and (len(trap_reasons) == 0)

        safeguarded = False
        safeguard_reason = ""
        pick_market = "STRAIGHT"

        if can_straight_win:
            primary_pick = f"{fav_name} Win"
            primary_code = "H" if fav_is_home else "A"
            primary_prob = fav_p
        else:
            safeguarded = True
            why_blocked = (
                f"{', '.join(trap_reasons)}" if trap_reasons
                else f"{'away' if not fav_is_home else 'home'} win {fav_p*100:.0f}% < {sw_floor*100:.0f}% straight gate"
            )
            side_gap = fav_p - dog_p

            # Evaluate safeguarded alternatives: Double Chance (1X/X2) vs Goals (Over 1.5 / Over 2.5 / Under 3.5)
            # 1) High-tempo coin-flip or risky match -> prefer Over 2.5 / Over 1.5 Goals
            if (side_gap < 0.16 or dc_prob < 0.74) and p_ov >= 0.67 and p_o15_c >= 0.86:
                primary_pick = "Over 2.5 Goals"
                primary_code = "O2.5"
                primary_prob = p_ov
                pick_market = "GOALS"
                safeguard_reason = f"Avoided risky 1X2 ({why_blocked}) → pivoted to Over 2.5 Goals ({p_ov*100:.0f}%)"
            elif (side_gap < 0.16 or dc_prob < 0.76) and p_o15_c >= 0.82:
                primary_pick = "Over 1.5 Goals"
                primary_code = "O1.5"
                primary_prob = p_o15_c
                pick_market = "GOALS"
                safeguard_reason = f"Avoided risky 1X2 ({why_blocked}) → safeguarded with Over 1.5 Goals ({p_o15_c*100:.0f}%)"
            elif (side_gap < 0.18 or dc_prob < 0.75) and p_u35_c >= 0.82:
                primary_pick = "Under 3.5 Goals"
                primary_code = "U3.5"
                primary_prob = p_u35_c
                pick_market = "GOALS"
                safeguard_reason = f"Tight low-scoring matchup ({why_blocked}) → safeguarded with Under 3.5 Goals ({p_u35_c*100:.0f}%)"
            elif dc_prob >= 0.72 and side_gap >= 0.08:
                primary_pick = f"{fav_name} or Draw ({dc_code})"
                primary_code = dc_code
                primary_prob = dc_prob
                pick_market = "DOUBLE_CHANCE"
                safeguard_reason = f"Protected {fav_name} Win ({fav_p*100:.0f}%) with {dc_code} ({dc_prob*100:.0f}%) · {why_blocked}"
            elif p_o15_c >= 0.78 and p_o15_c >= dc_prob + 0.05:
                primary_pick = "Over 1.5 Goals"
                primary_code = "O1.5"
                primary_prob = p_o15_c
                pick_market = "GOALS"
                safeguard_reason = f"Even 1X2 ({why_blocked}) → safer Over 1.5 Goals ({p_o15_c*100:.0f}%)"
            elif p_u35_c >= 0.78 and p_u35_c >= dc_prob + 0.05:
                primary_pick = "Under 3.5 Goals"
                primary_code = "U3.5"
                primary_prob = p_u35_c
                pick_market = "GOALS"
                safeguard_reason = f"Even low-xG match ({why_blocked}) → safer Under 3.5 Goals ({p_u35_c*100:.0f}%)"
            else:
                primary_pick = f"{fav_name} or Draw ({dc_code})"
                primary_code = dc_code
                primary_prob = dc_prob
                pick_market = "DOUBLE_CHANCE"
                safeguard_reason = f"Protected {fav_name} Win ({fav_p*100:.0f}%) with {dc_code} ({dc_prob*100:.0f}%) · {why_blocked}"

        # Secondary goals/totals call
        if p_ov >= 0.56:
            goals_pick, goals_prob = "Over 2.5 Goals", p_ov
        elif p_un >= 0.56:
            goals_pick, goals_prob = "Under 2.5 Goals", p_un
        elif p_btts >= 0.58:
            goals_pick, goals_prob = "Both Teams to Score (Yes)", p_btts
        else:
            goals_pick = "Lean Over 2.5" if p_ov >= 0.50 else "Lean Under 2.5"
            goals_prob = max(p_ov, p_un)

        # Value signal if odds exist (across 1X2 & O/U 2.5)
        best_value = None
        if has_odds:
            cands = []
            for idx_k, lbl in enumerate(("H", "D", "A")):
                od = odds_fx["odds_max"][idx_k]
                ev_k = p_1x2_final[idx_k] * od - 1.0
                cands.append({"market": "1x2", "pick": lbl, "odds": od, "ev": float(ev_k), "prob": float(p_1x2_final[idx_k])})
            if odds_fx.get("ou25"):
                for idx_k, lbl in enumerate(("O2.5", "U2.5")):
                    od = odds_fx["ou25"]["odds_max"][idx_k]
                    ev_k = p_ou_final[idx_k] * od - 1.0
                    cands.append({"market": "ou25", "pick": lbl, "odds": od, "ev": float(ev_k), "prob": float(p_ou_final[idx_k])})
            cands.sort(key=lambda c: c["ev"], reverse=True)
            if cands and cands[0]["ev"] > 0.02 and cands[0]["odds"] <= 4.5:
                best_value = {
                    "market": cands[0]["market"],
                    "pick": cands[0]["pick"],
                    "odds": round(cands[0]["odds"], 2),
                    "ev": round(cands[0]["ev"], 4),
                    "prob": round(cands[0]["prob"], 4),
                }

        # Confidence tier (calibrated fairly across Straight Win, Double Chance & Goals safeguards)
        is_dc = primary_code in ("1X", "X2")
        is_safe_goals = primary_code in ("O1.5", "U3.5")
        is_o25_primary = primary_code in ("O2.5", "BTTS")
        if (
            (pick_market == "STRAIGHT" and primary_prob >= 0.66)
            or (is_dc and primary_prob >= 0.78)
            or (is_safe_goals and primary_prob >= 0.84)
            or (is_o25_primary and primary_prob >= 0.68)
        ):
            confidence = "HIGH"
        elif (
            (pick_market == "STRAIGHT" and primary_prob >= 0.58)
            or (is_dc and primary_prob >= 0.71)
            or (is_safe_goals and primary_prob >= 0.78)
            or (is_o25_primary and primary_prob >= 0.60)
        ):
            confidence = "MEDIUM"
        else:
            confidence = "TOSS-UP"

        # Build quantified, human-readable reasoning ("Why the system predicted this")
        att_h = float(lm.blend_dc.att.get(home, lm.blend_dc.promo_prior))
        dfn_h = float(lm.blend_dc.dfn.get(home, lm.blend_dc.promo_prior))
        att_a = float(lm.blend_dc.att.get(away, lm.blend_dc.promo_prior))
        dfn_a = float(lm.blend_dc.dfn.get(away, lm.blend_dc.promo_prior))
        net_h, net_a = att_h + dfn_h, att_a + dfn_a
        elo_gap = elo_h - elo_a
        np_llh, np_lla = lm.npxg.log_rates(home, away)
        npxg_h, npxg_a = float(np.exp(np_llh)), float(np.exp(np_lla))

        reasons = []
        # Reason 1: xG-Elo & Underlying Team Strength
        if abs(elo_gap) >= 45:
            stronger = home if elo_gap > 0 else away
            weaker = away if elo_gap > 0 else home
            reasons.append({
                "tag": "Strength & Elo",
                "text": (
                    f"{stronger} hold a +{abs(elo_gap):.0f} xG-Elo edge ({elo_h:.0f} vs {elo_a:.0f}) and stronger "
                    f"underlying composite rating ({net_h:+.2f} vs {net_a:+.2f}), projecting {npxg_h:.2f}–{npxg_a:.2f} non-penalty xG."
                ),
            })
        else:
            reasons.append({
                "tag": "Strength & Elo",
                "text": (
                    f"Evenly matched on xG-Elo ({home} {elo_h:.0f} vs {away} {elo_a:.0f}; net ratings {net_h:+.2f} vs {net_a:+.2f}), "
                    f"giving home advantage a modest tilt ({npxg_h:.2f}–{npxg_a:.2f} npxG)."
                ),
            })

        # Reason 2: Expected Goals & Scoreline Profile
        tot_xg = xg_h_adj + xg_a_adj
        top2 = f"{scorelines[0]['score']} ({scorelines[0]['prob']*100:.0f}%) and {scorelines[1]['score']} ({scorelines[1]['prob']*100:.0f}%)"
        ah_str = f"{fair_ah:+.2f}".replace(".00", ".0")
        reasons.append({
            "tag": "xG & Scorelines",
            "text": (
                f"Dixon-Coles projects {xg_h_adj:.2f}–{xg_a_adj:.2f} goals (total {tot_xg:.2f}, fair AH {home} {ah_str}), "
                f"placing Over 2.5 at {p_ov*100:.0f}% and BTTS at {p_btts*100:.0f}%. Most likely scores: {top2}."
            ),
        })

        # Reason 3: Live FotMob Injuries & Squad Availability
        if ctx:
            hk, ak = ctx["home_key_out"], ctx["away_key_out"]
            hu, au = ctx["home_unav_count"], ctx["away_unav_count"]
            dx_h, dx_a = xg_h_adj - xg_h_raw, xg_a_adj - xg_a_raw
            if hk or ak:
                parts = []
                if hk:
                    names = ", ".join(p["name"] for p in hk[:3])
                    parts.append(f"{home} missing {len(hk)} key player(s) ({names}, €{ctx['home_key_mv']:.0f}M)")
                if ak:
                    names = ", ".join(p["name"] for p in ak[:3])
                    parts.append(f"{away} missing {len(ak)} key player(s) ({names}, €{ctx['away_key_mv']:.0f}M)")
                shift_str = f"Adjusted xG by {dx_h:+.2f} / {dx_a:+.2f}."
                reasons.append({"tag": "Injuries & XI", "text": "; ".join(parts) + f". {shift_str}"})
            elif hu >= 3 or au >= 3:
                reasons.append({
                    "tag": "Injuries & XI",
                    "text": (
                        f"Squad depth impact: {home} have {hu} player(s) unavailable vs {away} with {au} "
                        f"({ctx['lineup_type']} XI; xG shift {dx_h:+.2f} / {dx_a:+.2f})."
                    ),
                })
            else:
                reasons.append({
                    "tag": "Injuries & XI",
                    "text": f"Clean availability on FotMob ({hu} vs {au} unavailable, {ctx['lineup_type']} XI) — historical xG form carries full weight.",
                })
        else:
            reasons.append({
                "tag": "Injuries & XI",
                "text": "Early preview (>4 days out) — pure xG/Elo model forecast; injuries and lineups auto-sync closer to kickoff.",
            })

        # Reason 4: Recent 5-Match Performance (Factored into xG) & Rest
        h_form_use = (form_h["results"] if form_h["n"] else (ctx["home_form"] if (ctx and ctx["home_form"]) else item.get("espn_home_form") or []))
        a_form_use = (form_a["results"] if form_a["n"] else (ctx["away_form"] if (ctx and ctx["away_form"]) else item.get("espn_away_form") or []))
        stadium_use = (ctx["stadium"] if (ctx and ctx["stadium"]) else item.get("espn_stadium") or "")
        r_bits = []
        if form_h["n"] and form_a["n"]:
            hf_str = "-".join(form_h["results"])
            af_str = "-".join(form_a["results"])
            r_bits.append(
                f"Last 5: {home} [{hf_str}] ({form_h['ppg']:.2f} PPG, {form_h['gf']:.1f}-{form_h['ga']:.1f} G/gm; home {form_h['venue_ppg']:.2f} PPG) "
                f"vs {away} [{af_str}] ({form_a['ppg']:.2f} PPG, {form_a['gf']:.1f}-{form_a['ga']:.1f} G/gm; away {form_a['venue_ppg']:.2f} PPG)"
            )
            if abs(d_form_h) >= 0.01:
                r_bits.append(f"form xG shift {d_form_h:+.3f}/{d_form_a:+.3f}")
        elif h_form_use or a_form_use:
            r_bits.append(f"Last 5 form: {home} [{'-'.join(h_form_use) or '—'}] vs {away} [{'-'.join(a_form_use) or '—'}]")
        if ctx and ctx["home_rest_days"] and ctx["away_rest_days"]:
            rh, ra = ctx["home_rest_days"], ctx["away_rest_days"]
            if abs(rh - ra) >= 2 and min(rh, ra) <= 3:
                tired = home if rh < ra else away
                r_bits.append(f"{tired} short turnaround ({min(rh, ra)}d vs {max(rh, ra)}d rest)")
            else:
                r_bits.append(f"Rest: {home} {rh}d vs {away} {ra}d")
        if r_bits:
            reasons.append({"tag": "Recent Form", "text": " · ".join(r_bits) + "."})

        # Reason 5: Head-to-Head (Factored into xG)
        if h2h["n"] >= 1:
            last_sc = ", ".join(f"{m['home'][:3]} {m['score']} {m['away'][:3]}" for m in h2h["last_meetings"][:3])
            h2h_shift_txt = f" · H2H xG shift {d_h2h_h:+.3f}/{d_h2h_a:+.3f}" if abs(d_h2h_h) >= 0.008 or abs(d_h2h_a) >= 0.008 else ""
            reasons.append({
                "tag": "Head-to-Head",
                "text": (
                    f"Last {h2h['n']} meetings: {home} {h2h['home_wins']}W-{h2h['draws']}D-{h2h['away_wins']}L "
                    f"(avg {h2h['avg_total_goals']:.2f} goals, {h2h['over25_rate']*100:.0f}% O2.5; recent: {last_sc}){h2h_shift_txt}."
                ),
            })
        elif ctx and ctx.get("h2h"):
            h2 = ctx["h2h"]
            reasons.append({
                "tag": "Head-to-Head",
                "text": f"FotMob H2H: {home} {h2['home_wins']}W-{h2['draws']}D-{h2['away_wins']}L vs {away}.",
            })
        else:
            reasons.append({
                "tag": "Head-to-Head",
                "text": f"No recent league meetings in 6-season database (newly promoted/cross-tier pairing) — neutral H2H prior applied.",
            })

        # Reason 5: Market Consensus / Value Signal
        if has_odds:
            mk_str = f"{odds_fx['market_open'][0]*100:.0f}/{odds_fx['market_open'][1]*100:.0f}/{odds_fx['market_open'][2]*100:.0f}%"
            if best_value:
                reasons.append({
                    "tag": "Market Consensus",
                    "text": (
                        f"Blended 30/70 with {odds_source} ({mk_str}). Best value edge: "
                        f"{best_value['pick']} @ {best_value['odds']:.2f} ({best_value['ev']*100:+.1f}% EV)."
                    ),
                })
            else:
                reasons.append({
                    "tag": "Market Consensus",
                    "text": f"Closely aligned with {odds_source} ({mk_str}); using optimal 30/70 Model-Market consensus probabilities.",
                })
        else:
            reasons.append({
                "tag": "Market Consensus",
                "text": "Pre-odds forecast from calibrated xG + Dixon-Coles + live context (odds will auto-blend once published).",
            })

        # Composite Conviction / Shortlist Rank Score (0–99) for Top 2 / 5 / 10 / 15 / 20 ranking
        # Balanced across Straight Wins, Double Chance (1X/X2) and Goals Safeguards (O1.5/O2.5/U3.5)
        if is_dc:
            base_score = 54.0 + (primary_prob - 0.70) * 165.0
        elif is_safe_goals:
            base_score = 54.0 + (primary_prob - 0.78) * 175.0
        elif is_o25_primary:
            base_score = 56.0 + (primary_prob - 0.64) * 165.0
        else:
            base_score = 56.0 + (primary_prob - 0.60) * 145.0
        if has_odds:
            # Reward when model & market agree on the same favourite
            mod_fav = int(np.argmax(p_1x2_adj))
            mkt_fav = int(np.argmax(odds_fx["market_open"]))
            base_score += 5.0 if mod_fav == mkt_fav else -4.0
        if best_value:
            base_score += min(4.0, best_value["ev"] * 40.0)
        if ctx:
            if ctx["lineup_type"] in ("confirmed", "standard"):
                base_score += 3.0
            key_tot = len(ctx["home_key_out"]) + len(ctx["away_key_out"])
            if key_tot >= 5:
                base_score -= 3.0
        rank_score = int(round(float(np.clip(base_score, 15.0, 99.0))))

        day_bucket = "today" if item["date"] == today_str else ("tomorrow" if item["date"] == tomorrow_str else "upcoming")
        predictions.append({
            "id": f"{item['date']}_{code}_{home}_{away}",
            "match_id": item["match_id"],
            "date": item["date"],
            "kickoff_utc": item["kickoff_utc"],
            "day_bucket": day_bucket,
            "league": code,
            "league_name": LEAGUES[code],
            "home": home,
            "away": away,
            "home_logo": item.get("home_logo") or (logo_by_lg.get(code) or {}).get(home) or logo_by_name.get(home) or "",
            "away_logo": item.get("away_logo") or (logo_by_lg.get(code) or {}).get(away) or logo_by_name.get(away) or "",
            "primary_pick": primary_pick,
            "primary_code": primary_code,
            "primary_prob": round(primary_prob, 4),
            "pick_market": pick_market,
            "safeguarded": safeguarded,
            "safeguard_reason": safeguard_reason,
            "goals_pick": goals_pick,
            "goals_prob": round(goals_prob, 4),
            "confidence": confidence,
            "rank_score": rank_score,
            "probs_1x2": [round(pH, 4), round(pD, 4), round(pA, 4)],
            "probs_model_only": [round(float(x), 4) for x in p_1x2_adj],
            "probs_ou25": [round(p_ov, 4), round(p_un, 4)],
            "prob_btts": round(p_btts, 4),
            "prob_o15": round(float(np.clip(p_o15, 0.01, 0.99)), 4),
            "prob_u35": round(float(np.clip(p_u35, 0.01, 0.99)), 4),
            "fair_ah": fair_ah,
            "exp_goals_raw": [round(xg_h_raw, 2), round(xg_a_raw, 2)],
            "exp_goals_adj": [round(xg_h_adj, 2), round(xg_a_adj, 2)],
            "elo": [round(elo_h, 0), round(elo_a, 0)],
            "scorelines": scorelines,
            "has_odds": has_odds,
            "odds_source": odds_source if has_odds else None,
            "odds_1x2": odds_fx["odds_open"] if has_odds else None,
            "odds_ou25": odds_fx["ou25"]["odds_open"] if (has_odds and odds_fx.get("ou25")) else None,
            "best_value": best_value,
            "lineup_status": ctx["lineup_type"] if ctx else "early",
            "stadium": stadium_use,
            "referee": ctx["referee"] if ctx else "",
            "home_form": h_form_use,
            "away_form": a_form_use,
            "form_h": form_h,
            "form_a": form_a,
            "h2h": h2h,
            "adjustments": {
                "inj_h": round(d_inj_h, 3), "inj_a": round(d_inj_a, 3),
                "form_h": round(d_form_h, 3), "form_a": round(d_form_a, 3),
                "h2h_h": round(d_h2h_h, 3), "h2h_a": round(d_h2h_a, 3),
            },
            "home_unav": ctx["home_unav_count"] if ctx else 0,
            "away_unav": ctx["away_unav_count"] if ctx else 0,
            "home_rest": ctx["home_rest_days"] if ctx else None,
            "away_rest": ctx["away_rest_days"] if ctx else None,
            "reasons": reasons,
        })

    # Rank all predictions from highest conviction (#1) to lowest so Top 2/5/10/15/20 shortlists are instant
    predictions.sort(key=lambda p: (p["rank_score"], p["primary_prob"], -int(p["day_bucket"] != "today")), reverse=True)
    for r_i, p in enumerate(predictions, 1):
        p["rank"] = r_i

    return {
        "today_date": today_str,
        "tomorrow_date": tomorrow_str,
        "generated_at": dt.datetime.now().strftime("%Y-%m-%d %H:%M"),
        "count": len(predictions),
        "today_count": sum(1 for p in predictions if p["day_bucket"] == "today"),
        "tomorrow_count": sum(1 for p in predictions if p["day_bucket"] == "tomorrow"),
        "predictions": predictions,
    }


# ------------------------------------------------------------- upcoming ----
def upcoming(hist, min_edge, bankroll, blend=0.0, odds_mode="open", max_odds=None, use_cache=True):
    fixtures = compute_upcoming_data(hist, use_cache=use_cache)
    if not fixtures:
        print("No upcoming fixtures with odds found (international break?).")
        return
    rows = []
    for fx in fixtures:
        p_mod = np.array(fx["model"], float)
        o = np.array(fx["odds_max"] if odds_mode == "max-open" else fx["odds_open"], float)
        mk = np.array(fx["market_max"] if odds_mode == "max-open" else fx["market_open"], float)
        p = (1.0 - blend) * p_mod + blend * mk
        ev = p * o - 1.0
        k = int(ev.argmax())
        flag, stake = "", ""
        if ev[k] > min_edge and (max_odds is None or o[k] <= max_odds):
            flag = f"{'HDA'[k]} @ {o[k]:.2f} (EV {ev[k]:+.0%})"
            kelly = 0.25 * (p[k] * o[k] - 1.0) / (o[k] - 1.0)
            stake = f"{bankroll * min(max(kelly, 0.0), 0.02):.2f}"
        rows.append(
            {
                "date": fx["date"],
                "league": fx["league"],
                "match": f"{fx['home']} v {fx['away']}",
                "model H/D/A": "/".join(f"{x:.0%}" for x in p),
                "market H/D/A": "/".join(f"{x:.0%}" for x in mk),
                "value": flag,
                "stake": stake,
            }
        )
    pd.set_option("display.width", 200, "display.max_colwidth", 40)
    print(f"Upcoming fixtures ({odds_mode} odds, blend={blend:.0%} market, min_edge={min_edge:.0%}):\n")
    print(pd.DataFrame(rows).to_string(index=False))
    print("\nValue flags are model-vs-odds disagreements, not guarantees. Check lineups/injuries first.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("backtest", help="walk-forward backtest vs opening, max, and sharp closing odds")
    b.add_argument("--seasons", type=int, default=6, help="seasons to download (default: 6)")
    b.add_argument("--test", type=int, default=3, help="most recent seasons to test on (default: 3)")
    b.add_argument("--market", choices=["1x2", "ou25", "ah", "all"], default="1x2", help="market to backtest")
    b.add_argument("--no-cache", action="store_true", help="recompute Stage-1 features from scratch")
    b.add_argument("--refresh-xg", action="store_true", help="force re-download of 11footy xG datasets")

    u = sub.add_parser("upcoming", help="value flags for upcoming fixtures")
    u.add_argument("--seasons", type=int, default=6, help="historical seasons to train on (default: 6)")
    u.add_argument("--min-edge", type=float, default=0.05, help="minimum EV edge to flag (default: 0.05)")
    u.add_argument("--bankroll", type=float, default=1000, help="bankroll for Kelly stake sizing")
    u.add_argument("--blend", type=float, default=0.0, help="market blend weight 0..1 (e.g. 0.5 = 50/50)")
    u.add_argument("--odds", choices=["open", "max-open"], default="open", help="odds set to evaluate")
    u.add_argument("--max-odds", type=float, default=None, help="optional cap on decimal odds for flagged bets")
    u.add_argument("--no-cache", action="store_true", help="recompute Stage-1 cache from scratch")
    u.add_argument("--refresh-xg", action="store_true", help="force re-download of 11footy xG datasets")

    a = ap.parse_args()
    hist = load_history(a.seasons, refresh_xg=a.refresh_xg)
    if a.cmd == "backtest":
        backtest(hist, test_seasons=a.test, use_cache=not a.no_cache, market=a.market)
    else:
        upcoming(
            hist,
            min_edge=a.min_edge,
            bankroll=a.bankroll,
            blend=a.blend,
            odds_mode=a.odds,
            max_odds=a.max_odds,
            use_cache=not a.no_cache,
        )


if __name__ == "__main__":
    main()
