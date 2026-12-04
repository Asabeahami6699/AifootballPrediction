"""
tracker.py - Automated Prediction Ledger, ✓ WON / ✕ LOST Result Settlement,
Post-Mortem Loss Analyzer ("Why It Lost"), and Continuous Improvement Engine.

Tracks every live prediction before kick-off in data/prediction_history.json,
auto-settles finished matches via ESPN Scoreboard + football-data.co.uk results,
and diagnoses every lost prediction using actual post-match stats (shots, SOT,
xG, red cards, pre-match form, H2H, and market consensus).
"""
from concurrent.futures import ThreadPoolExecutor
import datetime as dt
import json
from pathlib import Path

import numpy as np
import pandas as pd
import requests

import db
import edge
import match_intel
import xg_data

LEDGER_FILE = edge.CACHE / "prediction_history.json"
AUDIT_CACHE_FILE = edge.CACHE / "recent_audit_cache.json"


# ------------------------------------------------------------ ledger I/O ----
def _load_ledger():
    return db.load_ledger(LEDGER_FILE)


def _save_ledger(data):
    db.save_ledger(LEDGER_FILE, data)


def _pred_key(p):
    return f"{p['date']}|{p['league']}|{p['home']}|{p['away']}"


def _is_kickoff_passed(kickoff_utc, buffer_min=0):
    try:
        ko = dt.datetime.strptime(kickoff_utc[:16], "%Y-%m-%d %H:%M")
        return dt.datetime.utcnow() >= (ko + dt.timedelta(minutes=buffer_min))
    except Exception:
        return False


def record_predictions(pred_pack):
    """
    Snapshot every upcoming prediction into data/prediction_history.json.
    Updates pre-kickoff snapshots with latest lineups/odds, and permanently locks
    the prediction once kick-off has passed (zero hindsight bias).
    """
    if not pred_pack or not pred_pack.get("predictions"):
        return 0
    ledger = _load_ledger()
    recs = ledger["records"]
    now_s = dt.datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC")
    touched = 0

    for p in pred_pack["predictions"]:
        key = _pred_key(p)
        existing = recs.get(key)
        # Never overwrite an already settled or post-kickoff locked prediction
        if existing and (existing.get("status") in ("won", "lost") or _is_kickoff_passed(existing.get("kickoff_utc", ""), 0)):
            continue

        recs[key] = {
            "key": key,
            "source": "live",
            "date": p["date"],
            "kickoff_utc": p.get("kickoff_utc", f"{p['date']} 15:00"),
            "league": p["league"],
            "league_name": p["league_name"],
            "home": p["home"],
            "away": p["away"],
            "primary_pick": p["primary_pick"],
            "primary_code": p["primary_code"],
            "primary_prob": p["primary_prob"],
            "goals_pick": p["goals_pick"],
            "goals_prob": p["goals_prob"],
            "confidence": p["confidence"],
            "rank": p.get("rank", 99),
            "rank_score": p.get("rank_score", 50),
            "probs_1x2": p["probs_1x2"],
            "probs_model_only": p.get("probs_model_only", p["probs_1x2"]),
            "exp_goals_adj": p["exp_goals_adj"],
            "odds_1x2": p.get("odds_1x2"),
            "form_h": p.get("form_h"),
            "form_a": p.get("form_a"),
            "h2h": p.get("h2h"),
            "adjustments": p.get("adjustments"),
            "recorded_at": existing["recorded_at"] if existing else now_s,
            "updated_at": now_s,
            "status": "pending",
            "actual_score": None,
            "goals_status": None,
            "match_stats": None,
            "post_mortem": None,
        }
        touched += 1

    if touched:
        _save_ledger(ledger)
    return touched


# ----------------------------------------------------------- grading logic --
def _grade_primary(code, hg, ag):
    tot = hg + ag
    if code == "H":
        return hg > ag
    if code == "A":
        return ag > hg
    if code == "D":
        return hg == ag
    if code == "1X":
        return hg >= ag
    if code == "X2":
        return ag >= hg
    if code == "O1.5":
        return tot >= 2
    if code == "O2.5":
        return tot >= 3
    if code == "U2.5":
        return tot <= 2
    if code == "U3.5":
        return tot <= 3
    if code == "BTTS":
        return hg >= 1 and ag >= 1
    return False


def _grade_goals(goals_pick, hg, ag):
    tot = hg + ag
    gp = str(goals_pick or "").lower()
    if "over 2.5" in gp:
        return tot >= 3
    if "under 2.5" in gp:
        return tot <= 2
    if "both teams" in gp or "btts" in gp:
        return hg >= 1 and ag >= 1
    return None


def diagnose_loss(rec, stats):
    """
    Structured Post-Mortem Loss Analyzer ("Why It Lost" + "How to Improve").
    Uses actual post-match stats (score, shots, SOT, xG, red cards) + pre-match
    probabilities, market odds, recent form, and H2H.
    """
    hg = int(stats["hg"])
    ag = int(stats["ag"])
    home = rec["home"]
    away = rec["away"]
    code = rec["primary_code"]
    prob = float(rec["primary_prob"])
    is_goals_pick = code in ("O1.5", "O2.5", "U2.5", "U3.5", "BTTS")
    if is_goals_pick:
        tot = hg + ag
        xgh, xga = stats.get("xgh"), stats.get("xga")
        tot_xg = (xgh + xga) if (xgh is not None and xga is not None) else None
        if code in ("O1.5", "O2.5", "BTTS") and tot_xg is not None and tot_xg >= (1.9 if code == "O1.5" else 2.5):
            return {
                "primary_cause": "Finishing Variance",
                "tags": ["Finishing Variance"],
                "reasons": [f"Combined xG was {tot_xg:.2f} despite only {tot} actual goal(s) ({hg}-{ag}) — wasteful finishing / goalkeeper heroics."],
                "tips": ["Underlying chance creation matched the goals call — variance loss, keep process steady."],
            }
        if code in ("U2.5", "U3.5") and tot_xg is not None and tot_xg <= (2.3 if code == "U2.5" else 3.0):
            return {
                "primary_cause": "Clinical Outlier",
                "tags": ["Finishing Variance"],
                "reasons": [f"Match produced {tot} goals ({hg}-{ag}) from only {tot_xg:.2f} total xG — low-probability clinical finishing."],
                "tips": ["Low-xG match exploded via clinical finishing — variance event."],
            }
        return {
            "primary_cause": "Tempo Mismatch",
            "tags": ["Tempo Mismatch"],
            "reasons": [f"Final score {hg}-{ag} ({tot} goals) went against safeguarded {rec.get('primary_pick', code)} ({prob*100:.0f}%)."],
            "tips": ["Check recent scoring tempo & weather/motivation when backing totals safeguards."],
        }
    picked_home = code in ("H", "1X")
    picked_team = home if picked_home else away
    opp_team = away if picked_home else home

    tags = []
    reasons = []
    tips = []

    # 1) Red Card Shock
    hr = stats.get("hr")
    ar = stats.get("ar")
    if hr is not None and ar is not None:
        picked_rc = int(hr if picked_home else ar)
        opp_rc = int(ar if picked_home else hr)
        if picked_rc > opp_rc:
            tags.append("Red Card Shock")
            reasons.append(f"{picked_team} received {picked_rc} red card(s), flipping the game state.")
            tips.append("Uncontrollable in-game shock — keep model unchanged; rely on bankroll sizing.")

    # 2) Finishing Variance / Statistical Dominance (Bad Luck)
    hs, as_ = stats.get("hs"), stats.get("as")
    hst, ast = stats.get("hst"), stats.get("ast")
    xgh, xga = stats.get("xgh"), stats.get("xga")
    xg_dom = False
    if xgh is not None and xga is not None:
        xg_diff = (xgh - xga) if picked_home else (xga - xgh)
        if xg_diff >= 0.45:
            xg_dom = True
            tags.append("Finishing Variance")
            reasons.append(
                f"{picked_team} won the xG battle ({xgh:.2f}–{xga:.2f}) despite the {hg}-{ag} scoreline (poor finishing / keeper heroics)."
            )
            tips.append("Underlying xG process was right — variance loss, not a rating flaw.")
    if not xg_dom and hs is not None and as_ is not None:
        sh_diff = (hs - as_) if picked_home else (as_ - hs)
        sot_diff = ((hst - ast) if picked_home else (ast - hst)) if (hst is not None and ast is not None) else 0
        if sh_diff >= 5 or sot_diff >= 2:
            tags.append("Finishing Variance")
            sot_txt = f", {int(hst)}-{int(ast)} on target" if (hst is not None and ast is not None) else ""
            reasons.append(
                f"{picked_team} out-shot {opp_team} ({int(hs)}-{int(as_)} shots{sot_txt}) but failed to convert in a {hg}-{ag} result."
            )
            tips.append("Process dominated the match — do not over-penalize team ratings for finishing variance.")

    # 3) Draw Trap (backed straight win on a medium-confidence game that drew)
    if hg == ag and code in ("H", "A"):
        tags.append("Draw Trap")
        dc_lbl = "1X" if code == "H" else "X2"
        reasons.append(
            f"Finished {hg}-{ag} draw on a {prob*100:.0f}% straight-win pick — Double Chance ({dc_lbl}) or DNB would have protected the pick."
        )
        if prob < 0.58:
            tips.append("Raise straight-win cutoff or prefer Double Chance (1X/X2) when win probability is under 58%.")
        else:
            tips.append("Stalemate upset against a strong favorite — consider Asian Handicap -0.25/-0.5 or Best-5 shortlist.")

    # 4) Model vs. Market Overconfidence
    p_mod = rec.get("probs_model_only")
    odds = rec.get("odds_1x2")
    if p_mod and odds and code in ("H", "A"):
        idx = 0 if code == "H" else 2
        inv = [1.0 / max(float(o), 1.01) for o in odds]
        s_inv = sum(inv)
        p_mkt = inv[idx] / s_inv if s_inv > 0 else 0.0
        gap = float(p_mod[idx]) - p_mkt
        if gap >= 0.06:
            tags.append("Model Overconfidence")
            reasons.append(
                f"Pure model rated {picked_team} at {p_mod[idx]*100:.0f}% vs market {p_mkt*100:.0f}% ({gap*100:+.0f}% bullish gap) — market priced hidden risk better."
            )
            tips.append("Respect sharp market disagreement when model exceeds odds by >6% (check team news/motivation).")

    # 5) Recent Form Momentum Miss
    fh = rec.get("form_h") or {}
    fa = rec.get("form_a") or {}
    if fh.get("n") and fa.get("n"):
        picked_ppg = float(fh["ppg"] if picked_home else fa["ppg"])
        opp_ppg = float(fa["ppg"] if picked_home else fh["ppg"])
        if opp_ppg - picked_ppg >= 0.40:
            tags.append("Form Momentum Miss")
            reasons.append(
                f"{opp_team} entered in hotter recent form ({opp_ppg:.2f} PPG vs {picked_team}'s {picked_ppg:.2f} PPG over last 5)."
            )
            tips.append("Increase caution when backing a favorite whose last-5 PPG trails an in-form opponent.")

    # 6) H2H Bogey Team
    h2h = rec.get("h2h") or {}
    if h2h.get("n", 0) >= 3:
        pw = int(h2h["home_wins"] if picked_home else h2h["away_wins"])
        ow = int(h2h["away_wins"] if picked_home else h2h["home_wins"])
        if ow > pw:
            tags.append("H2H Bogey Team")
            reasons.append(
                f"Historical matchup warning: {opp_team} led the H2H ({ow}W-{h2h['draws']}D-{pw}L in last {h2h['n']} meetings)."
            )
            tips.append("Flag fixtures where the opponent holds a winning H2H record as elevated-risk.")

    # 7) Heavy Favorite Upset / Toss-Up Variance fallback
    if not tags:
        if prob >= 0.65:
            tags.append("Heavy Favorite Upset")
            reasons.append(
                f"Genuine football upset: {picked_team} ({prob*100:.0f}% favorite) dropped points in a {hg}-{ag} result."
            )
            tips.append("Even 75% favorites lose ~1 in 4 matches — diversify across Best 5/10 instead of single all-ins.")
        elif prob < 0.50:
            tags.append("Toss-Up Variance")
            reasons.append(
                f"Low-conviction match ({prob*100:.0f}% pick) broke {opp_team}'s way ({hg}-{ag})."
            )
            tips.append("Filter to Best 2 / Best 5 / Best 10 high-conviction shortlist to avoid low-margin toss-ups.")
        else:
            tags.append("Tactical / Matchday Underperformance")
            reasons.append(
                f"{picked_team} ({prob*100:.0f}% pick) underperformed pre-match xG expectations ({rec['exp_goals_adj'][0]:.2f}–{rec['exp_goals_adj'][1]:.2f}) in a {hg}-{ag} result."
            )
            tips.append("Verify starting XI & late lineup rotation ~60 min before kick-off on future matchdays.")

    # Categorize whether this loss is mostly uncontrollable variance or an actionable model/filter insight
    variance_only = all(t in ("Red Card Shock", "Finishing Variance", "Heavy Favorite Upset") for t in tags)
    return {
        "tags": tags[:3],
        "category": "Variance / Unlucky" if variance_only else "Actionable Insight",
        "summary": " ".join(reasons[:2]),
        "improvement_tip": tips[0] if tips else "Review lineups & shortlist conviction threshold.",
    }


# ------------------------------------------------------- ESPN auto-settler --
def _fetch_espn_day_results(league_code, date_str):
    slug = match_intel.ESPN_LEAGUE_SLUGS.get(league_code)
    if not slug:
        return []
    ymd = date_str.replace("-", "")
    url = f"https://site.api.espn.com/apis/site/v2/sports/soccer/{slug}/scoreboard?dates={ymd}"
    try:
        r = requests.get(url, headers=match_intel.HEADERS, timeout=12)
        if r.status_code != 200:
            return []
        data = r.json()
    except Exception:
        return []

    out = []
    for ev in data.get("events") or []:
        comp = (ev.get("competitions") or [{}])[0]
        st = (comp.get("status") or {}).get("type") or {}
        if not st.get("completed"):
            continue
        comps = comp.get("competitors") or []
        hc = next((c for c in comps if c.get("homeAway") == "home"), None)
        ac = next((c for c in comps if c.get("homeAway") == "away"), None)
        if not hc or not ac:
            continue
        try:
            hg = int(hc.get("score"))
            ag = int(ac.get("score"))
        except Exception:
            continue

        def _stat(c, names):
            for s in c.get("statistics") or []:
                nm = str(s.get("name") or "").lower()
                if nm in names:
                    try:
                        return float(s.get("displayValue"))
                    except Exception:
                        pass
            return None

        # Count red cards from match details if present
        hr = ar = 0
        h_tid = str((hc.get("team") or {}).get("id", ""))
        a_tid = str((ac.get("team") or {}).get("id", ""))
        for det in comp.get("details") or []:
            if det.get("redCard"):
                tid = str((det.get("team") or {}).get("id", ""))
                if tid == h_tid:
                    hr += 1
                elif tid == a_tid:
                    ar += 1

        out.append({
            "home": (hc.get("team") or {}).get("displayName", ""),
            "away": (ac.get("team") or {}).get("displayName", ""),
            "hg": hg,
            "ag": ag,
            "hs": _stat(hc, {"totalshots", "shots"}),
            "as": _stat(ac, {"totalshots", "shots"}),
            "hst": _stat(hc, {"shotsontarget"}),
            "ast": _stat(ac, {"shotsontarget"}),
            "hr": hr,
            "ar": ar,
            "xgh": None,
            "xga": None,
        })
    return out


def settle_predictions(hist):
    """
    Auto-settle all pending locked predictions whose match has finished,
    checking both ESPN completed scoreboards and football-data.co.uk history.
    """
    ledger = _load_ledger()
    recs = ledger["records"]
    pending = [
        r for r in recs.values()
        if r.get("status") == "pending" and _is_kickoff_passed(r.get("kickoff_utc", ""), buffer_min=110)
    ]
    if not pending:
        return 0

    # Collect unique (league, date) pairs to check on ESPN
    pairs = sorted({(r["league"], r["date"]) for r in pending})
    espn_map = {}
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(_fetch_espn_day_results, lg, d): (lg, d) for lg, d in pairs}
        for f, key in futs.items():
            try:
                espn_map[key] = f.result()
            except Exception:
                espn_map[key] = []

    settled_now = 0
    for r in pending:
        stats = None
        # 1) Try football-data.co.uk hist first (richest shots/xG/red cards)
        lg_sub = hist[(hist.league == r["league"]) & (hist.HomeTeam == r["home"]) & (hist.AwayTeam == r["away"])]
        if len(lg_sub):
            tgt_dt = pd.Timestamp(r["date"])
            dd = (lg_sub["Date"] - tgt_dt).abs().dt.days
            near = lg_sub[dd <= 2]
            if len(near):
                row = near.iloc[0]
                stats = {
                    "hg": int(row.FTHG), "ag": int(row.FTAG),
                    "hs": None if pd.isna(getattr(row, "HS", np.nan)) else float(row.HS),
                    "as": None if pd.isna(getattr(row, "AS", np.nan)) else float(row.AS),
                    "hst": None if pd.isna(getattr(row, "HST", np.nan)) else float(row.HST),
                    "ast": None if pd.isna(getattr(row, "AST", np.nan)) else float(row.AST),
                    "hr": None if pd.isna(getattr(row, "HR", np.nan)) else int(row.HR),
                    "ar": None if pd.isna(getattr(row, "AR", np.nan)) else int(row.AR),
                    "xgh": None if pd.isna(getattr(row, "xgH", np.nan)) else float(row.xgH),
                    "xga": None if pd.isna(getattr(row, "xgA", np.nan)) else float(row.xgA),
                }

        # 2) Fallback to ESPN live completed scoreboard (settles within minutes of FT!)
        if stats is None:
            cands = espn_map.get((r["league"], r["date"])) or []
            best_c, best_sim = None, 0.0
            for c in cands:
                sim = 0.5 * (xg_data._name_sim(r["home"], c["home"]) + xg_data._name_sim(r["away"], c["away"]))
                if sim > best_sim:
                    best_sim, best_c = sim, c
            if best_c is not None and best_sim >= 0.45:
                stats = best_c

        if stats is None:
            continue

        hg, ag = stats["hg"], stats["ag"]
        won = _grade_primary(r["primary_code"], hg, ag)
        g_won = _grade_goals(r.get("goals_pick"), hg, ag)
        r["status"] = "won" if won else "lost"
        r["actual_score"] = f"{hg}-{ag}"
        r["goals_status"] = ("won" if g_won else "lost") if g_won is not None else None
        r["match_stats"] = stats
        r["post_mortem"] = None if won else diagnose_loss(r, stats)
        r["settled_at"] = dt.datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC")
        settled_now += 1

    if settled_now:
        ledger["last_settled"] = dt.datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC")
        _save_ledger(ledger)
    return settled_now


# --------------------------------- zero-lookahead recent completed audit ----
def build_recent_walkforward_audit(hist, limit=80):
    """
    Build a strictly ZERO-LOOKAHEAD audit of the latest completed matches in `hist`
    using our cached walk-forward out-of-sample Stage-1 + Stage-2 predictions,
    strictly pre-match Form & H2H, and full post-mortem loss diagnosis.
    """
    max_date = hist["Date"].max().strftime("%Y-%m-%d")
    cache_sig = f"{edge.MODEL_VERSION}_{max_date}_{limit}"
    seed_audit = Path(__file__).resolve().parent / "seed_cache" / "tracker_audit_seed.json"
    for p, strict_sig in ((AUDIT_CACHE_FILE, True), (seed_audit, False)):
        if p.exists():
            try:
                cached = json.loads(p.read_text(encoding="utf-8"))
                items = cached.get("items")
                sig = str(cached.get("sig") or "")
                if isinstance(items, list) and (
                    (strict_sig and sig == cache_sig)
                    or (not strict_sig and sig.startswith(f"{edge.MODEL_VERSION}_") and len(items) > 0)
                ):
                    return items[:limit]
            except Exception:
                pass

    s1 = edge.build_stage1_dataset(hist, use_cache=True, verbose=False)
    seasons = sorted(s1["season"].unique())
    cur_season = seasons[-1]
    tr = s1[s1["season"] != cur_season]
    cal_1x2 = edge.MultinomialCalibrator().fit(tr)
    cal_ou = edge.BinaryCalibrator(edge.OU_FEATURES, l2=edge.OU_CALIBRATOR_L2).fit(tr, y_col="y_ou")

    # Match the most recent rows of s1 (strictly out-of-sample predictions) back to hist for team names & post-match stats
    recent_s1 = s1.tail(limit + 30).copy()
    p_mod_all = cal_1x2.predict(recent_s1)
    p_ou_all = cal_ou.predict(recent_s1)

    # Index hist by (Date, league, FTHG, FTAG) to recover team names + shots + red cards + xG cleanly
    hist_recent = hist[hist["Date"] >= recent_s1["Date"].min()].copy()
    hist_lookup = {}
    for row in hist_recent.itertuples(index=False):
        k = (row.Date.strftime("%Y-%m-%d"), row.league, int(row.FTHG), int(row.FTAG))
        hist_lookup.setdefault(k, []).append(row)

    used_hist = set()
    items = []
    for idx_i, row_s1 in enumerate(recent_s1.itertuples(index=False)):
        d_str = row_s1.Date.strftime("%Y-%m-%d")
        k = (d_str, row_s1.league, int(row_s1.FTHG), int(row_s1.FTAG))
        cands = hist_lookup.get(k) or []
        hrow = None
        for ci, c in enumerate(cands):
            uid = (k, ci)
            if uid not in used_hist:
                used_hist.add(uid)
                hrow = c
                break
        if hrow is None:
            continue

        home, away, code = hrow.HomeTeam, hrow.AwayTeam, row_s1.league
        p_mod = p_mod_all[idx_i]
        p_ou = p_ou_all[idx_i]

        has_odds = not (pd.isna(row_s1.openH) or pd.isna(row_s1.openD) or pd.isna(row_s1.openA))
        if has_odds:
            odds_1x2 = [round(float(row_s1.openH), 2), round(float(row_s1.openD), 2), round(float(row_s1.openA), 2)]
            mk = edge.market_probs(np.array([odds_1x2]))[0]
            p_final = 0.30 * p_mod + 0.70 * mk
        else:
            odds_1x2 = None
            p_final = p_mod

        pH, pD, pA = float(p_final[0]), float(p_final[1]), float(p_final[2])
        if pH >= pA and (pH >= 0.48 or (pH - max(pD, pA)) >= 0.12):
            pick, pcode, pprob = f"{home} Win", "H", pH
        elif pA > pH and (pA >= 0.48 or (pA - max(pD, pH)) >= 0.12):
            pick, pcode, pprob = f"{away} Win", "A", pA
        elif pH >= pA:
            pick, pcode, pprob = f"{home} or Draw (1X)", "1X", pH + pD
        else:
            pick, pcode, pprob = f"{away} or Draw (X2)", "X2", pA + pD

        p_ov = float(p_ou[0])
        g_pick = "Over 2.5 Goals" if p_ov >= 0.50 else "Under 2.5 Goals"
        g_prob = p_ov if p_ov >= 0.50 else (1.0 - p_ov)

        is_dc = pcode in ("1X", "X2")
        if (not is_dc and pprob >= 0.60) or (is_dc and pprob >= 0.78):
            conf = "HIGH"
        elif (not is_dc and pprob >= 0.48) or (is_dc and pprob >= 0.70):
            conf = "MEDIUM"
        else:
            conf = "TOSS-UP"

        base_sc = (45.0 + (pprob - 0.65) * 145.0) if is_dc else (52.0 + (pprob - 0.45) * 125.0)
        if has_odds:
            base_sc += 5.0 if int(np.argmax(p_mod)) == int(np.argmax(mk)) else -4.0
        rscore = int(round(float(np.clip(base_sc, 15.0, 99.0))))

        # Strictly pre-match form & H2H (as_of = match Date)
        fh = edge.compute_recent_form_stats(hist, code, home, venue="H", as_of=row_s1.Date, n=5)
        fa = edge.compute_recent_form_stats(hist, code, away, venue="A", as_of=row_s1.Date, n=5)
        h2h = edge.compute_h2h_stats(hist, home, away, as_of=row_s1.Date, max_games=10)

        stats = {
            "hg": int(hrow.FTHG), "ag": int(hrow.FTAG),
            "hs": None if pd.isna(getattr(hrow, "HS", np.nan)) else float(hrow.HS),
            "as": None if pd.isna(getattr(hrow, "AS", np.nan)) else float(hrow.AS),
            "hst": None if pd.isna(getattr(hrow, "HST", np.nan)) else float(hrow.HST),
            "ast": None if pd.isna(getattr(hrow, "AST", np.nan)) else float(hrow.AST),
            "hr": None if pd.isna(getattr(hrow, "HR", np.nan)) else int(hrow.HR),
            "ar": None if pd.isna(getattr(hrow, "AR", np.nan)) else int(hrow.AR),
            "xgh": None if pd.isna(getattr(hrow, "xgH", np.nan)) else float(hrow.xgH),
            "xga": None if pd.isna(getattr(hrow, "xgA", np.nan)) else float(hrow.xgA),
        }

        rec = {
            "key": f"audit|{d_str}|{code}|{home}|{away}",
            "source": "audit",
            "date": d_str,
            "kickoff_utc": f"{d_str} FT",
            "league": code,
            "league_name": edge.LEAGUES.get(code, code),
            "home": home,
            "away": away,
            "primary_pick": pick,
            "primary_code": pcode,
            "primary_prob": round(pprob, 4),
            "goals_pick": g_pick,
            "goals_prob": round(g_prob, 4),
            "confidence": conf,
            "rank_score": rscore,
            "probs_1x2": [round(pH, 4), round(pD, 4), round(pA, 4)],
            "probs_model_only": [round(float(x), 4) for x in p_mod],
            "exp_goals_adj": [round(float(np.exp(row_s1.b_lH)) * 2.0, 2), round(float(np.exp(row_s1.b_lA)) * 2.0, 2)],
            "odds_1x2": odds_1x2,
            "form_h": fh,
            "form_a": fa,
            "h2h": h2h,
        }
        won = _grade_primary(pcode, stats["hg"], stats["ag"])
        g_won = _grade_goals(g_pick, stats["hg"], stats["ag"])
        rec["status"] = "won" if won else "lost"
        rec["actual_score"] = f"{stats['hg']}-{stats['ag']}"
        rec["goals_status"] = ("won" if g_won else "lost") if g_won is not None else None
        rec["match_stats"] = stats
        rec["post_mortem"] = None if won else diagnose_loss(rec, stats)
        items.append(rec)

    items = items[-limit:]
    # Assign shortlist rank within this completed batch by conviction score
    ranked = sorted(items, key=lambda x: (x["rank_score"], x["primary_prob"]), reverse=True)
    for i, it in enumerate(ranked, 1):
        it["rank"] = i
    # Return newest-first for easy inspection
    items.sort(key=lambda x: (x["date"], x["rank_score"]), reverse=True)

    try:
        AUDIT_CACHE_FILE.write_text(json.dumps({"sig": cache_sig, "items": items}), encoding="utf-8")
    except Exception:
        pass
    return items


# ----------------------------------------- aggregated analytics & learning --
def _summarize_set(records):
    settled = [r for r in records if r.get("status") in ("won", "lost")]
    n = len(settled)
    won = sum(1 for r in settled if r["status"] == "won")
    lost = n - won
    win_rate = won / n if n else 0.0
    avg_pred = float(np.mean([r["primary_prob"] for r in settled])) if n else 0.0

    # Shortlist tier hit rates (sorted by conviction score)
    by_conv = sorted(settled, key=lambda r: (r.get("rank_score", 0), r.get("primary_prob", 0)), reverse=True)
    tiers = []
    for k in (2, 5, 10, 15, 20):
        sub = by_conv[:k]
        if sub:
            w_k = sum(1 for r in sub if r["status"] == "won")
            tiers.append({
                "tier": f"Best {k}",
                "n": len(sub),
                "won": w_k,
                "lost": len(sub) - w_k,
                "win_rate": round(w_k / len(sub), 4),
                "avg_pred": round(float(np.mean([r["primary_prob"] for r in sub])), 4),
            })

    # Totals accuracy
    g_set = [r for r in settled if r.get("goals_status") in ("won", "lost")]
    g_won = sum(1 for r in g_set if r["goals_status"] == "won")
    goals_wr = g_won / len(g_set) if g_set else 0.0

    # Loss Cause Breakdown
    losses = [r for r in settled if r["status"] == "lost"]
    tag_counts = {}
    var_losses = 0
    act_losses = 0
    for r in losses:
        pm = r.get("post_mortem") or {}
        if pm.get("category") == "Variance / Unlucky":
            var_losses += 1
        else:
            act_losses += 1
        for t in pm.get("tags") or ["Unclassified"]:
            tag_counts[t] = tag_counts.get(t, 0) + 1

    loss_breakdown = [
        {"cause": k, "count": v, "pct": round(v / max(len(losses), 1), 4)}
        for k, v in sorted(tag_counts.items(), key=lambda kv: kv[1], reverse=True)
    ]

    # Auto-generated prioritized Improvement Recommendations
    improvements = []
    if n >= 10:
        cal_diff = win_rate - avg_pred
        if cal_diff < -0.05:
            improvements.append({
                "priority": "HIGH",
                "title": "Calibration Running Slightly Hot",
                "detail": f"Actual win rate ({win_rate*100:.1f}%) trails avg predicted probability ({avg_pred*100:.1f}%) by {abs(cal_diff)*100:.1f}%. Tighten shortlist to Best 5/10 or increase market weight to 75%.",
            })
        else:
            improvements.append({
                "priority": "GOOD",
                "title": "Healthy Probability Calibration",
                "detail": f"Actual win rate ({win_rate*100:.1f}%) tracks avg predicted probability ({avg_pred*100:.1f}%) closely ({cal_diff*100:+.1f}% delta).",
            })

    for row in loss_breakdown[:3]:
        c = row["cause"]
        pct = row["pct"] * 100
        if c == "Draw Trap" and row["count"] >= 2:
            improvements.append({
                "priority": "ACTION",
                "title": f"Reduce Draw Traps ({row['count']} losses · {pct:.0f}%)",
                "detail": "Several straight-win picks ended in draws. On 48–57% favorites, prefer Double Chance (1X/X2) or Asian Handicap -0.25 to protect against stalemates.",
            })
        elif c == "Finishing Variance" and row["count"] >= 2:
            improvements.append({
                "priority": "INFO",
                "title": f"Variance Losses Where Process Won ({row['count']} losses · {pct:.0f}%)",
                "detail": "Your backed teams dominated shots/xG yet didn't win. Do NOT reactively tweak ratings for bad finishing luck — this is normal football variance.",
            })
        elif c == "Form Momentum Miss" and row["count"] >= 2:
            improvements.append({
                "priority": "ACTION",
                "title": f"Hot Underdog Momentum ({row['count']} losses · {pct:.0f}%)",
                "detail": "Opponents with stronger last-5 PPG upset our picks. Now explicitly factored via our new Recent 5-Match Form adjustment — keep monitoring form edge before backing.",
            })
        elif c == "H2H Bogey Team" and row["count"] >= 2:
            improvements.append({
                "priority": "ACTION",
                "title": f"H2H Bogey Matchups ({row['count']} losses · {pct:.0f}%)",
                "detail": "Losses occurred against opponents holding a winning H2H record. Our new Bayesian H2H factor now dampens xG in bogey matchups automatically.",
            })
        elif c == "Model Overconfidence" and row["count"] >= 2:
            improvements.append({
                "priority": "ACTION",
                "title": f"Model vs. Market Disagreement ({row['count']} losses · {pct:.0f}%)",
                "detail": "When pure model exceeded market probability by >6%, the market was often pricing hidden news. Always open Full Brief & XI ~60 min pre-kickoff on big gaps.",
            })
        elif c == "Red Card Shock" and row["count"] >= 1:
            improvements.append({
                "priority": "INFO",
                "title": f"Red Card Shocks ({row['count']} losses · {pct:.0f}%)",
                "detail": "Sending-offs flipped otherwise sound picks. Unpredictable game-state events — protected only by disciplined Kelly unit sizing.",
            })

    # Per-league breakdown
    lg_map = {}
    for r in settled:
        lg = r["league"]
        g = lg_map.setdefault(lg, {"league": lg, "name": r["league_name"], "won": 0, "lost": 0})
        if r["status"] == "won":
            g["won"] += 1
        else:
            g["lost"] += 1
    per_league = []
    for g in lg_map.values():
        tot = g["won"] + g["lost"]
        g["n"] = tot
        g["win_rate"] = round(g["won"] / tot, 4) if tot else 0.0
        per_league.append(g)
    per_league.sort(key=lambda x: (-x["n"], -x["win_rate"]))

    return {
        "n": n,
        "won": won,
        "lost": lost,
        "win_rate": round(win_rate, 4),
        "avg_pred": round(avg_pred, 4),
        "goals_n": len(g_set),
        "goals_won": g_won,
        "goals_win_rate": round(goals_wr, 4),
        "variance_losses": var_losses,
        "actionable_losses": act_losses,
        "tiers": tiers,
        "loss_breakdown": loss_breakdown,
        "improvements": improvements,
        "per_league": per_league,
    }


def get_tracker_report(hist, pred_pack=None):
    """Full payload for the Prediction Results & Loss Learning tab."""
    if pred_pack:
        record_predictions(pred_pack)
    newly_settled = settle_predictions(hist)

    ledger = _load_ledger()
    all_live = list(ledger["records"].values())
    live_settled = sorted(
        [r for r in all_live if r.get("status") in ("won", "lost")],
        key=lambda r: (r["date"], r.get("rank_score", 0)),
        reverse=True,
    )
    live_pending = sorted(
        [r for r in all_live if r.get("status") == "pending"],
        key=lambda r: (r["date"], -r.get("rank_score", 0)),
    )

    audit_items = build_recent_walkforward_audit(hist, limit=80)

    return {
        "updated_at": dt.datetime.now().strftime("%Y-%m-%d %H:%M"),
        "newly_settled": newly_settled,
        "live_summary": _summarize_set(live_settled),
        "audit_summary": _summarize_set(audit_items),
        "live_settled": live_settled,
        "live_pending": live_pending,
        "audit_items": audit_items,
    }
