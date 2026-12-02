"""
match_intel.py - Live match intelligence (injuries, suspensions, predicted/confirmed
lineups, recent form, H2H, and Google News injury/preview headlines) for upcoming
top-5 European league fixtures.

Data sources (free, no API key required):
  - FotMob public league & matchDetails JSON endpoints
  - Google News RSS search feeds
"""
import datetime as dt
import json
import os
from pathlib import Path
import re
import time
from urllib.parse import quote_plus
import xml.etree.ElementTree as ET

import requests

import xg_data

CACHE = Path(os.environ.get("EDGE_DATA", "data")) / "intel"
CACHE.mkdir(parents=True, exist_ok=True)

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    )
}

FOTMOB_LEAGUE_IDS = {
    "E0": 47,
    "SP1": 87,
    "D1": 54,
    "I1": 55,
    "F1": 53,
    "N1": 57,
    "P1": 61,
    "B1": 40,
    "T1": 71,
    "SC0": 64,
    "G1": 135,
    "AUT": 38,
    "DNK": 46,
    "SWZ": 69,
    "SWE": 67,
    "NOR": 59,
    "POL": 196,
    "ROU": 189,
    "FIN": 51,
    "IRL": 126,
    "RUS": 63,
    "E1": 48,
    "D2": 146,
    "SP2": 140,
    "I2": 86,
    "F2": 110,
    "SC1": 113,
}

ESPN_LEAGUE_SLUGS = {
    "E0": "eng.1",
    "SP1": "esp.1",
    "D1": "ger.1",
    "I1": "ita.1",
    "F1": "fra.1",
    "N1": "ned.1",
    "P1": "por.1",
    "B1": "bel.1",
    "T1": "tur.1",
    "SC0": "sco.1",
    "G1": "gre.1",
    "AUT": "aut.1",
    "DNK": "den.1",
    "SWZ": "sui.1",
    "SWE": "swe.1",
    "NOR": "nor.1",
    "ROU": "rou.1",
    "FIN": "fin.1",
    "IRL": "irl.1",
    "RUS": "rus.1",
    "E1": "eng.2",
    "D2": "ger.2",
    "SP2": "esp.2",
    "I2": "ita.2",
    "F2": "fra.2",
    "SC1": "sco.2",
}

LEAGUE_NAMES = {
    "E0": "Premier League",
    "SP1": "La Liga",
    "D1": "Bundesliga",
    "I1": "Serie A",
    "F1": "Ligue 1",
    "N1": "Eredivisie",
    "P1": "Liga Portugal",
    "B1": "Belgian Pro League",
    "T1": "Süper Lig",
    "SC0": "Scottish Premiership",
    "G1": "Greek Super League",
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
    "E1": "Championship",
    "D2": "2. Bundesliga",
    "SP2": "La Liga 2",
    "I2": "Serie B",
    "F2": "Ligue 2",
    "SC1": "Scottish Championship",
}


def _fetch_json_cached(url, cache_name, max_age_s=7200):
    path = CACHE / cache_name
    if path.exists() and (time.time() - path.stat().st_mtime) < max_age_s:
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            pass
    r = requests.get(url, headers=HEADERS, timeout=6)
    r.raise_for_status()
    data = r.json()
    try:
        path.write_text(json.dumps(data), encoding="utf-8")
    except Exception:
        pass
    return data


def _find_fotmob_match(league_code, match_date_str, home, away):
    """Locate the matching FotMob fixture ID by date proximity and team-name similarity."""
    lid = FOTMOB_LEAGUE_IDS.get(league_code)
    if not lid:
        return None
    try:
        data = _fetch_json_cached(
            f"https://www.fotmob.com/api/data/leagues?id={lid}",
            f"fotmob_league_{league_code}.json",
            max_age_s=7200,
        )
    except Exception:
        return None

    target_date = None
    try:
        target_date = dt.date.fromisoformat(match_date_str[:10])
    except Exception:
        pass

    matches = data.get("fixtures", {}).get("allMatches", [])
    best_id, best_score = None, -1.0
    for m in matches:
        mh = m.get("home", {}).get("name", "")
        ma = m.get("away", {}).get("name", "")
        sh = xg_data._name_sim(home, mh)
        sa = xg_data._name_sim(away, ma)
        if sh < 0.35 or sa < 0.35:
            continue
        score = sh + sa
        if target_date is not None:
            utc = m.get("status", {}).get("utcTime", "")
            try:
                md = dt.date.fromisoformat(utc[:10])
                dd = abs((md - target_date).days)
                if dd <= 3:
                    score += 0.5 - 0.1 * dd
                elif dd > 14:
                    score -= 0.6
            except Exception:
                pass
        if score > best_score:
            best_score = score
            best_id = str(m.get("id"))
    return best_id if best_score >= 1.1 else None


def _parse_team_lineup(team_obj):
    if not isinstance(team_obj, dict):
        return {"name": "", "formation": "", "starters": [], "unavailable": []}

    starters = []
    for p in team_obj.get("starters", []):
        perf = p.get("performance") or {}
        starters.append({
            "name": p.get("name", ""),
            "shirt": p.get("shirtNumber"),
            "pos": p.get("usualPlayingPositionId"),
            "rating": perf.get("seasonRating"),
        })

    unavailable = []
    for p in team_obj.get("unavailable", []):
        unav = p.get("unavailability") or {}
        perf = p.get("performance") or {}
        mv = p.get("marketValue") or 0
        rating = perf.get("seasonRating")
        unavailable.append({
            "name": p.get("name", ""),
            "type": unav.get("type") or "unavailable",
            "expected_return": unav.get("expectedReturn") or "Unknown",
            "rating": round(float(rating), 2) if rating else None,
            "market_value_m": round(float(mv) / 1e6, 1) if mv else 0.0,
            "is_key": (mv >= 15_000_000) or (rating is not None and float(rating) >= 6.9),
        })
    unavailable.sort(key=lambda x: (x["is_key"], x["market_value_m"], x["rating"] or 0), reverse=True)
    return {
        "name": team_obj.get("name", ""),
        "formation": team_obj.get("formation", ""),
        "starters": starters,
        "unavailable": unavailable,
    }


def _fetch_fotmob_details(match_id, force=False):
    if not match_id:
        return None
    try:
        md = _fetch_json_cached(
            f"https://www.fotmob.com/api/data/matchDetails?matchId={match_id}",
            f"fotmob_match_{match_id}.json",
            max_age_s=0 if force else 1800,
        )
    except Exception:
        return None

    content = md.get("content", {})
    lu = content.get("lineup") or {}
    home_lu = _parse_team_lineup(lu.get("homeTeam"))
    away_lu = _parse_team_lineup(lu.get("awayTeam"))

    # Match facts: referee, venue, recent team form
    facts = content.get("matchFacts") or {}
    info = facts.get("infoBox") or {}
    referee = (info.get("Referee") or {}).get("text", "")
    stadium = (info.get("Stadium") or {}).get("name", "")

    # Recent form W/D/L & most recent match date across all competitions (for rest/fatigue)
    tf = facts.get("teamForm") or []
    home_form, away_form = [], []
    home_last_date, away_last_date = None, None
    if isinstance(tf, list) and len(tf) >= 2:
        def _extract_form(entries):
            res_list, dates = [], []
            for x in (entries or [])[:5]:
                if not isinstance(x, dict):
                    continue
                res_list.append(x.get("resultString", ""))
                u = (x.get("date") or {}).get("utcTime") or (x.get("tooltipText") or {}).get("utcTime") or ""
                if len(u) >= 10:
                    dates.append(u[:10])
            return res_list, (max(dates) if dates else None)
        home_form, home_last_date = _extract_form(tf[0])
        away_form, away_last_date = _extract_form(tf[1])

    # H2H summary
    h2h_raw = content.get("h2h") or {}
    h2h_summary = h2h_raw.get("summary") if isinstance(h2h_raw, dict) else None
    h2h = None
    if isinstance(h2h_summary, list) and len(h2h_summary) == 3:
        h2h = {"home_wins": h2h_summary[0], "draws": h2h_summary[1], "away_wins": h2h_summary[2]}

    return {
        "match_id": match_id,
        "finished": bool((md.get("header", {}).get("status") or {}).get("finished", False)),
        "lineup_type": lu.get("lineupType") or "predicted",
        "home": home_lu,
        "away": away_lu,
        "referee": referee,
        "stadium": stadium,
        "home_form": home_form,
        "away_form": away_form,
        "home_last_date": home_last_date,
        "away_last_date": away_last_date,
        "h2h": h2h,
    }


def _fetch_google_news(home, away, league_code, limit=6, force=False):
    """Fetch recent match preview & injury headlines via Google News RSS (cached 30 min)."""
    safe_key = re.sub(r"[^a-z0-9]+", "_", f"{league_code}_{home}_{away}".lower()).strip("_")[:60]
    cache_path = CACHE / f"news_{safe_key}.json"
    if not force and cache_path.exists() and (time.time() - cache_path.stat().st_mtime) < 1800:
        try:
            return json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:
            pass

    lg_name = LEAGUE_NAMES.get(league_code, "football")
    queries = [
        f'"{home}" "{away}" preview OR lineup OR injury',
        f'("{home}" OR "{away}") {lg_name} injury OR lineup OR team news',
    ]
    articles = []
    seen = set()
    for q in queries:
        if len(articles) >= limit:
            break
        url = f"https://news.google.com/rss/search?q={quote_plus(q)}&hl=en-US&gl=US&ceid=US:en"
        try:
            r = requests.get(url, headers=HEADERS, timeout=10)
            if r.status_code != 200:
                continue
            root = ET.fromstring(r.text)
            for item in root.findall(".//item"):
                title = (item.findtext("title") or "").strip()
                link = (item.findtext("link") or "").strip()
                pub = (item.findtext("pubDate") or "").strip()
                source = ""
                src_el = item.find("source")
                if src_el is not None and src_el.text:
                    source = src_el.text.strip()
                    suffix = f" - {source}"
                    if title.endswith(suffix):
                        title = title[:-len(suffix)].strip()
                elif " - " in title:
                    parts = title.rsplit(" - ", 1)
                    title, source = parts[0].strip(), parts[1].strip()
                key = title.lower()[:55]
                if not title or key in seen:
                    continue
                seen.add(key)
                # Simplify pubDate to short readable string
                pub_short = pub[:16] if len(pub) >= 16 else pub
                articles.append({
                    "title": title,
                    "source": source,
                    "published": pub_short,
                    "url": link,
                })
                if len(articles) >= limit:
                    break
        except Exception:
            continue

    try:
        cache_path.write_text(json.dumps(articles), encoding="utf-8")
    except Exception:
        pass
    return articles


def get_match_brief(league_code, match_date_str, home, away, force=False):
    """
    Build a complete pre-match intelligence brief combining FotMob injuries/lineups/form
    and live Google News injury/preview headlines.
    """
    mid = _find_fotmob_match(league_code, match_date_str, home, away)
    fm = _fetch_fotmob_details(mid, force=force)
    news = _fetch_google_news(home, away, league_code, limit=6, force=force)

    flags = []
    if fm:
        lt = str(fm["lineup_type"]).lower()
        if fm.get("finished"):
            flags.append("Match already played on FotMob; showing official starting XI.")
        elif lt in ("confirmed", "standard"):
            flags.append("Starting lineups are confirmed.")
        else:
            flags.append(f"Lineups are currently {lt} (verify 60 min before kickoff).")

        for side_lbl, side_obj in ((home, fm["home"]), (away, fm["away"])):
            unav = side_obj["unavailable"]
            key_out = [p for p in unav if p["is_key"]]
            if key_out:
                names = ", ".join(f"{p['name']} ({p['expected_return']})" for p in key_out[:3])
                mv_sum = sum(p["market_value_m"] for p in key_out)
                flags.append(
                    f"{side_lbl} missing {len(key_out)} key player(s) (~€{mv_sum:.0f}M value): {names}."
                )
            elif len(unav) >= 3:
                flags.append(f"{side_lbl} has {len(unav)} squad players listed unavailable.")
            elif len(unav) == 0:
                flags.append(f"{side_lbl} has no reported injuries/suspensions on FotMob.")
    else:
        flags.append("FotMob lineup/injury feed unavailable for this match; check news headlines below.")

    return {
        "league": league_code,
        "date": match_date_str,
        "home": home,
        "away": away,
        "fotmob": fm,
        "news": news,
        "flags": flags,
        "fetched_at": dt.datetime.now().strftime("%H:%M"),
    }


def _american_to_decimal(val):
    if val is None:
        return None
    s = str(val).strip().upper()
    if s in ("EVEN", "EV", "PK"):
        return 2.0
    try:
        n = float(s)
    except Exception:
        return None
    if n >= 100:
        return round(1.0 + n / 100.0, 2)
    if n <= -100:
        return round(1.0 + 100.0 / abs(n), 2)
    return None


def _parse_espn_odds(comp):
    """Extract live DraftKings 1X2, O/U 2.5, and Spread odds from an ESPN competition dict."""
    odds_list = comp.get("odds") or []
    if not odds_list:
        return None
    o0 = odds_list[0] or {}
    out = {}

    ml = o0.get("moneyline") or {}
    oh = _american_to_decimal(((ml.get("home") or {}).get("close") or (ml.get("home") or {}).get("open") or {}).get("odds"))
    od = _american_to_decimal(((ml.get("draw") or {}).get("close") or (ml.get("draw") or {}).get("open") or {}).get("odds"))
    oa = _american_to_decimal(((ml.get("away") or {}).get("close") or (ml.get("away") or {}).get("open") or {}).get("odds"))
    if oh and od and oa and min(oh, od, oa) > 1.01:
        ov = 1.0 / oh + 1.0 / od + 1.0 / oa
        if 0.98 <= ov <= 1.22:
            out["odds_1x2"] = [oh, od, oa]

    tot = o0.get("total") or {}
    tot_line = o0.get("overUnder")
    try:
        if tot_line is not None and abs(float(tot_line) - 2.5) < 1e-6:
            oo = _american_to_decimal(((tot.get("over") or {}).get("close") or (tot.get("over") or {}).get("open") or {}).get("odds"))
            ou = _american_to_decimal(((tot.get("under") or {}).get("close") or (tot.get("under") or {}).get("open") or {}).get("odds"))
            if oo and ou and min(oo, ou) > 1.01:
                out["odds_ou25"] = [oo, ou]
    except Exception:
        pass

    ps = o0.get("pointSpread") or {}
    h_sp = (ps.get("home") or {}).get("close") or (ps.get("home") or {}).get("open") or {}
    a_sp = (ps.get("away") or {}).get("close") or (ps.get("away") or {}).get("open") or {}
    try:
        if h_sp.get("line") is not None:
            ah_line = float(str(h_sp["line"]).replace("+", ""))
            ah_h = _american_to_decimal(h_sp.get("odds"))
            ah_a = _american_to_decimal(a_sp.get("odds"))
            if ah_h and ah_a and min(ah_h, ah_a) > 1.01:
                out["ah"] = {"line": round(ah_line, 2), "odds": [ah_h, ah_a]}
    except Exception:
        pass

    return out or None


def get_upcoming_schedule(days_ahead=7, force=False):
    """
    Fetch live upcoming fixtures across all 15 European leagues from ESPN's open
    scoreboard API (with live DraftKings odds, recent form, and venue), enriched
    with FotMob match IDs whenever FotMob league schedules are available.
    """
    from concurrent.futures import ThreadPoolExecutor

    today = dt.date.today()
    end_date = today + dt.timedelta(days=days_ahead)
    today_s, end_s = today.isoformat(), end_date.isoformat()

    cache_path = CACHE / f"espn_schedule_{today_s}_{days_ahead}d_{len(ESPN_LEAGUE_SLUGS)}lg_v2.json"
    if not force and cache_path.exists() and (time.time() - cache_path.stat().st_mtime) < 1800:
        try:
            return json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:
            pass

    # Build a lookup of cached/available FotMob match IDs for rich injury/XI enrichment
    fm_matches_by_lg = {}
    for code, lid in FOTMOB_LEAGUE_IDS.items():
        # Prefer existing cached FotMob files cleanly; refresh top-5 when stale
        fm_path = CACHE / f"fotmob_league_{code}.json"
        if fm_path.exists():
            try:
                data = json.loads(fm_path.read_text(encoding="utf-8"))
                fm_matches_by_lg[code] = data.get("fixtures", {}).get("allMatches", [])
            except Exception:
                pass
        elif code in ("E0", "SP1", "D1", "I1", "F1"):
            try:
                data = _fetch_json_cached(
                    f"https://www.fotmob.com/api/data/leagues?id={lid}",
                    f"fotmob_league_{code}.json",
                    max_age_s=3600,
                )
                fm_matches_by_lg[code] = data.get("fixtures", {}).get("allMatches", [])
            except Exception:
                pass

    def _match_fm_id(code, d_str, h_name, a_name):
        ms = fm_matches_by_lg.get(code)
        if not ms:
            return ""
        best_id, best_sc = "", -1.0
        for m in ms:
            utc = (m.get("status") or {}).get("utcTime", "")
            if len(utc) < 10:
                continue
            try:
                dd = abs((dt.date.fromisoformat(utc[:10]) - dt.date.fromisoformat(d_str)).days)
                if dd > 3:
                    continue
            except Exception:
                continue
            sh = xg_data._name_sim(h_name, (m.get("home") or {}).get("name", ""))
            sa = xg_data._name_sim(a_name, (m.get("away") or {}).get("name", ""))
            if sh >= 0.45 and sa >= 0.45 and (sh + sa) > best_sc:
                best_sc = sh + sa
                best_id = str(m.get("id", ""))
        return best_id

    # Query ESPN scoreboard concurrently with Keep-Alive connection pooling across all 26 leagues x each day
    from requests.adapters import HTTPAdapter
    sess = requests.Session()
    sess.headers.update(HEADERS)
    adapter = HTTPAdapter(pool_connections=32, pool_maxsize=32)
    sess.mount("https://", adapter)
    sess.mount("http://", adapter)

    day_list = [(today + dt.timedelta(days=i)).strftime("%Y%m%d") for i in range(days_ahead + 1)]
    tasks = [(code, slug, d_yyyymmdd) for code, slug in ESPN_LEAGUE_SLUGS.items() for d_yyyymmdd in day_list]

    def _fetch_one(args):
        code, slug, d_yyyymmdd = args
        url = f"https://site.api.espn.com/apis/site/v2/sports/soccer/{slug}/scoreboard?dates={d_yyyymmdd}"
        try:
            r = sess.get(url, timeout=6)
            if not r.ok:
                return []
            evs = r.json().get("events") or []
        except Exception:
            return []
        rows = []
        for ev in evs:
            st = ((ev.get("status") or {}).get("type") or {})
            if st.get("completed") or st.get("state") == "post":
                continue
            comps = ev.get("competitions") or []
            if not comps:
                continue
            c = comps[0]
            competitors = c.get("competitors") or []
            home_c = next((x for x in competitors if x.get("homeAway") == "home"), None)
            away_c = next((x for x in competitors if x.get("homeAway") == "away"), None)
            if not home_c or not away_c:
                continue
            utc = ev.get("date") or ""
            if len(utc) < 10:
                continue
            d_str = utc[:10]
            if not (today_s <= d_str <= end_s):
                continue
            h_team = home_c.get("team") or {}
            a_team = away_c.get("team") or {}
            h_name = h_team.get("displayName", "")
            a_name = a_team.get("displayName", "")
            h_logo = h_team.get("logo") or ((h_team.get("logos") or [{}])[0].get("href") if isinstance(h_team.get("logos"), list) else "") or ""
            a_logo = a_team.get("logo") or ((a_team.get("logos") or [{}])[0].get("href") if isinstance(a_team.get("logos"), list) else "") or ""
            h_form = [ch for ch in str(home_c.get("form") or "") if ch in ("W", "D", "L")][:5]
            a_form = [ch for ch in str(away_c.get("form") or "") if ch in ("W", "D", "L")][:5]
            venue = ((c.get("venue") or {}).get("fullName") or "").strip()
            espn_odds = _parse_espn_odds(c)
            rows.append({
                "espn_id": str(ev.get("id", "")),
                "match_id": _match_fm_id(code, d_str, h_name, a_name),
                "league": code,
                "league_name": LEAGUE_NAMES.get(code, code),
                "date": d_str,
                "kickoff_utc": utc[:16].replace("T", " "),
                "home_fm": h_name,
                "away_fm": a_name,
                "home_logo": h_logo,
                "away_logo": a_logo,
                "espn_home_form": h_form,
                "espn_away_form": a_form,
                "espn_stadium": venue,
                "espn_odds": espn_odds,
            })
        return rows

    seen = set()
    schedule = []
    try:
        with ThreadPoolExecutor(max_workers=24) as ex:
            for batch in ex.map(_fetch_one, tasks):
                for item in batch:
                    key = (item["league"], item["espn_id"])
                    if key not in seen:
                        seen.add(key)
                        schedule.append(item)
    finally:
        sess.close()

    schedule.sort(key=lambda x: (x["kickoff_utc"], x["league"], x["home_fm"]))
    try:
        cache_path.write_text(json.dumps(schedule), encoding="utf-8")
    except Exception:
        pass
    return schedule


def _absence_log_penalties(unav_list):
    """
    Convert FotMob unavailable player list into conservative, capped log-rate
    adjustments (delta_att, delta_def) plus summary metadata.
    """
    if not unav_list:
        return 0.0, 0.0, [], 0.0
    key_out = [p for p in unav_list if p.get("is_key")]
    non_key = [p for p in unav_list if not p.get("is_key")]
    pts = sum(min(1.5, 0.45 + float(p.get("market_value_m", 0.0)) / 65.0) for p in key_out)
    pts += 0.14 * min(len(non_key), 6)
    mv_sum = round(sum(float(p.get("market_value_m", 0.0)) for p in key_out), 1)
    # Conservative caps so injuries realistically nudge xG without extreme distortion
    delta_att = -min(0.11, 0.030 * pts)
    delta_def = -min(0.08, 0.022 * pts)
    return round(delta_att, 4), round(delta_def, 4), key_out, mv_sum


def get_match_context(match_id, match_date_str, force=False):
    """
    Fetch live FotMob match context (key absences, days of rest / fatigue,
    lineup confirmation status, form, H2H) and return quantitative xG adjustments.
    """
    fm = _fetch_fotmob_details(match_id, force=force)
    if not fm:
        return None

    h_unav = (fm.get("home") or {}).get("unavailable") or []
    a_unav = (fm.get("away") or {}).get("unavailable") or []
    d_att_h, d_def_h, key_h, mv_h = _absence_log_penalties(h_unav)
    d_att_a, d_def_a, key_a, mv_a = _absence_log_penalties(a_unav)

    # Rest days from most recent match across all competitions
    rest_h, rest_a = None, None
    try:
        md = dt.date.fromisoformat(match_date_str[:10])
        if fm.get("home_last_date"):
            rest_h = max(1, (md - dt.date.fromisoformat(fm["home_last_date"])).days)
        if fm.get("away_last_date"):
            rest_a = max(1, (md - dt.date.fromisoformat(fm["away_last_date"])).days)
    except Exception:
        pass

    fatigue_h, fatigue_a = 0.0, 0.0
    if rest_h is not None and rest_a is not None:
        if rest_h <= 3 and rest_a >= 5:
            fatigue_h = -0.035
        elif rest_a <= 3 and rest_h >= 5:
            fatigue_a = -0.035

    # Net log-rate shift applied to projected home and away expected goals:
    #   home xG increases if away defence is depleted (-d_def_a > 0) and drops if home attack is depleted/fatigued
    d_xg_h = round(d_att_h - d_def_a + fatigue_h, 4)
    d_xg_a = round(d_att_a - d_def_h + fatigue_a, 4)

    return {
        "match_id": match_id,
        "lineup_type": str(fm.get("lineup_type") or "predicted").lower(),
        "stadium": fm.get("stadium") or "",
        "referee": fm.get("referee") or "",
        "home_form": fm.get("home_form") or [],
        "away_form": fm.get("away_form") or [],
        "h2h": fm.get("h2h"),
        "home_unav_count": len(h_unav),
        "away_unav_count": len(a_unav),
        "home_key_out": [{"name": p["name"], "mv": p["market_value_m"], "ret": p["expected_return"]} for p in key_h[:4]],
        "away_key_out": [{"name": p["name"], "mv": p["market_value_m"], "ret": p["expected_return"]} for p in key_a[:4]],
        "home_key_mv": mv_h,
        "away_key_mv": mv_a,
        "home_rest_days": rest_h,
        "away_rest_days": rest_a,
        "delta_log_xg_h": d_xg_h,
        "delta_log_xg_a": d_xg_a,
    }


def _fetch_raw_espn_logos():
    """Fetch official PNG club crests across all ESPN soccer leagues concurrently."""
    from concurrent.futures import ThreadPoolExecutor
    from requests.adapters import HTTPAdapter

    sess = requests.Session()
    sess.headers.update(HEADERS)
    adapter = HTTPAdapter(pool_connections=32, pool_maxsize=32)
    sess.mount("https://", adapter)
    sess.mount("http://", adapter)

    def _one(args):
        code, slug = args
        url = f"https://site.api.espn.com/apis/site/v2/sports/soccer/{slug}/teams?limit=100"
        out = []
        try:
            r = sess.get(url, timeout=8)
            if not r.ok:
                return code, out
            data = r.json()
            for sp in data.get("sports") or []:
                for lg in sp.get("leagues") or []:
                    for wrap in lg.get("teams") or []:
                        t = wrap.get("team") or {}
                        logos = t.get("logos") or []
                        href = (logos[0].get("href") if logos and isinstance(logos[0], dict) else "") or t.get("logo") or ""
                        if not href:
                            continue
                        names = [
                            t.get("displayName") or "",
                            t.get("shortDisplayName") or "",
                            t.get("name") or "",
                            t.get("location") or "",
                        ]
                        out.append(([n for n in names if n], href))
        except Exception:
            pass
        return code, out

    by_lg_raw = {}
    try:
        with ThreadPoolExecutor(max_workers=16) as ex:
            for code, items in ex.map(_one, list(ESPN_LEAGUE_SLUGS.items())):
                by_lg_raw[code] = items
    finally:
        sess.close()

    # Enrich from any cached FotMob league files (great fallback for POL & relegated clubs)
    for code in FOTMOB_LEAGUE_IDS:
        fm_path = CACHE / f"fotmob_league_{code}.json"
        if not fm_path.exists():
            continue
        try:
            data = json.loads(fm_path.read_text(encoding="utf-8"))
            seen_ids = set()
            extra = by_lg_raw.setdefault(code, [])
            for m in (data.get("fixtures") or {}).get("allMatches") or []:
                for side in ("home", "away"):
                    obj = m.get(side) or {}
                    tid = obj.get("id")
                    nm = obj.get("name") or obj.get("shortName") or ""
                    if tid and nm and tid not in seen_ids:
                        seen_ids.add(tid)
                        extra.append(([nm], f"https://images.fotmob.com/image_resources/logo/teamlogo/{tid}.png"))
        except Exception:
            pass

    return by_lg_raw


_LOGO_ALIASES = {
    "ath madrid": "atletico madrid",
    "ath bilbao": "athletic club",
    "man united": "manchester united",
    "man city": "manchester city",
    "nott'm forest": "nottingham forest",
    "sheffield weds": "sheffield wednesday",
    "sheffield utd": "sheffield united",
    "ein frankfurt": "eintracht frankfurt",
    "m'gladbach": "borussia monchengladbach",
    "sp gijon": "sporting gijon",
    "vallecano": "rayo vallecano",
    "espanol": "espanyol",
    "paris sg": "paris saint germain",
    "psg": "paris saint germain",
    "st etienne": "saint etienne",
    "dundee utd": "dundee united",
    "airdrie utd": "airdrieonians",
    "wolves": "wolverhampton wanderers",
    "west brom": "west bromwich albion",
    "qpr": "queens park rangers",
    "inter": "internazionale",
    "milan": "ac milan",
    "sp lisbon": "sporting cp",
    "sp braga": "braga",
    "az alkmaar": "az",
    "psv eindhoven": "psv",
    "fc koln": "cologne",
    "hertha": "hertha berlin",
    "leverkusen": "bayer leverkusen",
    "dortmund": "borussia dortmund",
    "bayern munich": "bayern munich",
    "st pauli": "fc st pauli",
    "st mirren": "st mirren",
    "st johnstone": "st johnstone",
    "partick": "partick thistle",
    "raich rovers": "raith rovers",
}

_GENERIC_CLUB_WORDS = {
    "fc", "cf", "sc", "ac", "as", "ss", "sv", "sk", "fk", "bk", "if", "ik",
    "afc", "rc", "cd", "ud", "sd", "ca", "cp", "club", "de", "la", "el", "los",
    "united", "utd", "city", "town", "rovers", "wanderers", "athletic", "real",
    "sporting", "olympique", "borussia", "eintracht", "vfb", "vfl", "tsg", "fsv",
    "rb", "bsc", "tsv", "ksv", "kv", "rsc", "st", "saint", "san", "fc.",
}


def _norm_ascii(s):
    import unicodedata
    s = unicodedata.normalize("NFKD", str(s or "")).encode("ascii", "ignore").decode("ascii")
    return re.sub(r"[^a-z0-9 ]+", " ", s.lower()).strip()


def _logo_match_score(canon_team, candidate_name):
    """Strict team-name matcher for logo resolution that avoids generic-word collisions."""
    q = _LOGO_ALIASES.get(canon_team.strip().lower(), canon_team)
    sim = xg_data._name_sim(q, candidate_name)
    if sim >= 0.92:
        return sim
    # Verify at least one distinctive (non-generic) stem overlaps so e.g. 'Airdrie Utd' != 'Ayr United'
    q_toks = [t for t in _norm_ascii(q).split() if t and t not in _GENERIC_CLUB_WORDS]
    c_toks = [t for t in _norm_ascii(candidate_name).split() if t and t not in _GENERIC_CLUB_WORDS]
    if q_toks and c_toks:
        overlap = any((qt == ct or (len(qt) >= 4 and len(ct) >= 4 and (qt in ct or ct in qt))) for qt in q_toks for ct in c_toks)
        if not overlap:
            return 0.0
    return sim


def get_team_logos(hist=None, force=False):
    """
    Return a canonical team-name -> logo URL lookup across all 27 leagues:
      {"by_league": {league_code: {team_name: url}}, "by_name": {team_name: url}}
    Cached on disk for 7 days so startup stays instant.
    """
    cache_path = CACHE / "team_logos_v2.json"
    if not force and cache_path.exists() and (time.time() - cache_path.stat().st_mtime) < 7 * 86400:
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if isinstance(cached, dict) and cached.get("by_name"):
                return cached
        except Exception:
            pass

    seed_logos = Path(__file__).resolve().parent / "seed_cache" / "team_logos_v2.json"
    if not force and not cache_path.exists() and seed_logos.exists():
        try:
            raw = seed_logos.read_text(encoding="utf-8")
            cached = json.loads(raw)
            if isinstance(cached, dict) and cached.get("by_name"):
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                cache_path.write_text(raw, encoding="utf-8")
                return cached
        except Exception:
            pass

    raw_by_lg = _fetch_raw_espn_logos()
    all_raw = []
    for code, entries in raw_by_lg.items():
        for names, href in entries:
            all_raw.append((code, names, href))

    by_league = {}
    by_name = {}

    # Seed direct ESPN names first so unmapped names still resolve
    for code, entries in raw_by_lg.items():
        lg_map = by_league.setdefault(code, {})
        for names, href in entries:
            for nm in names:
                if nm:
                    lg_map.setdefault(nm, href)
                    by_name.setdefault(nm, href)

    # Map every canonical team name in our historical dataset to its exact club logo
    if hist is not None and len(hist) > 0:
        lg_col = "league" if "league" in hist.columns else ("League" if "League" in hist.columns else None)
        if lg_col:
            for code, grp in hist.groupby(lg_col):
                teams = sorted(set(grp["HomeTeam"].dropna().astype(str)).union(set(grp["AwayTeam"].dropna().astype(str))))
                lg_map = by_league.setdefault(code, {})
                pool_lg = raw_by_lg.get(code) or []

                for team in teams:
                    if team in lg_map:
                        by_name.setdefault(team, lg_map[team])
                        continue
                    best_href, best_sc = None, 0.0
                    # 1) Search inside the same league first
                    for names, href in pool_lg:
                        sc = max(_logo_match_score(team, n) for n in names)
                        if sc > best_sc:
                            best_sc, best_href = sc, href
                    # 2) Fallback across all leagues (handles promoted/relegated clubs across 1st & 2nd div!)
                    if best_sc < 0.72:
                        for _c, names, href in all_raw:
                            sc = max(_logo_match_score(team, n) for n in names)
                            if sc > best_sc:
                                best_sc, best_href = sc, href
                    if best_href and best_sc >= 0.60:
                        lg_map[team] = best_href
                        by_name.setdefault(team, best_href)

    result = {"by_league": by_league, "by_name": by_name}
    try:
        cache_path.write_text(json.dumps(result), encoding="utf-8")
    except Exception:
        pass
    return result


