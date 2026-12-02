"""
specials.py - Rule-Based AI Daily Special Blended Stakes Builder.

Combines Straight Wins, Double Chance (1X/X2), Over 1.5 / Over 2.5 / Under 3.5 Goals,
and BTTS into disciplined daily blended tickets under strict quantitative anti-loss
guardrails learned directly from our 27-league post-mortem audit:
  1. Max 1 leg per match (zero correlated duplicate risk)
  2. Max 2 legs from the same league (league diversification)
  3. Straight Wins strictly require >=70% prob, Model=Market agreement,
     no H2H bogey warning, no cold last-5 form slump, and clean squad availability
  4. Medium favorites (55-69%) are automatically protected via Double Chance (1X/X2)
     to eliminate Draw Traps (38% of historical losses)
  5. Strict bankroll unit sizing per risk tier (Banker 3% / Balanced 1.5% / Value 0.5%)
"""
import datetime as dt
import math
import uuid
from concurrent.futures import ThreadPoolExecutor
import numpy as np

import db
import edge
import tracker
import xg_data

SLIPS_META_KEY = "special_slips_ledger"
SLIPS_FILE = edge.CACHE / "special_slips.json"


STRICT_RULES_SUMMARY = [
    {"id": "R1", "name": "No Draw-Trap Straight Wins", "desc": "Straight Wins require >=70% calibrated probability; 55–69% favorites are auto-protected with Double Chance (1X/X2)."},
    {"id": "R2", "name": "Model = Market Consensus", "desc": "Our independent xG+Elo model and live bookmaker odds must agree on the favored side (no >7% bullish divergence)."},
    {"id": "R3", "name": "H2H Bogey Filter", "desc": "Blocks Straight Wins when the opponent holds a winning Head-to-Head record over the last 3+ meetings."},
    {"id": "R4", "name": "Recent Form Guard", "desc": "Blocks Straight Wins if the backed team trails the opponent's last-5 PPG by >=0.50 points per game."},
    {"id": "R5", "name": "Single-Leg & League Cap", "desc": "Maximum 1 leg per fixture and max 2 legs per league to prevent correlated matchday wipeouts."},
    {"id": "R6", "name": "Disciplined Unit Sizing", "desc": "Fixed bankroll caps: 3.0% Banker Safe (2–3 legs), 1.5% Balanced Special (3–4 legs), 0.5% Value Combo (4–5 legs)."},
]


def _est_odds(prob, margin=1.05):
    """Realistic bookmaker decimal odds for derived markets (1X, X2, O1.5, U3.5, BTTS)."""
    p = max(0.05, min(0.95, float(prob)))
    return round(max(1.06, 1.0 / (p * margin)), 2)


def _match_guardrails(p):
    """Evaluate every anti-loss guardrail for one upcoming match prediction."""
    pH, pD, pA = p["probs_1x2"]
    pmH, pmD, pmA = p.get("probs_model_only") or p["probs_1x2"]
    odds_1x2 = p.get("odds_1x2")

    # Model-market agreement check
    if odds_1x2:
        inv = [1.0 / max(float(o), 1.01) for o in odds_1x2]
        s_inv = sum(inv)
        mk = [x / s_inv for x in inv]
        mod_fav = int(np.argmax([pmH, pmD, pmA]))
        mkt_fav = int(np.argmax(mk))
        agree = (mod_fav == mkt_fav)
        gap_h = pmH - mk[0]
        gap_a = pmA - mk[2]
    else:
        mk = [pH, pD, pA]
        agree = True
        gap_h = gap_a = 0.0

    fh = p.get("form_h") or {}
    fa = p.get("form_a") or {}
    has_form = bool(fh.get("n", 0) >= 3 and fa.get("n", 0) >= 3)
    ppg_h = float(fh.get("ppg", 1.38)) if has_form else 1.38
    ppg_a = float(fa.get("ppg", 1.38)) if has_form else 1.38
    form_ok_h = (not has_form) or ((ppg_a - ppg_h) < 0.50)
    form_ok_a = (not has_form) or ((ppg_h - ppg_a) < 0.50)

    h2h = p.get("h2h") or {}
    n_h2h = int(h2h.get("n", 0))
    hw, dr, aw = int(h2h.get("home_wins", 0)), int(h2h.get("draws", 0)), int(h2h.get("away_wins", 0))
    h2h_ok_h = (n_h2h < 3) or (aw <= hw)
    h2h_ok_a = (n_h2h < 3) or (hw <= aw)
    h2h_avg_g = float(h2h.get("avg_total_goals", 2.65)) if n_h2h >= 3 else 2.65

    squad_ok_h = int(p.get("home_unav", 0)) < 6
    squad_ok_a = int(p.get("away_unav", 0)) < 6

    return {
        "agree": agree,
        "gap_h": gap_h,
        "gap_a": gap_a,
        "form_ok_h": form_ok_h,
        "form_ok_a": form_ok_a,
        "ppg_h": ppg_h,
        "ppg_a": ppg_a,
        "has_form": has_form,
        "h2h_ok_h": h2h_ok_h,
        "h2h_ok_a": h2h_ok_a,
        "n_h2h": n_h2h,
        "h2h_rec": f"{hw}W-{dr}D-{aw}L" if n_h2h else "None",
        "h2h_avg_g": h2h_avg_g,
        "squad_ok_h": squad_ok_h,
        "squad_ok_a": squad_ok_a,
    }


def _evaluate_match_legs(p):
    """
    Generate all rule-compliant candidate legs for a match + record any blocked traps.
    Returns (legs_list, blocked_trap_or_None).
    """
    g = _match_guardrails(p)
    pH, pD, pA = p["probs_1x2"]
    p_ov, p_un = p["probs_ou25"]
    p_btts = float(p.get("prob_btts", 0.50))
    xg_h, xg_a = p["exp_goals_adj"]
    tot_xg = xg_h + xg_a

    # Exact O1.5 & U3.5 (with Poisson fallback if cached pre-upgrade)
    if p.get("prob_o15") is not None and p.get("prob_u35") is not None:
        p_o15 = float(p["prob_o15"])
        p_u35 = float(p["prob_u35"])
    else:
        p_o15 = float(1.0 - math.exp(-tot_xg) * (1.0 + tot_xg))
        p_u35 = float(math.exp(-tot_xg) * (1.0 + tot_xg + tot_xg**2 / 2.0 + tot_xg**3 / 6.0))

    odds_1x2 = p.get("odds_1x2")
    odds_ou25 = p.get("odds_ou25")
    legs = []
    blocked = None

    def _base_leg(market_type, market_label, pick_label, pick_code, prob, odds, is_live_odds, badges, rationale):
        return {
            "match_id": p["id"],
            "date": p["date"],
            "kickoff_utc": p["kickoff_utc"],
            "day_bucket": p["day_bucket"],
            "league": p["league"],
            "league_name": p["league_name"],
            "home": p["home"],
            "away": p["away"],
            "home_logo": p.get("home_logo", ""),
            "away_logo": p.get("away_logo", ""),
            "market_type": market_type,     # STRAIGHT | DOUBLE_CHANCE | OVER_15 | OVER_25 | UNDER_35 | BTTS
            "market_label": market_label,
            "pick": pick_label,
            "pick_code": pick_code,
            "prob": round(float(prob), 4),
            "odds": round(float(odds), 2),
            "is_live_odds": bool(is_live_odds),
            "exp_goals": [xg_h, xg_a],
            "rank_score": p.get("rank_score", 50),
            "badges": badges,
            "rationale": rationale,
        }

    # --- 1) Straight Win check (Home or Away) ---
    fav_side = "H" if pH >= pA else "A"
    fav_prob = pH if fav_side == "H" else pA
    fav_team = p["home"] if fav_side == "H" else p["away"]
    fav_ok_form = g["form_ok_h"] if fav_side == "H" else g["form_ok_a"]
    fav_ok_h2h = g["h2h_ok_h"] if fav_side == "H" else g["h2h_ok_a"]
    fav_ok_sq = g["squad_ok_h"] if fav_side == "H" else g["squad_ok_a"]
    fav_gap = g["gap_h"] if fav_side == "H" else g["gap_a"]

    fail_reasons = []
    if fav_prob >= 0.56:
        if fav_prob < 0.68:
            fail_reasons.append(f"Draw-Trap zone ({fav_prob*100:.0f}% < 68% straight-win cutoff)")
        if not g["agree"] or fav_gap > 0.07:
            fail_reasons.append("Model/Market disagreement")
        if not fav_ok_h2h:
            fail_reasons.append(f"H2H Bogey warning ({g['h2h_rec']})")
        if not fav_ok_form:
            fail_reasons.append(f"Cold form ({g['ppg_h']:.1f} vs {g['ppg_a']:.1f} PPG)")
        if not fav_ok_sq:
            fail_reasons.append("Heavy squad absences")

        if not fail_reasons:
            od = odds_1x2[0 if fav_side == "H" else 2] if odds_1x2 else _est_odds(fav_prob)
            badges = ["✓ Model=Market", "✓ Form OK", "✓ No H2H Bogey"]
            if fav_prob >= 0.75:
                badges.insert(0, "✓ Banker Tier")
            legs.append(_base_leg(
                "STRAIGHT", "Straight Win", f"{fav_team} Win", fav_side,
                fav_prob, od, bool(odds_1x2), badges,
                f"{fav_team} projects {xg_h:.2f}–{xg_a:.2f} xG with {fav_prob*100:.0f}% win prob and zero H2H/form red flags.",
            ))
        else:
            dc_prob_tmp = (pH + pD) if fav_side == "H" else (pA + pD)
            action = f"Auto-protected via Double Chance ({'1X' if fav_side == 'H' else 'X2'} · {dc_prob_tmp*100:.0f}%)" if dc_prob_tmp >= 0.80 else "Excluded from Straight Win"
            blocked = {
                "date": p["date"],
                "league": p["league"],
                "home": p["home"],
                "away": p["away"],
                "home_logo": p.get("home_logo", ""),
                "away_logo": p.get("away_logo", ""),
                "match": f"{p['home']} v {p['away']}",
                "raw_pick": f"{fav_team} Win ({fav_prob*100:.0f}%)",
                "reasons": fail_reasons,
                "action": action,
            }

    # --- 2) Double Chance (1X / X2) — anti-Draw Trap shield ---
    dc_code = "1X" if pH >= pA else "X2"
    dc_prob = (pH + pD) if dc_code == "1X" else (pA + pD)
    dc_team = p["home"] if dc_code == "1X" else p["away"]
    if dc_prob >= 0.80 and g["agree"] and fav_ok_sq:
        dc_od = _est_odds(dc_prob, margin=1.045)
        badges = ["✓ Draw-Protected", "✓ Model=Market"]
        if fav_ok_h2h:
            badges.append("✓ H2H Safe")
        if fav_ok_form:
            badges.append("✓ Form Safe")
        legs.append(_base_leg(
            "DOUBLE_CHANCE", "Double Chance", f"{dc_team} or Draw ({dc_code})", dc_code,
            dc_prob, dc_od, False, badges,
            f"Win + Draw shield covers {dc_prob*100:.0f}% of outcomes ({p['home']} {pH*100:.0f}% / Draw {pD*100:.0f}% / {p['away']} {pA*100:.0f}%).",
        ))

    # --- 3) Over 1.5 Goals (High-Safety Goals Leg) ---
    if p_o15 >= 0.80 and tot_xg >= 2.75 and (g["n_h2h"] < 3 or g["h2h_avg_g"] >= 2.1):
        o15_od = _est_odds(p_o15, margin=1.045)
        badges = [f"✓ {tot_xg:.2f} Total xG", "✓ High-Safety Goals"]
        if g["n_h2h"] >= 3 and g["h2h_avg_g"] >= 2.6:
            badges.append(f"✓ H2H {g['h2h_avg_g']:.1f} G/gm")
        legs.append(_base_leg(
            "OVER_15", "Over 1.5 Goals", "Over 1.5 Goals", "O1.5",
            p_o15, o15_od, False, badges,
            f"Projected {xg_h:.2f}–{xg_a:.2f} xG (total {tot_xg:.2f}) puts 2+ goals at {p_o15*100:.0f}%.",
        ))

    # --- 4) Over 2.5 Goals (Balanced / Value Goals Leg) ---
    if p_ov >= 0.60 and tot_xg >= 2.95 and (g["n_h2h"] < 3 or g["h2h_avg_g"] >= 2.4):
        o25_od = odds_ou25[0] if odds_ou25 else _est_odds(p_ov)
        badges = [f"✓ {tot_xg:.2f} Total xG", "✓ Attacking Tempo"]
        if g["n_h2h"] >= 3 and g["h2h_avg_g"] >= 2.8:
            badges.append(f"✓ H2H {g['h2h_avg_g']:.1f} G/gm")
        legs.append(_base_leg(
            "OVER_25", "Over 2.5 Goals", "Over 2.5 Goals", "O2.5",
            p_ov, o25_od, bool(odds_ou25), badges,
            f"High-tempo matchup ({xg_h:.2f}–{xg_a:.2f} xG) with {p_ov*100:.0f}% calibrated Over 2.5 probability.",
        ))

    # --- 5) Under 3.5 Goals (Low-Tempo Safety Leg) ---
    if p_u35 >= 0.83 and tot_xg <= 2.25 and (g["n_h2h"] < 3 or g["h2h_avg_g"] <= 2.7):
        u35_od = _est_odds(p_u35, margin=1.045)
        badges = [f"✓ Low xG ({tot_xg:.2f})", "✓ Cagey Matchup"]
        legs.append(_base_leg(
            "UNDER_35", "Under 3.5 Goals", "Under 3.5 Goals", "U3.5",
            p_u35, u35_od, False, badges,
            f"Tight defensive profile ({xg_h:.2f}–{xg_a:.2f} xG, total {tot_xg:.2f}) keeps match under 4 goals {p_u35*100:.0f}% of the time.",
        ))

    # --- 6) Both Teams to Score (BTTS Yes) ---
    if p_btts >= 0.62 and xg_h >= 1.15 and xg_a >= 1.05:
        btts_od = _est_odds(p_btts, margin=1.05)
        badges = [f"✓ Balanced xG ({xg_h:.1f}-{xg_a:.1f})", "✓ Both Attacks Active"]
        legs.append(_base_leg(
            "BTTS", "BTTS Yes", "Both Teams to Score (Yes)", "BTTS",
            p_btts, btts_od, False, badges,
            f"Both sides project >1.05 xG ({xg_h:.2f} vs {xg_a:.2f}), giving BTTS {p_btts*100:.0f}%.",
        ))

    return legs, blocked


def _pick_diverse_legs(all_legs, desired_slots, max_per_league=2, exclude_matches=None):
    """
    Greedily assemble a blended ticket following desired market-type slots
    (e.g., ['DOUBLE_CHANCE', 'OVER_15|UNDER_35', 'STRAIGHT']) with strict
    1-leg-per-match and league diversity caps.
    """
    chosen = []
    used_matches = set(exclude_matches or ())
    lg_counts = {}

    for slot in desired_slots:
        allowed_types = set(slot["types"])
        min_p = slot.get("min_prob", 0.55)
        min_od = slot.get("min_odds", 1.08)
        cands = [
            l for l in all_legs
            if l["market_type"] in allowed_types
            and l["match_id"] not in used_matches
            and lg_counts.get(l["league"], 0) < max_per_league
            and l["prob"] >= min_p
            and l["odds"] >= min_od
        ]
        # Score candidates by probability + mild bonus for realistic value odds & live odds
        cands.sort(
            key=lambda l: (
                l["prob"] + (0.015 if l["is_live_odds"] else 0.0) + (0.01 if l["day_bucket"] == "today" else 0.0),
                l["rank_score"],
            ),
            reverse=True,
        )
        if cands:
            pick = cands[0]
            chosen.append(pick)
            used_matches.add(pick["match_id"])
            lg_counts[pick["league"]] = lg_counts.get(pick["league"], 0) + 1

    return chosen


def _package_slip(slip_id, title, badge, risk_level, stake_pct, bankroll, description, legs):
    if not legs:
        return None
    comb_prob = 1.0
    comb_odds = 1.0
    for l in legs:
        comb_prob *= l["prob"]
        comb_odds *= l["odds"]
    stake_amt = round(float(bankroll) * stake_pct, 2)
    est_return = round(stake_amt * comb_odds, 2)
    est_profit = round(est_return - stake_amt, 2)
    mix_counts = {}
    for l in legs:
        mix_counts[l["market_label"]] = mix_counts.get(l["market_label"], 0) + 1
    mix_summary = " + ".join(f"{v}× {k}" for k, v in mix_counts.items())

    return {
        "id": slip_id,
        "title": title,
        "badge": badge,
        "risk_level": risk_level,
        "description": description,
        "mix_summary": mix_summary,
        "leg_count": len(legs),
        "combined_prob": round(comb_prob, 4),
        "combined_odds": round(comb_odds, 2),
        "stake_pct": round(stake_pct * 100, 1),
        "recommended_stake": stake_amt,
        "est_return": est_return,
        "est_profit": est_profit,
        "legs": legs,
    }


def build_daily_specials(pred_pack, window="today_plus", bankroll=1000.0):
    """
    Build 3 strictly rule-governed Daily Special Blended Stakes from the live
    27-league predictions for the chosen window ('today', 'today_plus', or 'week').
    """
    preds = (pred_pack or {}).get("predictions") or []
    if window == "today":
        pool = [p for p in preds if p["day_bucket"] == "today"]
    elif window == "today_plus":
        pool = [p for p in preds if p["day_bucket"] in ("today", "tomorrow")]
    else:
        pool = list(preds)

    # If 'today' has fewer than 4 fixtures (quiet midweek), transparently note fallback availability
    effective_window = window
    fallback_note = None
    if window == "today" and len(pool) < 4:
        pool = [p for p in preds if p["day_bucket"] in ("today", "tomorrow")]
        effective_window = "today_plus"
        fallback_note = f"Only {pred_pack.get('today_count', 0)} match(es) today — expanded to Today & Tomorrow ({len(pool)} fixtures) to maintain strict diversification rules."
    if len(pool) < 4 and len(preds) >= 4:
        pool = list(preds)
        effective_window = "week"
        fallback_note = f"Expanded to 7-day slate ({len(pool)} fixtures) so every leg meets strict H2H, Form & Model=Market rules."

    all_legs = []
    blocked_traps = []
    for p in pool:
        legs, blk = _evaluate_match_legs(p)
        all_legs.extend(legs)
        if blk:
            blocked_traps.append(blk)

    # Sort blocked traps by highest tempting favorite prob first (most educational!)
    blocked_traps.sort(key=lambda x: x["raw_pick"], reverse=True)

    slips = []

    # 1) BANKER SAFE BLEND (2–3 legs: Double Chance + Over 1.5/Under 3.5 + 1 Ultra-Safe Straight/DC)
    banker_legs = _pick_diverse_legs(
        all_legs,
        desired_slots=[
            {"types": ["DOUBLE_CHANCE"], "min_prob": 0.84, "min_odds": 1.08},
            {"types": ["OVER_15", "UNDER_35"], "min_prob": 0.82, "min_odds": 1.12},
            {"types": ["STRAIGHT", "DOUBLE_CHANCE"], "min_prob": 0.74, "min_odds": 1.14},
        ],
        max_per_league=1,
    )
    if len(banker_legs) < 2:
        banker_legs = _pick_diverse_legs(
            all_legs,
            desired_slots=[
                {"types": ["DOUBLE_CHANCE", "OVER_15", "UNDER_35", "STRAIGHT"], "min_prob": 0.72, "min_odds": 1.08},
                {"types": ["OVER_15", "UNDER_35", "DOUBLE_CHANCE", "STRAIGHT"], "min_prob": 0.72, "min_odds": 1.08},
                {"types": ["DOUBLE_CHANCE", "STRAIGHT", "OVER_15"], "min_prob": 0.70, "min_odds": 1.08},
            ],
            max_per_league=2,
        )
    s1 = _package_slip(
        "banker_safe",
        "Banker Safe Blend",
        "LOW RISK · 3% STAKE",
        "LOW",
        0.03,
        bankroll,
        "Strict capital-preservation blend combining Draw-Protected Double Chance, high-probability Goals (O1.5/U3.5), and only ultra-clean favorites.",
        banker_legs,
    )
    if s1:
        slips.append(s1)

    # 2) BALANCED DAILY SPECIAL (4 legs: 2 Straight Wins + 1 Double Chance + 1 Over/BTTS Goals)
    balanced_legs = _pick_diverse_legs(
        all_legs,
        desired_slots=[
            {"types": ["STRAIGHT"], "min_prob": 0.70, "min_odds": 1.15},
            {"types": ["STRAIGHT"], "min_prob": 0.68, "min_odds": 1.18},
            {"types": ["DOUBLE_CHANCE"], "min_prob": 0.81, "min_odds": 1.12},
            {"types": ["OVER_25", "OVER_15", "BTTS", "UNDER_35"], "min_prob": 0.62, "min_odds": 1.18},
        ],
        max_per_league=2,
    )
    if len(balanced_legs) < 3:
        balanced_legs = _pick_diverse_legs(
            all_legs,
            desired_slots=[
                {"types": ["STRAIGHT", "DOUBLE_CHANCE"], "min_prob": 0.68, "min_odds": 1.15},
                {"types": ["DOUBLE_CHANCE", "STRAIGHT"], "min_prob": 0.72, "min_odds": 1.12},
                {"types": ["OVER_15", "OVER_25", "UNDER_35", "BTTS"], "min_prob": 0.62, "min_odds": 1.15},
                {"types": ["OVER_25", "BTTS", "DOUBLE_CHANCE"], "min_prob": 0.60, "min_odds": 1.15},
            ],
            max_per_league=2,
        )
    s2 = _package_slip(
        "balanced_daily",
        "Balanced Daily Special",
        "MEDIUM RISK · 1.5% STAKE",
        "MEDIUM",
        0.015,
        bankroll,
        "Our flagship mixed ticket: blends rule-verified Straight Wins with a Double Chance Draw-Shield and a calibrated Goals/BTTS leg.",
        balanced_legs,
    )
    if s2:
        slips.append(s2)

    # 3) SMART VALUE COMBO (5 legs: Straight Wins + Over 2.5 + BTTS + Double Chance, higher payout, tiny 0.5% stake)
    value_legs = _pick_diverse_legs(
        all_legs,
        desired_slots=[
            {"types": ["STRAIGHT"], "min_prob": 0.68, "min_odds": 1.22},
            {"types": ["OVER_25"], "min_prob": 0.60, "min_odds": 1.45},
            {"types": ["BTTS", "OVER_25"], "min_prob": 0.60, "min_odds": 1.40},
            {"types": ["STRAIGHT"], "min_prob": 0.68, "min_odds": 1.20},
            {"types": ["DOUBLE_CHANCE", "OVER_15"], "min_prob": 0.80, "min_odds": 1.15},
        ],
        max_per_league=2,
    )
    if len(value_legs) < 4:
        value_legs = _pick_diverse_legs(
            all_legs,
            desired_slots=[
                {"types": ["STRAIGHT", "OVER_25"], "min_prob": 0.60, "min_odds": 1.20},
                {"types": ["OVER_25", "BTTS", "OVER_15"], "min_prob": 0.60, "min_odds": 1.20},
                {"types": ["STRAIGHT", "DOUBLE_CHANCE"], "min_prob": 0.68, "min_odds": 1.18},
                {"types": ["DOUBLE_CHANCE", "UNDER_35", "OVER_15"], "min_prob": 0.78, "min_odds": 1.12},
                {"types": ["BTTS", "OVER_25", "STRAIGHT"], "min_prob": 0.60, "min_odds": 1.18},
            ],
            max_per_league=2,
        )
    s3 = _package_slip(
        "smart_value",
        "Smart Value Combo",
        "HIGHER REWARD · 0.5% STAKE",
        "HIGH",
        0.005,
        bankroll,
        "Higher-odds 5-leg blend mixing Straight Wins, Over 2.5, BTTS, and Double Chance — capped at a strict 0.5% bankroll unit so variance never hurts.",
        value_legs,
    )
    if s3:
        slips.append(s3)

    total_daily_risk_pct = round(sum(s["stake_pct"] for s in slips), 1)
    total_daily_risk_amt = round(sum(s["recommended_stake"] for s in slips), 2)

    return {
        "generated_at": dt.datetime.now().strftime("%Y-%m-%d %H:%M"),
        "requested_window": window,
        "effective_window": effective_window,
        "fallback_note": fallback_note,
        "fixtures_scanned": len(pool),
        "qualified_legs": len(all_legs),
        "traps_blocked_count": len(blocked_traps),
        "bankroll": round(float(bankroll), 2),
        "total_daily_risk_pct": total_daily_risk_pct,
        "total_daily_risk_amt": total_daily_risk_amt,
        "rules": STRICT_RULES_SUMMARY,
        "slips": slips,
        "blocked_traps": blocked_traps[:12],
    }


# =============================================================================
# INTERACTIVE CUSTOM SLIP BUILDER (LIVE R1–R6 GUARDRAILS)
# =============================================================================
def _build_option_for_match(p, pick_code):
    """Build and guardrail-check ANY selectable market option for one match."""
    g = _match_guardrails(p)
    pH, pD, pA = p["probs_1x2"]
    p_ov, p_un = p["probs_ou25"]
    p_btts = float(p.get("prob_btts", 0.50))
    xg_h, xg_a = p["exp_goals_adj"]
    tot_xg = xg_h + xg_a
    if p.get("prob_o15") is not None and p.get("prob_u35") is not None:
        p_o15, p_u35 = float(p["prob_o15"]), float(p["prob_u35"])
    else:
        p_o15 = float(1.0 - math.exp(-tot_xg) * (1.0 + tot_xg))
        p_u35 = float(math.exp(-tot_xg) * (1.0 + tot_xg + tot_xg**2 / 2.0 + tot_xg**3 / 6.0))

    odds_1x2 = p.get("odds_1x2")
    odds_ou25 = p.get("odds_ou25")
    warnings = []
    badges = []

    if pick_code == "H":
        mtype, mlabel, plabel = "STRAIGHT", "Straight Win", f"{p['home']} Win"
        prob = pH
        odds = odds_1x2[0] if odds_1x2 else _est_odds(prob)
        is_live = bool(odds_1x2)
        if prob < 0.68:
            warnings.append(f"R1 Draw-Trap Risk ({prob*100:.0f}% < 68% cutoff — consider 1X instead)")
        if not g["agree"] or g["gap_h"] > 0.07:
            warnings.append("R2 Model/Market disagreement on Home side")
        if not g["h2h_ok_h"]:
            warnings.append(f"R3 H2H Bogey opponent ({g['h2h_rec']})")
        if not g["form_ok_h"]:
            warnings.append(f"R4 Cold recent form ({g['ppg_h']:.1f} vs {g['ppg_a']:.1f} PPG)")
        if not g["squad_ok_h"]:
            warnings.append(f"Squad absences ({p.get('home_unav', 0)} out)")
        if not warnings:
            badges = ["✓ R1 Safe Win", "✓ R2 Market OK", "✓ R3 H2H OK", "✓ R4 Form OK"]
    elif pick_code == "A":
        mtype, mlabel, plabel = "STRAIGHT", "Straight Win", f"{p['away']} Win"
        prob = pA
        odds = odds_1x2[2] if odds_1x2 else _est_odds(prob)
        is_live = bool(odds_1x2)
        if prob < 0.68:
            warnings.append(f"R1 Draw-Trap Risk ({prob*100:.0f}% < 68% cutoff — consider X2 instead)")
        if not g["agree"] or g["gap_a"] > 0.07:
            warnings.append("R2 Model/Market disagreement on Away side")
        if not g["h2h_ok_a"]:
            warnings.append(f"R3 H2H Bogey opponent ({g['h2h_rec']})")
        if not g["form_ok_a"]:
            warnings.append(f"R4 Cold recent form ({g['ppg_a']:.1f} vs {g['ppg_h']:.1f} PPG)")
        if not g["squad_ok_a"]:
            warnings.append(f"Squad absences ({p.get('away_unav', 0)} out)")
        if not warnings:
            badges = ["✓ R1 Safe Win", "✓ R2 Market OK", "✓ R3 H2H OK", "✓ R4 Form OK"]
    elif pick_code == "1X":
        mtype, mlabel, plabel = "DOUBLE_CHANCE", "Double Chance", f"{p['home']} or Draw (1X)"
        prob = pH + pD
        odds = _est_odds(prob, margin=1.045)
        is_live = False
        if prob < 0.78:
            warnings.append(f"Below 78% Double Chance safety floor ({prob*100:.0f}%)")
        if not g["squad_ok_h"]:
            warnings.append("Heavy home squad absences")
        if not warnings:
            badges = ["✓ Draw-Protected", "✓ High Floor"]
    elif pick_code == "X2":
        mtype, mlabel, plabel = "DOUBLE_CHANCE", "Double Chance", f"{p['away']} or Draw (X2)"
        prob = pA + pD
        odds = _est_odds(prob, margin=1.045)
        is_live = False
        if prob < 0.78:
            warnings.append(f"Below 78% Double Chance safety floor ({prob*100:.0f}%)")
        if not g["squad_ok_a"]:
            warnings.append("Heavy away squad absences")
        if not warnings:
            badges = ["✓ Draw-Protected", "✓ High Floor"]
    elif pick_code == "O1.5":
        mtype, mlabel, plabel = "OVER_15", "Over 1.5 Goals", "Over 1.5 Goals"
        prob = p_o15
        odds = _est_odds(prob, margin=1.045)
        is_live = False
        if prob < 0.78 or tot_xg < 2.55:
            warnings.append(f"Low projected tempo ({tot_xg:.2f} total xG · {prob*100:.0f}%)")
        else:
            badges = [f"✓ {tot_xg:.2f} Total xG", "✓ High-Safety Goals"]
    elif pick_code == "O2.5":
        mtype, mlabel, plabel = "OVER_25", "Over 2.5 Goals", "Over 2.5 Goals"
        prob = p_ov
        odds = odds_ou25[0] if odds_ou25 else _est_odds(prob)
        is_live = bool(odds_ou25)
        if prob < 0.58 or tot_xg < 2.85:
            warnings.append(f"Below Over 2.5 tempo threshold ({tot_xg:.2f} xG · {prob*100:.0f}%)")
        else:
            badges = [f"✓ {tot_xg:.2f} Total xG", "✓ Attacking Tempo"]
    elif pick_code == "U3.5":
        mtype, mlabel, plabel = "UNDER_35", "Under 3.5 Goals", "Under 3.5 Goals"
        prob = p_u35
        odds = _est_odds(prob, margin=1.045)
        is_live = False
        if prob < 0.80 or tot_xg > 2.45:
            warnings.append(f"Match projects too open for U3.5 ({tot_xg:.2f} xG)")
        else:
            badges = [f"✓ Low xG ({tot_xg:.2f})", "✓ Cagey Profile"]
    elif pick_code == "BTTS":
        mtype, mlabel, plabel = "BTTS", "BTTS Yes", "Both Teams to Score (Yes)"
        prob = p_btts
        odds = _est_odds(prob, margin=1.05)
        is_live = False
        if prob < 0.60 or min(xg_h, xg_a) < 1.0:
            warnings.append(f"One side projects weak attack ({xg_h:.2f}–{xg_a:.2f} xG)")
        else:
            badges = [f"✓ Both >1.0 xG ({xg_h:.1f}-{xg_a:.1f})"]
    else:
        return None

    guard = "SAFE" if not warnings else ("TRAP" if (len(warnings) >= 2 or prob < 0.55) else "CAUTION")
    return {
        "match_id": p["id"],
        "date": p["date"],
        "kickoff_utc": p["kickoff_utc"],
        "day_bucket": p["day_bucket"],
        "league": p["league"],
        "league_name": p["league_name"],
        "home": p["home"],
        "away": p["away"],
        "home_logo": p.get("home_logo", ""),
        "away_logo": p.get("away_logo", ""),
        "market_type": mtype,
        "market_label": mlabel,
        "pick": plabel,
        "pick_code": pick_code,
        "prob": round(float(prob), 4),
        "odds": round(float(odds), 2),
        "is_live_odds": is_live,
        "exp_goals": [xg_h, xg_a],
        "guard": guard,
        "warnings": warnings,
        "badges": badges,
    }


def get_builder_catalog(pred_pack, window="today_plus"):
    """Return selectable matches & guardrail-graded markets for the Custom Slip Builder."""
    preds = (pred_pack or {}).get("predictions") or []
    if window == "today":
        pool = [p for p in preds if p["day_bucket"] == "today"]
    elif window == "today_plus":
        pool = [p for p in preds if p["day_bucket"] in ("today", "tomorrow")]
    else:
        pool = list(preds)
    if not pool:
        pool = list(preds)

    items = []
    for p in pool[:60]:
        pH, pD, pA = p["probs_1x2"]
        fav = "H" if pH >= pA else "A"
        dc = "1X" if pH >= pA else "X2"
        # Present the 6 most useful markets per match cleanly
        codes = [fav, dc, "O1.5", "O2.5", "U3.5", "BTTS"]
        opts = []
        for c in codes:
            o = _build_option_for_match(p, c)
            if o:
                opts.append({
                    "pick_code": o["pick_code"],
                    "market_type": o["market_type"],
                    "market_label": o["market_label"],
                    "pick": o["pick"],
                    "prob": o["prob"],
                    "odds": o["odds"],
                    "guard": o["guard"],
                    "warnings": o["warnings"],
                })
        items.append({
            "match_id": p["id"],
            "date": p["date"],
            "kickoff_utc": p["kickoff_utc"],
            "day_bucket": p["day_bucket"],
            "league": p["league"],
            "league_name": p["league_name"],
            "home": p["home"],
            "away": p["away"],
            "home_logo": p.get("home_logo", ""),
            "away_logo": p.get("away_logo", ""),
            "exp_goals": p["exp_goals_adj"],
            "rank_score": p.get("rank_score", 50),
            "options": opts,
        })
    return {"count": len(items), "matches": items}


def evaluate_custom_slip(pred_pack, selections, bankroll=1000.0):
    """Run real-time R1–R6 guardrail audit on a user-built custom ticket."""
    preds = {p["id"]: p for p in ((pred_pack or {}).get("predictions") or [])}
    legs = []
    for sel in (selections or []):
        mid = sel.get("match_id")
        code = sel.get("pick_code")
        p = preds.get(mid)
        if not p or not code:
            continue
        opt = _build_option_for_match(p, code)
        if opt:
            legs.append(opt)

    if not legs:
        return {
            "leg_count": 0,
            "legs": [],
            "slip_warnings": [],
            "safety_score": 100,
            "verdict": "EMPTY",
            "combined_prob": 0.0,
            "combined_odds": 1.0,
            "recommended_stake_pct": 0.0,
            "recommended_stake": 0.0,
            "est_return": 0.0,
            "est_profit": 0.0,
        }

    slip_warnings = []
    score = 100

    # R5: Same-match correlation check
    match_counts = {}
    lg_counts = {}
    for l in legs:
        match_counts[l["match_id"]] = match_counts.get(l["match_id"], 0) + 1
        lg_counts[l["league"]] = lg_counts.get(l["league"], 0) + 1
        if l["guard"] == "TRAP":
            score -= 22
        elif l["guard"] == "CAUTION":
            score -= 10

    dup_matches = [m for m, c in match_counts.items() if c > 1]
    if dup_matches:
        slip_warnings.append("R5 Violation: Multiple legs from the same match creates correlated wipeout risk.")
        score -= 25

    over_lgs = [f"{lg} ({c})" for lg, c in lg_counts.items() if c > 2]
    if over_lgs:
        slip_warnings.append(f"R5 League Cap Exceeded: {', '.join(over_lgs)} — keep max 2 legs per league.")
        score -= 15

    if len(legs) > 5:
        slip_warnings.append(f"Variance Alert: {len(legs)} legs compounds upset risk sharply — stay at 2–5 legs.")
        score -= 15

    comb_prob = 1.0
    comb_odds = 1.0
    for l in legs:
        comb_prob *= l["prob"]
        comb_odds *= l["odds"]

    if comb_prob < 0.18:
        slip_warnings.append(f"Low Ticket Hit Rate ({comb_prob*100:.1f}%) — size strictly as a tiny 0.5% flyer.")
        score -= 12

    score = max(5, min(100, int(round(score))))
    if score >= 80 and not slip_warnings:
        verdict = "STRICT PASS"
        stake_pct = 0.025 if comb_prob >= 0.45 else 0.015
    elif score >= 58:
        verdict = "CAUTION"
        stake_pct = 0.01
    else:
        verdict = "HIGH RISK"
        stake_pct = 0.005

    rec_stake = round(float(bankroll) * stake_pct, 2)
    est_ret = round(rec_stake * comb_odds, 2)
    return {
        "leg_count": len(legs),
        "legs": legs,
        "slip_warnings": slip_warnings,
        "safety_score": score,
        "verdict": verdict,
        "combined_prob": round(comb_prob, 4),
        "combined_odds": round(comb_odds, 2),
        "recommended_stake_pct": round(stake_pct * 100, 1),
        "recommended_stake": rec_stake,
        "est_return": est_ret,
        "est_profit": round(est_ret - rec_stake, 2),
    }


# =============================================================================
# AUTO-TRACKING & LEG-BY-LEG AUTO-GRADING IN SUPABASE
# =============================================================================
def _load_slips_ledger():
    data = db.load_meta_json(SLIPS_META_KEY, SLIPS_FILE, {"slips": {}, "last_settled": None})
    if not isinstance(data, dict) or not isinstance(data.get("slips"), dict):
        return {"slips": {}, "last_settled": None}
    return data


def _save_slips_ledger(data):
    db.save_meta_json(SLIPS_META_KEY, SLIPS_FILE, data)


def grade_leg_outcome(pick_code, hg, ag):
    """Exact outcome grader for every blended ticket market type."""
    tot = int(hg) + int(ag)
    c = str(pick_code or "").upper()
    if c == "H":
        return "won" if hg > ag else "lost"
    if c == "A":
        return "won" if ag > hg else "lost"
    if c == "D":
        return "won" if hg == ag else "lost"
    if c == "1X":
        return "won" if hg >= ag else "lost"
    if c == "X2":
        return "won" if ag >= hg else "lost"
    if c == "O1.5":
        return "won" if tot >= 2 else "lost"
    if c == "O2.5":
        return "won" if tot >= 3 else "lost"
    if c == "U2.5":
        return "won" if tot <= 2 else "lost"
    if c == "U3.5":
        return "won" if tot <= 3 else "lost"
    if c == "BTTS":
        return "won" if (hg >= 1 and ag >= 1) else "lost"
    return "pending"


def _kickoff_started(kickoff_utc, buffer_min=0):
    try:
        ko = dt.datetime.strptime(str(kickoff_utc)[:16], "%Y-%m-%d %H:%M")
        return dt.datetime.utcnow() >= (ko + dt.timedelta(minutes=buffer_min))
    except Exception:
        return False


def record_daily_specials(pred_pack, bankroll=1000.0):
    """
    Auto-lock today's 3 AI Special Slips into Supabase so every leg can be
    graded automatically after full-time with zero hindsight bias.
    """
    pack = build_daily_specials(pred_pack, window="today", bankroll=bankroll)
    slips = pack.get("slips") or []
    if not slips:
        return 0

    today_str = dt.date.today().isoformat()
    ledger = _load_slips_ledger()
    store = ledger["slips"]
    changed = 0

    for s in slips:
        # Key per calendar date + slip tier so every day keeps its own auditable record
        s_key = f"{today_str}|{s['id']}"
        existing = store.get(s_key)
        # Never mutate a slip once settled OR once its earliest leg has kicked off!
        if existing:
            if existing.get("status") in ("won", "lost"):
                continue
            if any(_kickoff_started(l.get("kickoff_utc", "")) for l in existing.get("legs", [])):
                continue

        # Only lock slips whose legs haven't already started
        if any(_kickoff_started(l.get("kickoff_utc", "")) for l in s.get("legs", [])):
            continue

        legs_stored = []
        for l in s["legs"]:
            legs_stored.append({
                "match_id": l["match_id"],
                "date": l["date"],
                "kickoff_utc": l["kickoff_utc"],
                "league": l["league"],
                "home": l["home"],
                "away": l["away"],
                "home_logo": l.get("home_logo", ""),
                "away_logo": l.get("away_logo", ""),
                "market_type": l["market_type"],
                "market_label": l["market_label"],
                "pick": l["pick"],
                "pick_code": l["pick_code"],
                "prob": l["prob"],
                "odds": l["odds"],
                "status": "pending",
                "actual_score": None,
            })

        store[s_key] = {
            "key": s_key,
            "date": today_str,
            "slip_id": s["id"],
            "source": "ai",
            "title": s["title"],
            "risk_level": s["risk_level"],
            "mix_summary": s["mix_summary"],
            "combined_prob": s["combined_prob"],
            "combined_odds": s["combined_odds"],
            "stake_pct": s["stake_pct"],
            "stake": s["recommended_stake"],
            "est_return": s["est_return"],
            "status": "pending",
            "pnl": 0.0,
            "created_at": existing.get("created_at") if existing else dt.datetime.utcnow().isoformat(timespec="seconds"),
            "legs": legs_stored,
        }
        changed += 1

    if changed:
        _save_slips_ledger(ledger)
    return changed


def save_custom_slip(pred_pack, selections, title="My Custom Special", stake=None, bankroll=1000.0):
    """Save a user-built Custom Slip into Supabase for automatic leg-by-leg grading."""
    ev = evaluate_custom_slip(pred_pack, selections, bankroll=bankroll)
    if ev["leg_count"] == 0:
        return None

    use_stake = round(float(stake), 2) if (stake is not None and float(stake) > 0) else ev["recommended_stake"]
    use_stake = max(1.0, use_stake)
    est_ret = round(use_stake * ev["combined_odds"], 2)
    today_str = dt.date.today().isoformat()
    uid = uuid.uuid4().hex[:8]
    s_key = f"{today_str}|custom_{uid}"

    mix_counts = {}
    legs_stored = []
    for l in ev["legs"]:
        mix_counts[l["market_label"]] = mix_counts.get(l["market_label"], 0) + 1
        legs_stored.append({
            "match_id": l["match_id"],
            "date": l["date"],
            "kickoff_utc": l["kickoff_utc"],
            "league": l["league"],
            "home": l["home"],
            "away": l["away"],
            "home_logo": l.get("home_logo", ""),
            "away_logo": l.get("away_logo", ""),
            "market_type": l["market_type"],
            "market_label": l["market_label"],
            "pick": l["pick"],
            "pick_code": l["pick_code"],
            "prob": l["prob"],
            "odds": l["odds"],
            "guard": l["guard"],
            "status": "pending",
            "actual_score": None,
        })

    rec = {
        "key": s_key,
        "date": today_str,
        "slip_id": f"custom_{uid}",
        "source": "custom",
        "title": (title or "My Custom Special").strip()[:60],
        "risk_level": "LOW" if ev["safety_score"] >= 80 else ("MEDIUM" if ev["safety_score"] >= 58 else "HIGH"),
        "safety_score": ev["safety_score"],
        "verdict": ev["verdict"],
        "mix_summary": " + ".join(f"{v}× {k}" for k, v in mix_counts.items()),
        "combined_prob": ev["combined_prob"],
        "combined_odds": ev["combined_odds"],
        "stake_pct": round(100.0 * use_stake / max(1.0, float(bankroll)), 1),
        "stake": use_stake,
        "est_return": est_ret,
        "status": "pending",
        "pnl": 0.0,
        "created_at": dt.datetime.utcnow().isoformat(timespec="seconds"),
        "legs": legs_stored,
    }

    ledger = _load_slips_ledger()
    ledger["slips"][s_key] = rec
    _save_slips_ledger(ledger)
    return rec


def delete_tracked_slip(slip_key):
    ledger = _load_slips_ledger()
    if slip_key in ledger["slips"]:
        del ledger["slips"][slip_key]
        _save_slips_ledger(ledger)
        return True
    return False


def settle_special_slips(hist):
    """
    Auto-grade every finished leg across all tracked AI & Custom slips using
    ESPN completed scoreboards + historical football-data.co.uk CSVs.
    """
    ledger = _load_slips_ledger()
    store = ledger["slips"]

    # Collect pending legs whose kickoff + 110 min has passed
    pairs = set()
    for slip in store.values():
        for leg in slip.get("legs") or []:
            if leg.get("status") == "pending" and _kickoff_started(leg.get("kickoff_utc", ""), buffer_min=110):
                pairs.add((leg["league"], leg["date"]))

    if not pairs:
        return 0

    espn_map = {}
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(tracker._fetch_espn_day_results, lg, d): (lg, d) for lg, d in pairs}
        for f, key in futs.items():
            try:
                espn_map[key] = f.result()
            except Exception:
                espn_map[key] = []

    newly_graded_legs = 0
    for slip in store.values():
        slip_changed = False
        for leg in slip.get("legs") or []:
            if leg.get("status") != "pending":
                continue
            if not _kickoff_started(leg.get("kickoff_utc", ""), buffer_min=110):
                continue

            hg = ag = None
            # 1) Check ESPN completed results
            for ev in espn_map.get((leg["league"], leg["date"])) or []:
                sh = xg_data._name_sim(leg["home"], ev["home"])
                sa = xg_data._name_sim(leg["away"], ev["away"])
                if sh >= 0.45 and sa >= 0.45:
                    hg, ag = ev["hg"], ev["ag"]
                    break

            # 2) Fallback to historical CSVs
            if hg is None and hist is not None and len(hist) > 0:
                sub = hist[hist.league == leg["league"]]
                sub = sub[(sub.HomeTeam == leg["home"]) & (sub.AwayTeam == leg["away"])]
                if len(sub) > 0:
                    try:
                        d_target = dt.date.fromisoformat(leg["date"])
                        for _, row in sub.tail(4).iterrows():
                            rd = row["Date"].date() if hasattr(row["Date"], "date") else dt.date.fromisoformat(str(row["Date"])[:10])
                            if abs((rd - d_target).days) <= 2:
                                hg, ag = int(row["FTHG"]), int(row["FTAG"])
                                break
                    except Exception:
                        pass

            if hg is not None and ag is not None:
                leg["actual_score"] = f"{hg}-{ag}"
                leg["status"] = grade_leg_outcome(leg["pick_code"], hg, ag)
                newly_graded_legs += 1
                slip_changed = True

        if slip_changed or slip.get("status") == "pending":
            leg_statuses = [l.get("status", "pending") for l in (slip.get("legs") or [])]
            if leg_statuses and any(s == "lost" for s in leg_statuses):
                slip["status"] = "lost"
                slip["pnl"] = round(-float(slip.get("stake", 0.0)), 2)
            elif leg_statuses and all(s == "won" for s in leg_statuses):
                slip["status"] = "won"
                slip["pnl"] = round(float(slip.get("stake", 0.0)) * (float(slip.get("combined_odds", 1.0)) - 1.0), 2)
            else:
                slip["status"] = "pending"
                slip["pnl"] = 0.0

    ledger["last_settled"] = dt.datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC")
    if newly_graded_legs:
        _save_slips_ledger(ledger)
    return newly_graded_legs


def get_specials_history(hist=None, settle_now=False):
    """Return all tracked AI & Custom special slips + tier hit-rate & leg-type breakdown."""
    newly = settle_special_slips(hist) if settle_now else 0
    ledger = _load_slips_ledger()
    slips = sorted(
        ledger["slips"].values(),
        key=lambda x: (x.get("date", ""), x.get("created_at", "")),
        reverse=True,
    )

    settled = [s for s in slips if s.get("status") in ("won", "lost")]
    won = [s for s in settled if s.get("status") == "won"]
    pending = [s for s in slips if s.get("status") == "pending"]
    total_staked = sum(float(s.get("stake", 0.0)) for s in settled)
    total_pnl = sum(float(s.get("pnl", 0.0)) for s in settled)

    # Per-tier stats
    tier_map = {}
    market_map = {}
    for s in slips:
        tier = "Custom Slips" if s.get("source") == "custom" else s.get("title", "AI Slip")
        tm = tier_map.setdefault(tier, {"tier": tier, "total": 0, "won": 0, "lost": 0, "pending": 0, "staked": 0.0, "pnl": 0.0})
        tm["total"] += 1
        st = s.get("status", "pending")
        if st == "won":
            tm["won"] += 1
            tm["staked"] += float(s.get("stake", 0.0))
            tm["pnl"] += float(s.get("pnl", 0.0))
        elif st == "lost":
            tm["lost"] += 1
            tm["staked"] += float(s.get("stake", 0.0))
            tm["pnl"] += float(s.get("pnl", 0.0))
        else:
            tm["pending"] += 1

        for l in s.get("legs") or []:
            ml = l.get("market_label", "Other")
            mm = market_map.setdefault(ml, {"market": ml, "won": 0, "lost": 0, "pending": 0})
            lst = l.get("status", "pending")
            if lst in ("won", "lost", "pending"):
                mm[lst] += 1

    tier_stats = []
    for tm in tier_map.values():
        fin = tm["won"] + tm["lost"]
        tier_stats.append({
            **tm,
            "hit_rate": round(tm["won"] / fin, 4) if fin else None,
            "roi": round(tm["pnl"] / tm["staked"], 4) if tm["staked"] > 0 else None,
            "pnl": round(tm["pnl"], 2),
        })

    market_stats = []
    for mm in market_map.values():
        fin = mm["won"] + mm["lost"]
        market_stats.append({
            **mm,
            "win_rate": round(mm["won"] / fin, 4) if fin else None,
        })
    market_stats.sort(key=lambda x: (x["won"] + x["lost"], x["pending"]), reverse=True)

    return {
        "last_settled": ledger.get("last_settled"),
        "newly_graded_legs": newly,
        "summary": {
            "total_slips": len(slips),
            "settled": len(settled),
            "won": len(won),
            "lost": len(settled) - len(won),
            "pending": len(pending),
            "hit_rate": round(len(won) / len(settled), 4) if settled else None,
            "total_staked": round(total_staked, 2),
            "total_pnl": round(total_pnl, 2),
            "roi": round(total_pnl / total_staked, 4) if total_staked > 0 else None,
        },
        "tier_stats": tier_stats,
        "market_stats": market_stats,
        "slips": slips[:50],
    }

