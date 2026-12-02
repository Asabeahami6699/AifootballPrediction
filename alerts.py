"""
alerts.py - Automated Daily Pick Alerts via Telegram Bot and/or Discord Webhook.

Configure in `.env` (or cloud host environment variables):
  TELEGRAM_BOT_TOKEN=123456789:AA...
  TELEGRAM_CHAT_ID=987654321
  DISCORD_WEBHOOK_URL=https://discord.com/api/webhooks/...
  ALERT_DAILY_HOUR_UTC=8        # Optional: auto-send once per day after 08:00 UTC

State (`last_sent_date`, history) persists in Supabase `app_meta` so restarts
never double-send today's picks.
"""
from __future__ import annotations

import datetime as dt
import os
from pathlib import Path
import requests

import db
import edge
import specials

ALERT_META_KEY = "daily_alert_state"
ALERT_FILE = edge.CACHE / "alert_state.json"
WA_META_KEY = "whatsapp_channel_config"
WA_FILE = edge.CACHE / "whatsapp_channel.json"


def _tg_token() -> str:
    return (os.environ.get("TELEGRAM_BOT_TOKEN") or "").strip()


def _tg_chat() -> str:
    return (os.environ.get("TELEGRAM_CHAT_ID") or "").strip()


def _discord_url() -> str:
    return (os.environ.get("DISCORD_WEBHOOK_URL") or "").strip()


def _daily_hour_utc() -> int:
    try:
        return max(0, min(23, int(os.environ.get("ALERT_DAILY_HOUR_UTC", "8"))))
    except Exception:
        return 8


def _load_state() -> dict:
    st = db.load_meta_json(ALERT_META_KEY, ALERT_FILE, {"last_auto_date": None, "history": []})
    if not isinstance(st, dict):
        return {"last_auto_date": None, "history": []}
    st.setdefault("history", [])
    return st


def _save_state(st: dict) -> None:
    st["history"] = (st.get("history") or [])[-20:]
    db.save_meta_json(ALERT_META_KEY, ALERT_FILE, st)


def get_whatsapp_config() -> dict:
    """Return saved WhatsApp Channel link & label from Supabase (or .env fallback)."""
    cfg = db.load_meta_json(WA_META_KEY, WA_FILE, {})
    if not isinstance(cfg, dict):
        cfg = {}
    env_url = (os.environ.get("WHATSAPP_CHANNEL_URL") or "").strip()
    url = (cfg.get("channel_url") or env_url or "").strip()
    name = (cfg.get("channel_name") or "Edge Football AI Channel").strip()
    return {
        "channel_url": url,
        "channel_name": name,
        "configured": bool(url),
    }


def save_whatsapp_config(channel_url: str, channel_name: str = "") -> dict:
    """Persist WhatsApp Channel link & name into Supabase `app_meta`."""
    clean_url = (channel_url or "").strip()
    clean_name = (channel_name or "Edge Football AI Channel").strip()[:80]
    cfg = {
        "channel_url": clean_url,
        "channel_name": clean_name or "Edge Football AI Channel",
        "updated_at": dt.datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC"),
    }
    db.save_meta_json(WA_META_KEY, WA_FILE, cfg)
    return {
        "channel_url": cfg["channel_url"],
        "channel_name": cfg["channel_name"],
        "configured": bool(cfg["channel_url"]),
    }


def format_whatsapp_digest(pred_pack: dict, bankroll: float = 1000.0, window: str = "today", channel_url: str = "") -> str:
    """Format today's AI Special Stakes, Top 5 & Blocked Traps in clean WhatsApp Markdown (*bold*, _italic_)."""
    today_s = dt.date.today().isoformat()
    sp = specials.build_daily_specials(pred_pack, window=window, bankroll=bankroll)
    preds = (pred_pack or {}).get("predictions") or []
    day_preds = [p for p in preds if p.get("day_bucket") == "today"]
    if len(day_preds) < 3:
        day_preds = [p for p in preds if p.get("day_bucket") in ("today", "tomorrow")]
    top5 = day_preds[:5]

    lines = [
        f"*EDGE FOOTBALL AI — DAILY SPECIAL STAKES ({today_s})*",
        f"_Scanned {sp['fixtures_scanned']} fixtures | Strict Daily Risk Cap: {sp['total_daily_risk_pct']}% (${sp['total_daily_risk_amt']:.2f})_",
        "",
    ]

    for s in sp.get("slips") or []:
        lines.append(
            f"*{s['title'].upper()}* ({s['badge']})"
        )
        lines.append(
            f"_Hit Prob: {s['combined_prob']*100:.1f}% | Combined Odds: {s['combined_odds']:.2f}x | Est. Return: ${s['est_return']:.2f}_"
        )
        for i, l in enumerate(s.get("legs") or [], 1):
            lines.append(
                f"{i}. [{l['league']}] *{l['home']} v {l['away']}* -> *{l['pick']}* ({l['prob']*100:.0f}% @ {l['odds']:.2f})"
            )
        lines.append("")

    if top5:
        lines.append("*TOP 5 SINGLE PREDICTIONS*")
        for idx, p in enumerate(top5, 1):
            xg = p.get("exp_goals_adj") or [0, 0]
            lines.append(
                f"#{idx} [{p['league']}] {p['home']} v {p['away']} -> *{p['primary_pick']}* ({p['primary_prob']*100:.0f}% | xG {xg[0]:.2f}-{xg[1]:.2f})"
            )
        lines.append("")

    traps = (sp.get("blocked_traps") or [])[:4]
    if traps:
        lines.append("*TRAPS AUTO-BLOCKED TODAY (Avoid Straight Win)*")
        for t in traps:
            lines.append(f"- [{t['league']}] {t['match']}: Blocked _{t['raw_pick']}_ -> *{t['action']}*")
        lines.append("")

    if channel_url:
        lines.append(f"_Follow daily AI picks:_ {channel_url}")

    return "\n".join(lines).strip()


def format_daily_digest(pred_pack: dict, bankroll: float = 1000.0, window: str = "today") -> str:
    """Build a crisp, mobile-friendly daily picks & AI Special Stakes message."""
    today_s = dt.date.today().isoformat()
    sp = specials.build_daily_specials(pred_pack, window=window, bankroll=bankroll)
    preds = (pred_pack or {}).get("predictions") or []
    day_preds = [p for p in preds if p.get("day_bucket") == "today"]
    if len(day_preds) < 3:
        day_preds = [p for p in preds if p.get("day_bucket") in ("today", "tomorrow")]
    top5 = day_preds[:5]

    lines = [
        f"EDGE FOOTBALL AI — DAILY SPECIAL STAKES ({today_s})",
        f"Scanned: {sp['fixtures_scanned']} fixtures | Risk Cap: {sp['total_daily_risk_pct']}% (${sp['total_daily_risk_amt']:.2f} on ${sp['bankroll']:.0f})",
        "",
    ]

    for s in sp.get("slips") or []:
        lines.append(
            f"[{s['title'].upper()}] {s['badge']} | Hit {s['combined_prob']*100:.1f}% | {s['combined_odds']:.2f}x -> ${s['est_return']:.2f}"
        )
        for i, l in enumerate(s.get("legs") or [], 1):
            lines.append(
                f"  {i}. [{l['league']}] {l['home']} v {l['away']} -> {l['pick']} ({l['prob']*100:.0f}% @ {l['odds']:.2f})"
            )
        lines.append("")

    if top5:
        lines.append("TOP 5 SINGLE PREDICTIONS:")
        for idx, p in enumerate(top5, 1):
            xg = p.get("exp_goals_adj") or [0, 0]
            lines.append(
                f"  #{idx} [{p['league']}] {p['home']} v {p['away']}: {p['primary_pick']} ({p['primary_prob']*100:.0f}% | xG {xg[0]:.2f}-{xg[1]:.2f})"
            )
        lines.append("")

    traps = (sp.get("blocked_traps") or [])[:4]
    if traps:
        lines.append("TRAPS AUTO-BLOCKED TODAY (AVOID STRAIGHT WIN):")
        for t in traps:
            lines.append(f"  - [{t['league']}] {t['match']}: Blocked {t['raw_pick']} -> {t['action']}")

    return "\n".join(lines).strip()


def _send_telegram(text: str) -> tuple[bool, str]:
    tok, cid = _tg_token(), _tg_chat()
    if not tok or not cid:
        return False, "Telegram not configured (set TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID in .env)"
    try:
        # Telegram limit is 4096 chars per message
        r = requests.post(
            f"https://api.telegram.org/bot{tok}/sendMessage",
            json={
                "chat_id": cid,
                "text": text[:4000],
                "disable_web_page_preview": True,
            },
            timeout=12,
        )
        if r.ok:
            return True, "Sent to Telegram"
        return False, f"Telegram HTTP {r.status_code}: {r.text[:160]}"
    except Exception as e:
        return False, str(e)


def _send_discord(text: str) -> tuple[bool, str]:
    url = _discord_url()
    if not url:
        return False, "Discord not configured (set DISCORD_WEBHOOK_URL in .env)"
    try:
        # Discord webhook content limit is 2000 chars; split cleanly if needed
        chunks = [text[i:i + 1900] for i in range(0, len(text), 1900)]
        for ch in chunks[:3]:
            r = requests.post(url, json={"content": f"```\n{ch}\n```"}, timeout=12)
            if not r.ok:
                return False, f"Discord HTTP {r.status_code}: {r.text[:160]}"
        return True, "Sent to Discord"
    except Exception as e:
        return False, str(e)


def get_alert_status(pred_pack: dict | None = None, bankroll: float = 1000.0, window: str = "today") -> dict:
    st = _load_state()
    wa = get_whatsapp_config()
    tg_ok = bool(_tg_token() and _tg_chat())
    dc_ok = bool(_discord_url())
    preview = format_daily_digest(pred_pack, bankroll=bankroll, window=window) if pred_pack else ""
    wa_preview = format_whatsapp_digest(pred_pack, bankroll=bankroll, window=window, channel_url=wa["channel_url"]) if pred_pack else ""
    return {
        "telegram_configured": tg_ok,
        "discord_configured": dc_ok,
        "whatsapp": wa,
        "any_configured": tg_ok or dc_ok or wa["configured"],
        "daily_hour_utc": _daily_hour_utc(),
        "last_auto_date": st.get("last_auto_date"),
        "history": (st.get("history") or [])[-8:][::-1],
        "preview": preview,
        "whatsapp_preview": wa_preview,
    }


def send_daily_alert(pred_pack: dict, bankroll: float = 1000.0, channel: str = "all", window: str = "today") -> dict:
    """Send today's formatted picks digest to Telegram and/or Discord immediately."""
    text = format_daily_digest(pred_pack, bankroll=bankroll, window=window)
    results = {}
    if channel in ("all", "telegram") and (_tg_token() or channel == "telegram"):
        ok, msg = _send_telegram(text)
        results["telegram"] = {"ok": ok, "message": msg}
    if channel in ("all", "discord") and (_discord_url() or channel == "discord"):
        ok, msg = _send_discord(text)
        results["discord"] = {"ok": ok, "message": msg}

    if not results:
        return {
            "sent": False,
            "results": {},
            "message": "No alert channel configured yet. Add TELEGRAM_BOT_TOKEN + TELEGRAM_CHAT_ID or DISCORD_WEBHOOK_URL in .env.",
            "preview": text,
        }

    any_ok = any(v["ok"] for v in results.values())
    st = _load_state()
    st["history"].append({
        "sent_at": dt.datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC"),
        "channel": channel,
        "ok": any_ok,
        "summary": "; ".join(f"{k}: {v['message']}" for k, v in results.items()),
    })
    if any_ok:
        st["last_auto_date"] = dt.date.today().isoformat()
    _save_state(st)

    return {
        "sent": any_ok,
        "results": results,
        "message": " | ".join(f"{k.title()}: {v['message']}" for k, v in results.items()),
        "preview": text,
    }


def maybe_send_scheduled_alert(pred_pack: dict, bankroll: float = 1000.0) -> bool:
    """Called from the 30-min refresh loop: auto-sends once per day after ALERT_DAILY_HOUR_UTC."""
    if not ((_tg_token() and _tg_chat()) or _discord_url()):
        return False
    now_utc = dt.datetime.utcnow()
    today_s = now_utc.date().isoformat()
    if now_utc.hour < _daily_hour_utc():
        return False
    st = _load_state()
    if st.get("last_auto_date") == today_s:
        return False
    res = send_daily_alert(pred_pack, bankroll=bankroll, channel="all", window="today")
    if res.get("sent"):
        print(f"[alerts] Auto-sent daily picks alert for {today_s}: {res['message']}", flush=True)
    return bool(res.get("sent"))
