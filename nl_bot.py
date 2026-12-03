"""NL Edge Bot v2 — Turbo Event-gesteuerte Alerts (ab 2h15 vor Spielbeginn)."""
from __future__ import annotations

import argparse
import html
import json
import math
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

BASE_URL = "https://www.nationalleague.ch/api"
TZ_CH = ZoneInfo("Europe/Zurich")
USER_AGENT = "Mozilla/5.0 (compatible; NL-Edge-Bot/2.0)"

DATA_DIR = Path(__file__).parent / "data"
XG_CACHE_FILE = DATA_DIR / "xg_cache.json"
PREDICTIONS_FILE = DATA_DIR / "predictions.json"
EVAL_LOG_FILE = DATA_DIR / "eval_log.json"
CALIBRATION_FILE = DATA_DIR / "calibration.json"
SENT_LOG_FILE = DATA_DIR / "sent_log.json"

DEFAULT_CALIBRATION = {"home_adv": 0.065, "goal_scale": 1.00, "draw_boost": 1.26, "last_calibrated_n": 0}
PRIOR_GAMES = 10.0
HA_PRIOR_GAMES = 12.0
RECENCY_DECAY = 0.935
GOAL_CAP = 6.0
SHOT_BLEND = 0.30
B2B_OFF = 0.045
B2B_DEF = 0.035
THREE_IN_FOUR = 0.025
MISSING_STAR_OFF = 0.035
GOALIE_PRIOR_SHOTS = 260.0
BACKUP_FALLBACK_ADJ = 0.095
MAX_GOALS = 22

PREGAME_MIN_BEFORE = 5
PREGAME_EARLY_WINDOW = 135
PREGAME_DEADLINE = 58

_last_req_ts = 0.0


def current_nl_season(now: datetime | None = None) -> int:
    now = now or datetime.now(TZ_CH)
    return now.year + 1 if now.month >= 7 else now.year


def _get_json(path: str, retries: int = 2) -> Any:
    global _last_req_ts
    url = f"{BASE_URL}/{path.lstrip('/')}"
    last_err: Exception | None = None
    for attempt in range(retries + 1):
        wait = 1.1 - (time.monotonic() - _last_req_ts)
        if wait > 0:
            time.sleep(wait)
        _last_req_ts = time.monotonic()
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            last_err = exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"NL API Fehler ({url}): {last_err}")


def fetch_standings(season: int) -> list[dict[str, Any]]:
    data = _get_json(f"teams?season={season}")
    return data if isinstance(data, list) else []


def fetch_games(season: int, nl_ids: set[str]) -> list[dict[str, Any]]:
    raw = _get_json(f"games?season={season}")
    if not isinstance(raw, list):
        return []
    out: list[dict[str, Any]] = []
    for g in raw:
        if g.get("isExhibition"):
            continue
        if nl_ids and (str(g.get("homeTeamId", "")) not in nl_ids or str(g.get("awayTeamId", "")) not in nl_ids):
            continue
        iso = g.get("date")
        if not iso:
            continue
        try:
            dt_ch = datetime.fromisoformat(iso.replace("Z", "+00:00")).astimezone(TZ_CH)
        except ValueError:
            continue
        g["_date_ch"] = dt_ch.strftime("%Y-%m-%d")
        g["_time_ch"] = dt_ch.strftime("%H:%M")
        g["_dt_ch"] = dt_ch
        out.append(g)
    out.sort(key=lambda x: x["_dt_ch"])
    return out


def fetch_players(season: int) -> list[dict[str, Any]]:
    data = _get_json(f"player?season={season}")
    return data if isinstance(data, list) else []


def fetch_game_detail(game_id: str | int) -> dict[str, Any]:
    data = _get_json(f"games/{game_id}")
    return data if isinstance(data, dict) else {}


def parse_lineup(blocks: list[dict[str, Any]] | None) -> dict[str, Any]:
    if not blocks:
        return {"confirmed": False, "starter_goalie": None, "dressed_ids": set()}
    starter = None
    dressed_ids: set[str] = set()
    for block in blocks:
        for p in block.get("players") or []:
            pid = str(p.get("playerId", ""))
            name = f"{p.get('firstName', '').strip()} {p.get('lastName', '').strip()}".strip()
            if pid:
                dressed_ids.add(pid)
            pos = (p.get("position") or "").lower()
            if pos == "goalkeeper" or block.get("line") == "goalkeeper":
                info = {"playerId": pid, "name": name}
                if p.get("firstGoalkeeper") or (starter is None and p.get("line") == 1):
                    starter = info
    return {"confirmed": len(dressed_ids) >= 12 or starter is not None, "starter_goalie": starter, "dressed_ids": dressed_ids}


def extract_game_xg(detail: dict[str, Any]) -> tuple[float | None, float | None]:
    def _sum(shots: Any) -> float | None:
        if not isinstance(shots, list) or not shots:
            return None
        last_sum = shots[-1].get("xgSum")
        if isinstance(last_sum, (int, float)) and last_sum > 0:
            return round(float(last_sum), 3)
        tot = sum(float(s.get("xg") or 0.0) for s in shots if isinstance(s, dict))
        return round(tot, 3) if tot > 0 else None
    return _sum(detail.get("shotsHome")), _sum(detail.get("shotsAway"))


def poisson(k: int, lam: float) -> float:
    return math.exp(-lam) * (lam ** k) / math.factorial(k)


def build_team_ratings(standings: list[dict[str, Any]], games: list[dict[str, Any]], xg_cache: dict[str, Any]) -> dict[str, Any]:
    finished = [g for g in games if g.get("status") == "finished" and g.get("homeTeamResult") is not None and g.get("awayTeamResult") is not None]
    tot_gp = sum(int(t.get("gp") or 0) for t in standings)
    tot_g = sum(int(t.get("g") or 0) for t in standings)
    tot_sog = sum(int(t.get("sog") or 0) for t in standings)
    avg_g = (tot_g / tot_gp) if tot_gp > 0 else 2.85
    avg_sog = (tot_sog / tot_gp) if tot_gp > 0 else 30.0
    mu_reg = avg_g * 0.95

    history: dict[str, list[dict[str, Any]]] = {}
    for g in finished:
        hid, aid = str(g["homeTeamId"]), str(g["awayTeamId"])
        hr, ar = float(g["homeTeamResult"]), float(g["awayTeamResult"])
        ot_so = bool(g.get("isOvertime") or g.get("isShootout"))
        if ot_so and abs(hr - ar) == 1:
            if hr > ar: hr -= 1.0
            else: ar -= 1.0
        xg_e = xg_cache.get(str(g["gameId"]))
        h_gf, a_gf = min(hr, GOAL_CAP), min(ar, GOAL_CAP)
        if xg_e and xg_e.get("home_xg") is not None and xg_e.get("away_xg") is not None:
            h_eff = 0.50 * h_gf + 0.50 * min(float(xg_e["home_xg"]), GOAL_CAP)
            a_eff = 0.50 * a_gf + 0.50 * min(float(xg_e["away_xg"]), GOAL_CAP)
        else:
            h_eff, a_eff = h_gf, a_gf
        won_h = float(g["homeTeamResult"]) > float(g["awayTeamResult"])
        history.setdefault(hid, []).append({"venue": "H", "gf": h_eff, "ga": a_eff, "win": won_h})
        history.setdefault(aid, []).append({"venue": "A", "gf": a_eff, "ga": h_eff, "win": not won_h})

    ratings: dict[str, dict[str, Any]] = {}
    for t in standings:
        tid = str(t["teamId"])
        gp = max(1, int(t.get("gp") or 1))
        sog_pg = float(t.get("sog") or avg_sog * gp) / gp
        sa_pg = float(t.get("sa") or avg_sog * gp) / gp
        shot_att = (sog_pg * gp + PRIOR_GAMES * avg_sog) / (gp + PRIOR_GAMES) / avg_sog
        shot_def = (sa_pg * gp + PRIOR_GAMES * avg_sog) / (gp + PRIOR_GAMES) / avg_sog

        t_games = history.get(tid, [])
        if t_games:
            w_tot = gf_w = ga_w = wh = gfh = gah = wa = gfa = gaa = 0.0
            n = len(t_games)
            for idx, gm in enumerate(t_games):
                w = RECENCY_DECAY ** ((n - 1) - idx)
                w_tot += w; gf_w += w * gm["gf"]; ga_w += w * gm["ga"]
                if gm["venue"] == "H": wh += w; gfh += w * gm["gf"]; gah += w * gm["ga"]
                else: wa += w; gfa += w * gm["gf"]; gaa += w * gm["ga"]
            att_g = ((gf_w + PRIOR_GAMES * mu_reg) / (w_tot + PRIOR_GAMES)) / mu_reg
            def_g = ((ga_w + PRIOR_GAMES * mu_reg) / (w_tot + PRIOR_GAMES)) / mu_reg
            att_all = (1.0 - SHOT_BLEND) * att_g + SHOT_BLEND * shot_att
            def_all = (1.0 - SHOT_BLEND) * def_g + SHOT_BLEND * shot_def
            att_h = ((gfh + HA_PRIOR_GAMES * att_all * mu_reg) / (wh + HA_PRIOR_GAMES)) / mu_reg
            def_h = ((gah + HA_PRIOR_GAMES * def_all * mu_reg) / (wh + HA_PRIOR_GAMES)) / mu_reg
            att_a = ((gfa + HA_PRIOR_GAMES * att_all * mu_reg) / (wa + HA_PRIOR_GAMES)) / mu_reg
            def_a = ((gaa + HA_PRIOR_GAMES * def_all * mu_reg) / (wa + HA_PRIOR_GAMES)) / mu_reg
            form_l5 = "".join("W" if x["win"] else "L" for x in t_games[-5:])
        else:
            gf_pg = float(t.get("g") or avg_g * gp) / gp
            ga_pg = float(t.get("ga") or avg_g * gp) / gp
            att_all = ((gf_pg * gp + PRIOR_GAMES * avg_g) / (gp + PRIOR_GAMES)) / avg_g
            def_all = ((ga_pg * gp + PRIOR_GAMES * avg_g) / (gp + PRIOR_GAMES)) / avg_g
            att_h = att_a = att_all; def_h = def_a = def_all
            form_l5 = "".join(t.get("streak") or [])[:5]

        ratings[tid] = {
            "name": t["name"], "shortName": t["shortName"],
            "att_home": att_h, "def_home": def_h, "att_away": att_a, "def_away": def_a,
            "form_l5": form_l5,
        }
    return {"mu_reg": mu_reg, "teams": ratings}


def build_roster_profiles(players: list[dict[str, Any]]) -> dict[str, Any]:
    gks_by_team: dict[str, list[dict[str, Any]]] = {}
    sk_by_team: dict[str, list[dict[str, Any]]] = {}
    tot_svs = tot_ga = 0
    for p in players:
        tid = str(p.get("teamId") or "")
        if not tid:
            continue
        pid = str(p.get("playerId") or "")
        name = f"{p.get('firstName', '').strip()} {p.get('lastName', '').strip()}".strip()
        gp = int(p.get("gp") or 0)
        if (p.get("position") or "").lower() == "goalkeeper":
            svs, ga = int(p.get("svs") or 0), int(p.get("ga") or 0)
            tot_svs += svs; tot_ga += ga
            gks_by_team.setdefault(tid, []).append({"playerId": pid, "name": name, "gp": gp, "svs": svs, "ga": ga})
        else:
            pts = int(p.get("g") or 0) + int(p.get("a1") or 0) + int(p.get("a2") or 0)
            sk_by_team.setdefault(tid, []).append({
                "playerId": pid, "name": name, "gp": gp, "pts": pts,
                "ppg": pts / gp if gp >= 5 else 0.0, "isTopscorer": bool(p.get("isTopscorer")),
            })
    league_sv = tot_svs / max(1, tot_svs + tot_ga) if (tot_svs + tot_ga) > 0 else 0.908
    team_goalies: dict[str, dict[str, Any]] = {}
    for tid, gks in gks_by_team.items():
        gks.sort(key=lambda x: (x["gp"], x["svs"]), reverse=True)
        for gk in gks:
            shots = gk["svs"] + gk["ga"]
            gk["raw_sv"] = (gk["svs"] / shots) if shots > 0 else None
            gk["shrunk_sv"] = (gk["svs"] + GOALIE_PRIOR_SHOTS * league_sv) / (shots + GOALIE_PRIOR_SHOTS)
        team_goalies[tid] = {"primary": gks[0] if gks else None, "by_id": {gk["playerId"]: gk for gk in gks}}
    team_stars = {
        tid: sorted([s for s in sks if s["gp"] >= 8], key=lambda x: (x["isTopscorer"], x["ppg"], x["pts"]), reverse=True)[:5]
        for tid, sks in sk_by_team.items()
    }
    return {"league_sv": league_sv, "goalies": team_goalies, "key_skaters": team_stars}


def evaluate_lineup(team_id: str, lineup: dict[str, Any], profiles: dict[str, Any]) -> dict[str, Any]:
    gk_info = profiles["goalies"].get(team_id, {})
    primary, by_id = gk_info.get("primary"), gk_info.get("by_id", {})
    league_sv = float(profiles.get("league_sv", 0.908))
    starter = lineup.get("starter_goalie")
    is_backup, significant_backup, goalie_adj = False, False, 0.0
    starter_name = primary["name"] if primary else "unbekannt"
    primary_name = primary["name"] if primary else "Nr. 1"
    sv_txt = f"{primary['raw_sv']*100:.1f}%" if (primary and primary["raw_sv"] is not None) else "?"

    if starter:
        starter_name = starter["name"]
        stat = by_id.get(starter["playerId"])
        if primary and starter["playerId"] != primary["playerId"] and primary["gp"] >= 5:
            if not stat or stat["gp"] <= 0.65 * primary["gp"]:
                is_backup = True
        if stat and primary:
            ga_s, ga_p = max(0.04, 1.0 - stat["shrunk_sv"]), max(0.04, 1.0 - primary["shrunk_sv"])
            if stat["gp"] < 3 and is_backup:
                goalie_adj = BACKUP_FALLBACK_ADJ
                significant_backup = True
            else:
                goalie_adj = max(-0.10, min(0.15, math.log(ga_s / ga_p)))
                if is_backup:
                    drop = primary["shrunk_sv"] - stat["shrunk_sv"]
                    below_avg = (stat["raw_sv"] is not None and stat["raw_sv"] < league_sv - 0.005)
                    if drop >= 0.010 or below_avg:
                        significant_backup = True
                        goalie_adj = max(goalie_adj, 0.05)
            sv_txt = f"{stat['raw_sv']*100:.1f}%" if stat["raw_sv"] is not None else "Debüt"
        else:
            if is_backup:
                goalie_adj = BACKUP_FALLBACK_ADJ
                significant_backup = True
            sv_txt = "Debüt"

    missing: list[str] = []
    topscorer_missing = False
    if lineup.get("confirmed"):
        dressed = lineup.get("dressed_ids") or set()
        for sk in profiles["key_skaters"].get(team_id, []):
            if sk["playerId"] and sk["playerId"] not in dressed:
                if sk["isTopscorer"]:
                    topscorer_missing = True
                missing.append(sk["name"] + (" (Topscorer)" if sk["isTopscorer"] else ""))

    return {
        "confirmed": bool(lineup.get("confirmed")),
        "is_backup": is_backup,
        "significant_backup": significant_backup,
        "goalie_adj": goalie_adj,
        "off_adj": -MISSING_STAR_OFF * min(3, len(missing)),
        "starter_name": starter_name,
        "primary_name": primary_name,
        "sv_txt": sv_txt,
        "missing_stars": missing,
        "topscorer_missing": topscorer_missing,
    }


def detect_fatigue(team_id: str, game_date: str, games: list[dict[str, Any]]) -> tuple[bool, bool]:
    d = datetime.strptime(game_date, "%Y-%m-%d").date()
    yest, d3_start = (d - timedelta(days=1)).strftime("%Y-%m-%d"), (d - timedelta(days=3)).strftime("%Y-%m-%d")
    b2b, recent = False, 0
    for g in games:
        gd = g.get("_date_ch")
        if not gd or gd >= game_date:
            continue
        if str(g.get("homeTeamId")) != team_id and str(g.get("awayTeamId")) != team_id:
            continue
        if gd == yest: b2b = True
        if d3_start <= gd < game_date: recent += 1
    return b2b, recent >= 2


def expected_goals(hid: str, aid: str, mdata: dict[str, Any], h_adj: dict[str, Any], a_adj: dict[str, Any],
                   h_b2b: bool, a_b2b: bool, h_3in4: bool, a_3in4: bool, cal: dict[str, Any]) -> tuple[float, float]:
    mu = mdata["mu_reg"] * float(cal.get("goal_scale", 1.0))
    ha = float(cal.get("home_adv", 0.065))
    h, a = mdata["teams"][hid], mdata["teams"][aid]
    lam_h = mu * h["att_home"] * a["def_away"] * math.exp(
        ha + h_adj["off_adj"] + a_adj["goalie_adj"] - B2B_OFF * h_b2b + B2B_DEF * a_b2b - THREE_IN_FOUR * h_3in4 + THREE_IN_FOUR * a_3in4
    )
    lam_a = mu * a["att_away"] * h["def_home"] * math.exp(
        -ha + a_adj["off_adj"] + h_adj["goalie_adj"] - B2B_OFF * a_b2b + B2B_DEF * h_b2b - THREE_IN_FOUR * a_3in4 + THREE_IN_FOUR * h_3in4
    )
    return max(0.5, lam_h), max(0.5, lam_a)


def compute_markets(lam_h: float, lam_a: float, draw_boost: float = 1.26) -> dict[str, Any]:
    grid, norm = [], 0.0
    for i in range(MAX_GOALS + 1):
        pi, row = poisson(i, lam_h), []
        for j in range(MAX_GOALS + 1):
            p = pi * poisson(j, lam_a) * (draw_boost if i == j else 1.0)
            row.append(p); norm += p
        grid.append(row)
    p1 = px = p2 = ov55 = un55 = 0.0
    for i, row in enumerate(grid):
        for j, rp in enumerate(row):
            p = rp / norm
            if i > j: p1 += p
            elif i == j: px += p
            else: p2 += p
            tot_ot = i + j + (1 if i == j else 0)
            if tot_ot > 5.5: ov55 += p
            else: un55 += p
    p_ot_h = 0.5 + 0.45 * ((lam_h / (lam_h + lam_a)) - 0.5)
    return {"1": p1, "X": px, "2": p2, "ML_H": p1 + px * p_ot_h, "ML_A": p2 + px * (1.0 - p_ot_h), "OV55": ov55, "UN55": un55}


def min_loro(p: float, edge: float = 0.03) -> float:
    return (1.0 + edge) / p if p > 1e-6 else 99.0


def grade_prediction(pred: dict[str, Any], hr: int, ar: int, is_ot_so: bool) -> dict[str, Any]:
    y_h = 1.0 if hr > ar else 0.0
    p_h = min(0.99, max(0.01, float(pred["p_ml_home"])))
    reg_tot = hr + ar - (1 if is_ot_so and abs(hr - ar) == 1 else 0)
    return {
        "gameId": pred["gameId"], "date": pred["date"], "match": pred["match"],
        "pred_xg_h": pred["lam_h"], "pred_xg_a": pred["lam_a"],
        "actual_h": hr, "actual_a": ar, "reg_total": reg_tot,
        "p_ml_home": round(p_h, 4), "actual_home_win": int(y_h),
        "brier_ml": round((p_h - y_h) ** 2, 4),
    }


def maybe_recalibrate(eval_log: list[dict[str, Any]], cal: dict[str, Any]) -> tuple[dict[str, Any], str | None]:
    c = {**DEFAULT_CALIBRATION, **(cal or {})}
    n = len(eval_log)
    if n < 30 or (n - int(c["last_calibrated_n"])) < 30:
        return c, None
    s = eval_log[-120:]
    m = len(s)
    ratio = (sum(x["reg_total"] for x in s) / m) / max(1.0, sum(x["pred_xg_h"] + x["pred_xg_a"] for x in s) / m)
    new_scale = round(max(0.92, min(1.08, c["goal_scale"] * (1.0 + 0.35 * (ratio - 1.0)))), 4)
    hw_diff = (sum(x["actual_home_win"] for x in s) - sum(x["p_ml_home"] for x in s)) / m
    new_ha = round(max(0.02, min(0.11, c["home_adv"] + 0.25 * hw_diff)), 4)
    out = {"home_adv": new_ha, "goal_scale": new_scale, "draw_boost": c["draw_boost"], "last_calibrated_n": n}
    return out, f"🔧 Modell wurde nach {n} Spielen automatisch nachkalibriert."


def load_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return default


def save_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def send_telegram(text: str, dry_run: bool = False) -> None:
    if dry_run:
        print("\n--- [DRY-RUN TELEGRAM] ---\n" + text + "\n--- [END] ---\n")
        return
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        print("WARN: TELEGRAM Secrets fehlen!\n" + text)
        return
    chunks, cur = [], ""
    for para in text.split("\n\n"):
        cand = f"{cur}\n\n{para}" if cur else para
        if len(cand) > 3800:
            if cur: chunks.append(cur)
            cur = para
        else:
            cur = cand
    if cur:
        chunks.append(cur)
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    for chunk in chunks:
        data = urllib.parse.urlencode({"chat_id": chat_id, "text": chunk, "parse_mode": "HTML", "disable_web_page_preview": "true"}).encode("utf-8")
        with urllib.request.urlopen(urllib.request.Request(url, data=data, method="POST"), timeout=15) as resp:
            body = json.loads(resp.read().decode("utf-8"))
            if not body.get("ok"):
                raise RuntimeError(f"Telegram Fehler: {body}")


def analyze_game_signal(
    g: dict[str, Any], ht: dict[str, Any], at: dict[str, Any],
    ha: dict[str, Any], aa: dict[str, Any],
    hb2b: bool, ab2b: bool, h34: bool, a34: bool,
    mk: dict[str, Any],
) -> tuple[bool, str]:
    hn, an = html.escape(ht["name"]), html.escape(at["name"])
    hs, as_ = html.escape(ht["shortName"]), html.escape(at["shortName"])
    reasons: list[str] = []
    want_home = want_away = want_over = False

    if ha["significant_backup"]:
        reasons.append(
            f"bei <b>{hn}</b> startet Backup-Goalie <b>{html.escape(ha['starter_name'])}</b> "
            f"({ha['sv_txt']}) statt Nr. 1 {html.escape(ha['primary_name'])}"
        )
        want_away = want_over = True
    if aa["significant_backup"]:
        reasons.append(
            f"bei <b>{an}</b> startet Backup-Goalie <b>{html.escape(aa['starter_name'])}</b> "
            f"({aa['sv_txt']}) statt Nr. 1 {html.escape(aa['primary_name'])}"
        )
        want_home = want_over = True

    if ha["topscorer_missing"] or len(ha["missing_stars"]) >= 2:
        reasons.append(f"bei {hn} fehlen wichtige Scorer ({html.escape(', '.join(ha['missing_stars']))})")
        want_away = True
    if aa["topscorer_missing"] or len(aa["missing_stars"]) >= 2:
        reasons.append(f"bei {an} fehlen wichtige Scorer ({html.escape(', '.join(aa['missing_stars']))})")
        want_home = True

    if hb2b and not ab2b:
        reasons.append(f"{hn} hat gestern schon gespielt (Back-to-Back), während {an} ausgeruht ist")
        want_away = True
    elif ab2b and not hb2b:
        reasons.append(f"{an} hat gestern schon gespielt (Back-to-Back), während {hn} ausgeruht ist")
        want_home = True
    elif h34 and not a34 and (ha["significant_backup"] or ha["missing_stars"]):
        reasons.append(f"{hn} steckt im 3-Spiele-in-4-Tagen-Programm")
    elif a34 and not h34 and (aa["significant_backup"] or aa["missing_stars"]):
        reasons.append(f"{an} steckt im 3-Spiele-in-4-Tagen-Programm")

    if reasons:
        focus: list[str] = []
        if want_home:
            focus.append(f"{hs} (H2H ab {min_loro(mk['ML_H']):.2f} / 1X2 ab {min_loro(mk['1']):.2f})")
        if want_away:
            focus.append(f"{as_} (H2H ab {min_loro(mk['ML_A']):.2f} / 1X2 ab {min_loro(mk['2']):.2f})")
        if want_over:
            focus.append(f"Über 5.5 ab {min_loro(mk['OV55']):.2f}")
        why = "; ".join(reasons)
        why = why[0].upper() + why[1:] + "."
        txt = (
            f"🚨 <b>{hn} vs. {an}</b> ({g['_time_ch']})\n"
            f"<b>Warum:</b> {why}\n"
            f"<b>Interessant auf LoRo:</b> {' · '.join(focus)}"
        )
        return True, txt

    if ha["confirmed"] and aa["confirmed"]:
        extra = ""
        if ha["missing_stars"]:
            extra = f" (es fehlt: {html.escape(', '.join(ha['missing_stars']))})"
        elif aa["missing_stars"]:
            extra = f" (es fehlt: {html.escape(', '.join(aa['missing_stars']))})"
        g_note = f"{html.escape(ha['starter_name'])} vs. {html.escape(aa['starter_name'])}, ruhig{extra}"
    else:
        g_note = "Aufstellungen noch nicht online"
    return False, f"• <b>{hs} vs. {as_}</b> ({g['_time_ch']}): {g_note}."


def _evaluate_game(
    g: dict[str, Any], used_date: str, all_games: list[dict[str, Any]],
    mdata: dict[str, Any], profiles: dict[str, Any], cal: dict[str, Any],
) -> dict[str, Any] | None:
    gid, hid, aid = str(g["gameId"]), str(g["homeTeamId"]), str(g["awayTeamId"])
    if hid not in mdata["teams"] or aid not in mdata["teams"]:
        return None
    detail = fetch_game_detail(gid)
    lu_h, lu_a = parse_lineup(detail.get("lineupHome")), parse_lineup(detail.get("lineupAway"))
    ha, aa = evaluate_lineup(hid, lu_h, profiles), evaluate_lineup(aid, lu_a, profiles)
    hb2b, h34 = detect_fatigue(hid, used_date, all_games)
    ab2b, a34 = detect_fatigue(aid, used_date, all_games)
    lh, la = expected_goals(hid, aid, mdata, ha, aa, hb2b, ab2b, h34, a34, cal)
    mk = compute_markets(lh, la, float(cal.get("draw_boost", 1.26)))
    ht, at = mdata["teams"][hid], mdata["teams"][aid]
    is_alert, text = analyze_game_signal(g, ht, at, ha, aa, hb2b, ab2b, h34, a34, mk)
    confirmed = lu_h["confirmed"] and lu_a["confirmed"]
    pred = {
        "gameId": gid, "date": used_date, "match": f"{ht['shortName']} vs {at['shortName']}",
        "lam_h": round(lh, 3), "lam_a": round(la, 3), "p_ml_home": round(mk["ML_H"], 4),
        "p_ov55": round(mk["OV55"], 4), "lineups_confirmed": confirmed,
    }
    return {"gid": gid, "confirmed": confirmed, "is_alert": is_alert, "text": text, "pred": pred}


def run_auto_pregame(now_ch: datetime, standings: list[dict[str, Any]], all_games: list[dict[str, Any]], dry_run: bool) -> None:
    today = now_ch.strftime("%Y-%m-%d")
    sent_log = load_json(SENT_LOG_FILE, {"pregame_alert": {}, "pregame_quiet_slot": {}, "postgame": {}})
    alert_sent = sent_log.setdefault("pregame_alert", {})
    quiet_slot_sent = sent_log.setdefault("pregame_quiet_slot", {})

    by_time: dict[str, list[dict[str, Any]]] = {}
    for g in all_games:
        if g["_date_ch"] != today or g.get("status") == "finished":
            continue
        mins = (g["_dt_ch"] - now_ch).total_seconds() / 60.0
        if PREGAME_MIN_BEFORE <= mins <= PREGAME_EARLY_WINDOW:
            by_time.setdefault(g["_time_ch"], []).append(g)

    if not by_time:
        print(f"Auto Pregame ({now_ch.strftime('%H:%M')} CH): kein Spiel im 2h15-Fenster.")
        return

    xg_cache = load_json(XG_CACHE_FILE, {})
    cal = load_json(CALIBRATION_FILE, DEFAULT_CALIBRATION)
    preds = load_json(PREDICTIONS_FILE, {})
    mdata = build_team_ratings(standings, all_games, xg_cache)
    profiles = build_roster_profiles(fetch_players(current_nl_season(now_ch)))
    d_fmt = datetime.strptime(today, "%Y-%m-%d").strftime("%d.%m.%Y")
    now_iso = now_ch.isoformat(timespec="seconds")
    dirty_state = False

    for time_ch, slot_games in sorted(by_time.items()):
        slot_key = f"{today}_{time_ch}"
        mins_left = (slot_games[0]["_dt_ch"] - now_ch).total_seconds() / 60.0
        at_deadline = mins_left <= PREGAME_DEADLINE

        unalerted = [g for g in slot_games if str(g["gameId"]) not in alert_sent]
        if not unalerted and slot_key in quiet_slot_sent:
            continue

        new_alerts: list[tuple[str, str]] = []
        quiet_lines: list[str] = []
        pending_count = 0
        had_earlier_alert = len(unalerted) < len(slot_games)

        for g in unalerted:
            res = _evaluate_game(g, today, all_games, mdata, profiles, cal)
            if not res:
                continue
            preds[res["gid"]] = res["pred"]
            dirty_state = True
            if res["confirmed"]:
                if res["is_alert"]:
                    new_alerts.append((res["gid"], res["text"]))
                else:
                    quiet_lines.append(res["text"])
            else:
                pending_count += 1
                if at_deadline:
                    if res["is_alert"]:
                        new_alerts.append((res["gid"], res["text"]))
                    else:
                        quiet_lines.append(res["text"])

        slot_complete = (pending_count == 0) or at_deadline
        send_quiet_now = slot_complete and (slot_key not in quiet_slot_sent) and bool(quiet_lines)

        if new_alerts:
            parts = [
                f"📣 <b>NL Alarm ({d_fmt}, {time_ch}) — Bitte LoRo-Quoten senden!</b>\n"
                f"Bei {len(new_alerts)} Spiel(en) gibt es sofort ein echtes Signal:"
            ]
            parts.extend(txt for _, txt in new_alerts)
            if send_quiet_now:
                parts.append("<b>Rest ruhig (kein Screenshot nötig):</b>\n" + "\n".join(quiet_lines))
            elif pending_count > 0:
                parts.append(f"<i>({pending_count} weitere Aufstellung(en) für {time_ch} noch offen — ich melde mich, sobald sie da sind.)</i>")
            send_telegram("\n\n".join(parts), dry_run=dry_run)
            for gid, _ in new_alerts:
                alert_sent[gid] = now_iso
            if send_quiet_now:
                quiet_slot_sent[slot_key] = now_iso
            dirty_state = True
        elif send_quiet_now:
            if had_earlier_alert:
                msg = (
                    f"✅ <b>Restliche {time_ch}-Spiele ({d_fmt}) ruhig</b>\n"
                    f"Keine weiteren Auffälligkeiten — kein weiterer Screenshot nötig:\n\n" + "\n".join(quiet_lines)
                )
            else:
                msg = (
                    f"😴 <b>NL Check ({d_fmt}, {time_ch}) — Kein Screenshot nötig</b>\n"
                    f"Alle Aufstellungen sind geprüft: keine schwachen Backup-Goalies, keine Star-Ausfälle, kein Back-to-Back.\n\n"
                    + "\n".join(quiet_lines)
                )
            send_telegram(msg, dry_run=dry_run)
            quiet_slot_sent[slot_key] = now_iso
            dirty_state = True
        else:
            print(f"Slot {slot_key} ({now_ch.strftime('%H:%M')} CH): {pending_count} Aufstellung(en) noch offen, warte noch.")

    if dirty_state and not dry_run:
        save_json(PREDICTIONS_FILE, preds)
        save_json(SENT_LOG_FILE, sent_log)


def run_manual_pregame(selected: list[dict[str, Any]], used_date: str, standings: list[dict[str, Any]],
                       all_games: list[dict[str, Any]], dry_run: bool) -> None:
    xg_cache = load_json(XG_CACHE_FILE, {})
    cal = load_json(CALIBRATION_FILE, DEFAULT_CALIBRATION)
    preds = load_json(PREDICTIONS_FILE, {})
    mdata = build_team_ratings(standings, all_games, xg_cache)
    profiles = build_roster_profiles(fetch_players(current_nl_season()))

    alerts, quiets = [], []
    for g in selected:
        res = _evaluate_game(g, used_date, all_games, mdata, profiles, cal)
        if not res:
            continue
        preds[res["gid"]] = res["pred"]
        if res["is_alert"]:
            alerts.append(res["text"])
        else:
            quiets.append(res["text"])

    if not alerts and not quiets:
        return
    d_fmt = datetime.strptime(used_date, "%Y-%m-%d").strftime("%d.%m.%Y")
    if alerts:
        parts = [f"📣 <b>NL Check ({d_fmt}) — Bitte LoRo-Quoten senden!</b>"] + alerts
        if quiets:
            parts.append("<b>Rest ruhig (kein Screenshot nötig):</b>\n" + "\n".join(quiets))
        msg = "\n\n".join(parts)
    else:
        msg = (
            f"😴 <b>NL Check ({d_fmt}) — Kein Screenshot nötig</b>\n"
            f"Keine schwachen Backup-Goalies, keine Star-Ausfälle, kein Back-to-Back.\n\n" + "\n".join(quiets)
        )
    send_telegram(msg, dry_run=dry_run)
    if not dry_run:
        save_json(PREDICTIONS_FILE, preds)


def run_postgame_date(target_date: str, day_games: list[dict[str, Any]], dry_run: bool, mark_sent: bool) -> None:
    xg_cache = load_json(XG_CACHE_FILE, {})
    preds = load_json(PREDICTIONS_FILE, {})
    eval_log = load_json(EVAL_LOG_FILE, [])
    cal = load_json(CALIBRATION_FILE, DEFAULT_CALIBRATION)
    sent_log = load_json(SENT_LOG_FILE, {"pregame_alert": {}, "pregame_quiet_slot": {}, "postgame": {}})

    finished = [g for g in day_games if g.get("status") == "finished"]
    if not finished:
        return
    graded_ids = {str(x["gameId"]) for x in eval_log}
    lines = []
    for g in finished:
        gid = str(g["gameId"])
        hr, ar = int(g["homeTeamResult"]), int(g["awayTeamResult"])
        ot_tag = " n.P." if g.get("isShootout") else (" n.V." if g.get("isOvertime") else "")
        is_ot = bool(g.get("isOvertime") or g.get("isShootout"))
        if gid not in xg_cache:
            h_xg, a_xg = extract_game_xg(fetch_game_detail(gid))
            if h_xg is not None and a_xg is not None:
                xg_cache[gid] = {"date": target_date, "home": g["homeTeamShortName"], "away": g["awayTeamShortName"], "home_xg": h_xg, "away_xg": a_xg}
        else:
            h_xg, a_xg = xg_cache[gid].get("home_xg"), xg_cache[gid].get("away_xg")
        xg_txt = f" (xG {h_xg:.1f}:{a_xg:.1f})" if (h_xg is not None and a_xg is not None) else ""
        pred = preds.get(gid)
        if pred and gid not in graded_ids:
            eval_log.append(grade_prediction(pred, hr, ar, is_ot))
            graded_ids.add(gid)
        lines.append(f"• <b>{html.escape(g['homeTeamShortName'])} {hr}:{ar} {html.escape(g['awayTeamShortName'])}</b>{ot_tag}{xg_txt}")

    new_cal, cal_note = maybe_recalibrate(eval_log, cal)
    d_fmt = datetime.strptime(target_date, "%Y-%m-%d").strftime("%d.%m.%Y")
    footer = f"Alle Spiele sind durch — xG-Daten wurden gespeichert ({len(xg_cache)} Spiele in der Datenbank)."
    if eval_log:
        n = len(eval_log)
        hits = sum(1 for x in eval_log if (x["p_ml_home"] >= 0.5) == (x["actual_home_win"] == 1))
        footer += f"\nModell-Bilanz bisher: {hits}/{n} richtig ({hits/n*100:.0f}%)."
    if cal_note:
        footer += f"\n{cal_note}"
    send_telegram(f"🌙 <b>NL Abend-Update ({d_fmt})</b>\n\n" + "\n".join(lines) + "\n\n" + footer, dry_run=dry_run)
    if not dry_run:
        save_json(XG_CACHE_FILE, xg_cache)
        save_json(EVAL_LOG_FILE, eval_log)
        save_json(CALIBRATION_FILE, new_cal)
        if mark_sent:
            sent_log.setdefault("postgame", {})[target_date] = datetime.now(TZ_CH).isoformat(timespec="seconds")
            save_json(SENT_LOG_FILE, sent_log)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["auto", "pregame", "postgame", "test"], required=True)
    parser.add_argument("--date", help="YYYY-MM-DD (optional)")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    now_ch = datetime.now(TZ_CH)
    season = current_nl_season(now_ch)
    standings = fetch_standings(season)
    nl_ids = {str(t["teamId"]) for t in standings}
    all_games = fetch_games(season, nl_ids)

    if args.mode == "auto":
        run_auto_pregame(now_ch, standings, all_games, args.dry_run)
        sent_log = load_json(SENT_LOG_FILE, {"postgame": {}})
        today = now_ch.strftime("%Y-%m-%d")
        yest = (now_ch.date() - timedelta(days=1)).strftime("%Y-%m-%d")
        for chk in (yest, today):
            if chk in sent_log.get("postgame", {}):
                continue
            dg = [g for g in all_games if g["_date_ch"] == chk]
            if dg and any(g.get("status") == "finished" for g in dg) and all(
                g.get("status") == "finished" or g.get("baseStatus") in ("finished", "canceled") for g in dg
            ):
                run_postgame_date(chk, dg, args.dry_run, mark_sent=True)
        return 0

    target = args.date or now_ch.strftime("%Y-%m-%d")
    if args.mode in ("pregame", "test"):
        sel = [g for g in all_games if g["_date_ch"] == target]
        used = target
        if not sel and args.mode == "test":
            up = [g for g in all_games if g["_date_ch"] >= target and g.get("status") != "finished"]
            if up:
                used = up[0]["_date_ch"]
                sel = [g for g in up if g["_date_ch"] == used]
        if sel:
            run_manual_pregame(sel, used, standings, all_games, args.dry_run)
    elif args.mode == "postgame":
        run_postgame_date(target, [g for g in all_games if g["_date_ch"] == target], args.dry_run, mark_sent=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
