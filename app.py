import html
import io
import itertools
import os
import re
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import requests
import streamlit as st
from scipy.stats import poisson

st.set_page_config(page_title="Quant Football Engine", layout="wide")

# Soft Light Theme + Hover Effects + Football Cursor + Kick-to-Net Reload Overlay
st.markdown(
    """
    <style>
      .stApp {
        background: linear-gradient(135deg, #f8fafc 0%, #eef2f7 50%, #e6edf5 100%);
        color: #0f172a;
        cursor: url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' width='24' height='24' viewBox='0 0 24 24'><text y='19' font-size='18'>⚽</text></svg>") 10 10, auto;
      }

      button, a, select, input[type="checkbox"], input[type="radio"],
      [data-baseweb="select"], [data-testid="stNumberInput"] button,
      [role="button"], label {
        cursor: url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' width='24' height='24' viewBox='0 0 24 24'><text y='19' font-size='18'>⚽</text></svg>") 10 10, pointer !important;
      }

      [data-testid="stHeader"] {
        background: rgba(248, 250, 252, 0.88);
        backdrop-filter: blur(8px);
      }

      h1, h2, h3, label, .stMarkdown, .stCaption, [data-testid="stMetricLabel"] {
        color: #0f172a !important;
      }

      code {
        background: #e2e8f0 !important;
        color: #0f172a !important;
        border-radius: 5px;
        padding: 2px 6px;
      }

      .stButton > button {
        background: #ffffff !important;
        color: #0f172a !important;
        border: 1px solid #cbd5e1 !important;
        border-radius: 10px !important;
        font-weight: 600 !important;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.06);
        transition: all 0.2s ease !important;
      }
      .stButton > button:hover {
        background: #0f172a !important;
        color: #ffffff !important;
        border-color: #0f172a !important;
        transform: translateY(-2px);
        box-shadow: 0 8px 18px rgba(15, 23, 42, 0.16);
      }
      .stButton > button:active {
        transform: translateY(0px);
      }

      [data-baseweb="input"], [data-baseweb="select"] > div {
        transition: all 0.2s ease !important;
        border-radius: 8px !important;
      }
      [data-baseweb="input"]:hover, [data-baseweb="select"] > div:hover {
        border-color: #38bdf8 !important;
        box-shadow: 0 0 0 3px rgba(56, 189, 248, 0.15) !important;
      }
      div[data-testid="stCheckbox"] label:hover,
      div[data-testid="stRadio"] label:hover {
        background: rgba(14, 165, 233, 0.08);
        border-radius: 8px;
        padding-left: 4px;
        padding-right: 6px;
        transition: background 0.15s ease;
      }

      .qfe-table-wrap {
        overflow: auto;
        border: 1px solid #cbd5e1;
        border-radius: 12px;
        background: #ffffff;
        box-shadow: 0 6px 20px rgba(15, 23, 42, 0.06);
      }
      table.qfe-table {
        width: 100%;
        border-collapse: collapse;
        font-size: 0.875rem;
        color: #1e293b;
      }
      table.qfe-table thead tr {
        position: sticky;
        top: 0;
        background: #f1f5f9;
        border-bottom: 1px solid #cbd5e1;
        text-align: left;
        z-index: 2;
      }
      table.qfe-table th {
        padding: 0.65rem 0.75rem;
        font-weight: 600;
        color: #0f172a;
        white-space: nowrap;
      }
      table.qfe-table td {
        padding: 0.55rem 0.75rem;
        border-bottom: 1px solid #e2e8f0;
        white-space: nowrap;
      }
      table.qfe-table tbody tr {
        transition: background 0.15s ease;
      }
      table.qfe-table tbody tr:hover {
        background: #e0f2fe;
      }

      .badge-pass {
        display: inline-block;
        padding: 2px 9px;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 600;
        background: #dcfce7;
        color: #166534;
        border: 1px solid #86efac;
      }
      .badge-watch {
        display: inline-block;
        padding: 2px 9px;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 600;
        background: #fef3c7;
        color: #92400e;
        border: 1px solid #fcd34d;
      }
      .badge-nobet {
        display: inline-block;
        padding: 2px 9px;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 600;
        background: #ffe4e6;
        color: #9f1239;
        border: 1px solid #fda4af;
      }
      .league-pill {
        display: inline-block;
        padding: 2px 7px;
        border-radius: 6px;
        font-size: 0.75rem;
        font-weight: 700;
        background: #e0f2fe;
        color: #0369a1;
        border: 1px solid #bae6fd;
      }

      #qfe-intro-overlay {
        position: fixed;
        inset: 0;
        z-index: 99999;
        background: linear-gradient(135deg, #f8fafc 0%, #e6edf5 100%);
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        pointer-events: none;
        animation: qfeFadeOut 0.5s ease 1.9s forwards;
      }
      @keyframes qfeFadeOut {
        to { opacity: 0; visibility: hidden; }
      }
      .kick-leg {
        transform-origin: 65px 108px;
        animation: legSwing 0.55s cubic-bezier(0.25, 0.8, 0.25, 1) 0.25s forwards;
      }
      @keyframes legSwing {
        0%   { transform: rotate(0deg); }
        40%  { transform: rotate(-28deg); }
        100% { transform: rotate(36deg); }
      }
      .ball-flight {
        animation: ballToNet 0.95s cubic-bezier(0.2, 0.75, 0.3, 1) 0.55s forwards;
      }
      @keyframes ballToNet {
        0%   { transform: translate(0px, 0px) scale(1); }
        55%  { transform: translate(115px, -52px) scale(0.95); }
        100% { transform: translate(195px, -28px) scale(0.82); }
      }
      .net-shake {
        transform-origin: 280px 90px;
        animation: shakeNet 0.35s ease 1.42s 1;
      }
      @keyframes shakeNet {
        0%   { transform: translateX(0); }
        30%  { transform: translateX(6px); }
        65%  { transform: translateX(-3px); }
        100% { transform: translateX(0); }
      }
      .qfe-credit {
        margin-top: 12px;
        font-family: system-ui, -apple-system, sans-serif;
        font-size: 0.95rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: #0f172a;
      }
      .qfe-credit span {
        color: #0284c7;
      }
      .qfe-footer {
        margin-top: 2rem;
        padding: 14px 0 6px 0;
        text-align: center;
        font-size: 0.85rem;
        color: #475569;
        border-top: 1px solid #cbd5e1;
      }
      .qfe-footer strong {
        color: #0284c7;
      }
    </style>

    <div id="qfe-intro-overlay">
      <svg width="320" height="170" viewBox="0 0 320 170" fill="none" xmlns="http://www.w3.org/2000/svg">
        <line x1="20" y1="142" x2="300" y2="142" stroke="#16a34a" stroke-width="4" stroke-linecap="round"/>
        <g class="net-shake">
          <path d="M250 142 L250 58 L295 58 L302 142" stroke="#0f172a" stroke-width="3.5" fill="rgba(226,232,240,0.45)"/>
          <line x1="262" y1="58" x2="262" y2="142" stroke="#94a3b8" stroke-width="1"/>
          <line x1="274" y1="58" x2="274" y2="142" stroke="#94a3b8" stroke-width="1"/>
          <line x1="286" y1="58" x2="286" y2="142" stroke="#94a3b8" stroke-width="1"/>
          <line x1="250" y1="78" x2="296" y2="78" stroke="#94a3b8" stroke-width="1"/>
          <line x1="250" y1="98" x2="298" y2="98" stroke="#94a3b8" stroke-width="1"/>
          <line x1="250" y1="118" x2="300" y2="118" stroke="#94a3b8" stroke-width="1"/>
        </g>
        <circle cx="65" cy="64" r="10" fill="#0f172a"/>
        <line x1="65" y1="74" x2="65" y2="108" stroke="#0f172a" stroke-width="5" stroke-linecap="round"/>
        <line x1="65" y1="84" x2="48" y2="96" stroke="#0f172a" stroke-width="4" stroke-linecap="round"/>
        <line x1="65" y1="84" x2="82" y2="92" stroke="#0f172a" stroke-width="4" stroke-linecap="round"/>
        <line x1="65" y1="108" x2="54" y2="140" stroke="#0f172a" stroke-width="4.5" stroke-linecap="round"/>
        <g class="kick-leg">
          <line x1="65" y1="108" x2="78" y2="136" stroke="#0284c7" stroke-width="4.5" stroke-linecap="round"/>
        </g>
        <g class="ball-flight">
          <circle cx="88" cy="133" r="8" fill="#ffffff" stroke="#0f172a" stroke-width="2"/>
          <circle cx="88" cy="133" r="2.5" fill="#0f172a"/>
        </g>
      </svg>
      <div class="qfe-credit">Quant Football Engine &middot; Made by <span>Sameer</span></div>
    </div>
    """,
    unsafe_allow_html=True,
)

SEASON_CODE = "2627"
BASE_URL = f"https://www.football-data.co.uk/mmz4281/{SEASON_CODE}"
APININJAS_BASE_URL = "https://api.api-ninjas.com/v1"
LOCAL_FIXTURES_CSV = "fixtures.csv"

FOOTBALL_DATA_TOKEN = st.secrets.get("FOOTBALL_DATA_TOKEN", os.getenv("FOOTBALL_DATA_TOKEN", ""))
APININJAS_KEY = st.secrets.get("APININJAS_KEY", os.getenv("APININJAS_KEY", ""))
GEMINI_API_KEY = st.secrets.get("GEMINI_API_KEY", os.getenv("GEMINI_API_KEY", ""))

FD_COMP_MAP = {
    "PL": "E0",
    "PD": "SP1",
    "SA": "I1",
    "SB": "I2",
    "PPL": "P1",
    "ELC": "E1",
}

APININJAS_LEAGUE_NAMES = {
    "E0": "epl",
    "E1": "championship",
    "SP1": "laliga",
    "SP2": "laliga2",
    "I1": "seriea",
    "I2": "serieb",
    "SC0": "scottishpremiership",
    "P1": "primeiraliga",
}

LEAGUE_SHORT = {
    "E0": "EPL",
    "E1": "EFL",
    "SP1": "LIGA",
    "SP2": "SEG",
    "I1": "SA",
    "I2": "SB",
    "SC0": "SC0",
    "P1": "P1",
}

TIER1_DIVS = {
    "SP1": "Spanish La Liga",
    "I1": "Italian Serie A",
    "E0": "English Premier League",
}
TIER2_DIVS = {
    "SP2": "Spanish Segunda División",
    "I2": "Italian Serie B",
    "E1": "EFL Championship",
}
SCOTTISH_DIVS = {
    "SC0": "Scottish Premiership",
}
TIER3_DIVS = {
    "P1": "Portuguese Primeira Liga",
}

TEMPO_WHITELIST = {"SP1", "SP2", "I1", "I2", "SC0", "P1", "E1"}
BLOCKED_TEMPO_DIVS = {"E0"}
MAX_BLOWOUT_LEGS_PER_DOUBLE = 1

ROLLING_WINDOW = 10
MIN_TEAM_SAMPLE = 3
SPARSE_SLATE_THRESHOLD = 5
CONV_WINDOW = 3
MIN_SHOTS_FOR_CONV = 15
MAX_AWAY_XG_SHARE = 0.40
MIN_HOME_XG_SHARE = 0.60
MAX_CONVERSION = 0.22
MIN_DOMINANCE_DIFF = 0.90
MAX_LOW_VAR_XG = 1.90
MAX_HOME_XGA = 1.00
MIN_TOP2_DENSITY = 25.0
MIN_JOINT_DOUBLE_PCT = 7.0
RHO = -0.11
MIN_PAIRED_GAMES = 2

WATCHLIST_MAX_COMBINED_XG = 2.20
WATCHLIST_MIN_DENSITY = 25.0
MAX_TIER3_COMBINED_XG = 3.00
TIER3_XG_GRACE_BUFFER = 0.15  # allows up to 3.15 if no other rules fail
WATCHLIST_MIN_AWAY_SHARE = 0.35
WATCHLIST_MAX_AWAY_SHARE = 0.60

LIVE_STATUSES = {"IN_PLAY", "PAUSED", "LIVE"}

DOUBLE_COMBO_WEIGHTS = {
    "P+P": 0.44,
    "P+S": 0.28,
    "S+P": 0.16,
    "S+S": 0.12,
}

ODDS_COLS = ["PSH", "PSD", "PSA", "B365H", "B365D", "B365A"]

TEAM_ALIASES = {
    "afc bournemouth": "bournemouth",
    "brighton hove albion": "brighton",
    "brighton and hove albion": "brighton",
    "wolverhampton wanderers": "wolves",
    "nottingham forest": "nottm forest",
    "nottm forest": "nottm forest",
    "tottenham hotspur": "tottenham",
    "manchester united": "man united",
    "manchester city": "man city",
    "newcastle united": "newcastle",
    "west ham united": "west ham",
    "leicester city": "leicester",
    "ipswich town": "ipswich",
    "coventry city": "coventry",
    "sunderland afc": "sunderland",
    "sheffield united": "sheffield utd",
    "sheffield wednesday": "sheffield wed",
    "queens park rangers": "qpr",
    "preston north end": "preston",
    "west bromwich albion": "west brom",
    "atletico madrid": "ath madrid",
    "athletic club": "ath bilbao",
    "real betis balompie": "betis",
    "rc celta de vigo": "celta",
    "deportivo alaves": "alaves",
    "rcd espanyol": "espanol",
    "rcd mallorca": "mallorca",
    "rayo vallecano": "rayo vallecano",
    "real sociedad de futbol": "sociedad",
    "real valladolid cf": "valladolid",
    "internazionale": "inter",
    "fc internazionale milano": "inter",
    "ac milan": "milan",
    "as roma": "roma",
    "ss lazio": "lazio",
    "ssc napoli": "napoli",
    "hellas verona": "verona",
    "sporting cp": "sporting lisbon",
    "sporting clube de portugal": "sporting lisbon",
    "sl benfica": "benfica",
    "fc porto": "porto",
    "gd estoril praia": "estoril",
    "fc alverca": "alverca",
    "vitoria sc": "guimaraes",
    "gil vicente fc": "gil vicente",
    "casa pia ac": "casa pia",
    "cf estrela da amadora": "estrela",
    "heart of midlothian": "hearts",
    "hibernian fc": "hibernian",
    "celtic fc": "celtic",
    "rangers fc": "rangers",
    "st mirren": "st mirren",
    "st johnstone": "st johnstone",
    "dundee united": "dundee utd",
}


def normalize_team_name(name: str) -> str:
    if not isinstance(name, str) or not name.strip():
        return ""
    s = name.lower().strip()
    s = s.replace("&", " and ").replace("'", "").replace(".", "")
    s = re.sub(r"\b(fc|afc|cf|sc|ac|as|ss|rcd|ud|cd|sd|fk|sv|calcio|de|del|la|las|los)\b", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return TEAM_ALIASES.get(s, s)


def format_kickoff_with_date(date_str: str, kickoff_str: str) -> str:
    parsed = pd.to_datetime(date_str, errors="coerce")
    date_part = parsed.strftime("%d/%m") if pd.notna(parsed) else str(date_str or "")
    ko_part = str(kickoff_str or "TBD").strip()
    if not date_part:
        return ko_part
    if not ko_part or ko_part.upper() == "TBD":
        return f"{date_part} TBD"
    return f"{date_part} {ko_part}"


def format_kickoff_split_html(date_str: str, kickoff_str: str) -> str:
    parsed = pd.to_datetime(date_str, errors="coerce")
    date_part = parsed.strftime("%d/%m") if pd.notna(parsed) else str(date_str or "")
    ko_part = str(kickoff_str or "TBD").strip() or "TBD"
    return (
        "<div style='display:flex;justify-content:space-between;gap:12px;"
        "min-width:100px;font-variant-numeric:tabular-nums;'>"
        f"<span>{html.escape(date_part)}</span>"
        f"<span style='color:#64748b;'>{html.escape(ko_part)}</span>"
        "</div>"
    )


def extract_actual_score(status: str, score_obj: dict | None) -> str:
    if not isinstance(score_obj, dict):
        return ""
    ft = score_obj.get("fullTime") or {}
    ht = score_obj.get("halfTime") or {}
    h_ft, a_ft = ft.get("home"), ft.get("away")
    h_ht, a_ht = ht.get("home"), ht.get("away")

    norm_status = str(status or "").upper()
    if norm_status == "FINISHED" and h_ft is not None and a_ft is not None:
        return f"{int(h_ft)}-{int(a_ft)}"
    if norm_status in LIVE_STATUSES:
        if h_ft is not None and a_ft is not None:
            suffix = " HT" if norm_status == "PAUSED" else ""
            return f"{int(h_ft)}-{int(a_ft)}{suffix}"
        if h_ht is not None and a_ht is not None:
            return f"{int(h_ht)}-{int(a_ht)} HT"
    return ""


def format_score_with_result(p_score: str, s_score: str, status: str, actual_score: str) -> str:
    base = f"{p_score} / {s_score}"
    norm_status = str(status or "").upper()
    if norm_status in LIVE_STATUSES:
        live_txt = actual_score if actual_score else "LIVE"
        return f"🔴 {live_txt}  ({base})"
    if norm_status == "FINISHED" and actual_score:
        clean_ft = str(actual_score).strip()
        if clean_ft == str(p_score).strip():
            return f"{base}  (FT: {clean_ft}) ✅"
        if clean_ft == str(s_score).strip():
            return f"{base}  (FT: {clean_ft}) ✔\ufe0e"
        return f"{base}  (FT: {clean_ft})"
    return base


def classify_double_outcome(leg1: pd.Series, leg2: pd.Series) -> str:
    s1 = str(leg1.get("ActualScore") or "").strip()
    s2 = str(leg2.get("ActualScore") or "").strip()
    st1 = str(leg1.get("Status") or "").upper()
    st2 = str(leg2.get("Status") or "").upper()

    if st1 != "FINISHED" or st2 != "FINISHED" or not s1 or not s2:
        return "Pending / Live"

    h1 = "P" if s1 == leg1.get("p_score") else ("S" if s1 == leg1.get("s_score") else None)
    h2 = "P" if s2 == leg2.get("p_score") else ("S" if s2 == leg2.get("s_score") else None)

    if h1 and h2:
        return f"DOUBLE HIT ({h1} + {h2})"
    if s1 == leg1.get("p_score") or s2 == leg2.get("p_score"):
        return "Single Cover Save"
    if h1 or h2:
        return "Partial (Secondary Only — Miss)"
    return "Dual-Leg Wipeout"


def fetch_csv(url: str) -> pd.DataFrame:
    headers = {"User-Agent": "Mozilla/5.0"}
    r = requests.get(url, headers=headers, timeout=20)
    r.raise_for_status()
    return pd.read_csv(io.StringIO(r.text), encoding="latin1")


def implied_probs_from_row(row: pd.Series) -> dict:
    for h_col, d_col, a_col, prefix in [
        ("PSH", "PSD", "PSA", "pinnacle"),
        ("B365H", "B365D", "B365A", "b365"),
    ]:
        h_odds = row.get(h_col)
        d_odds = row.get(d_col)
        a_odds = row.get(a_col)
        if pd.notna(h_odds) and pd.notna(d_odds) and pd.notna(a_odds) and min(h_odds, d_odds, a_odds) > 1.0:
            inv_h, inv_d, inv_a = 1.0 / h_odds, 1.0 / d_odds, 1.0 / a_odds
            overround = inv_h + inv_d + inv_a
            return {
                "odds_source": prefix,
                "imp_h": round((inv_h / overround) * 100, 1),
                "imp_d": round((inv_d / overround) * 100, 1),
                "imp_a": round((inv_a / overround) * 100, 1),
            }
    return {"odds_source": "none", "imp_h": np.nan, "imp_d": np.nan, "imp_a": np.nan}


@st.cache_data(ttl=3600, show_spinner=False)
def load_all_history(div_items: tuple[tuple[str, str], ...]) -> pd.DataFrame:
    frames = []
    for code, name in div_items:
        try:
            df = fetch_csv(f"{BASE_URL}/{code}.csv")
            df = df.dropna(subset=["HomeTeam", "AwayTeam", "FTHG", "FTAG"]).copy()
            df["Div"] = code
            df["League"] = LEAGUE_SHORT.get(code, code)
            df["ParsedDate"] = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce")
            df["HomeNorm"] = df["HomeTeam"].map(normalize_team_name)
            df["AwayNorm"] = df["AwayTeam"].map(normalize_team_name)
            for c in ["HS", "AS", *ODDS_COLS]:
                if c not in df.columns:
                    df[c] = np.nan
            frames.append(df)
        except Exception:
            continue
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True).sort_values("ParsedDate")


def load_local_fixtures(date_from: str, date_to: str, active_divs: dict) -> pd.DataFrame:
    if not os.path.exists(LOCAL_FIXTURES_CSV):
        return pd.DataFrame()
    try:
        df = pd.read_csv(LOCAL_FIXTURES_CSV, encoding="latin1")
        if "Div" not in df.columns or "Date" not in df.columns:
            return pd.DataFrame()
        df["ParsedDate"] = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce")
        start = pd.to_datetime(date_from)
        end = pd.to_datetime(date_to)
        mask = df["Div"].isin(active_divs.keys()) & df["ParsedDate"].between(start, end)
        sub = df[mask].copy()
        if sub.empty:
            return pd.DataFrame()
        sub["League"] = sub["Div"].map(lambda c: LEAGUE_SHORT.get(c, c))
        sub["Date"] = sub["ParsedDate"].dt.strftime("%Y-%m-%d")
        sub["KickOff"] = sub.get("Time", "TBD")
        sub["Status"] = sub.get("Status", "CSV_SCHEDULED")
        if {"FTHG", "FTAG"}.issubset(sub.columns):
            sub["ActualScore"] = sub.apply(
                lambda r: f"{int(r['FTHG'])}-{int(r['FTAG'])}"
                if pd.notna(r.get("FTHG")) and pd.notna(r.get("FTAG"))
                else "",
                axis=1,
            )
        else:
            sub["ActualScore"] = ""
        return sub[["Div", "League", "Date", "KickOff", "ParsedDate", "HomeTeam", "AwayTeam", "Status", "ActualScore"]]
    except Exception:
        return pd.DataFrame()


@st.cache_data(ttl=900, show_spinner=False)
def fetch_apininjas_fixtures(
    date_from: str,
    date_to: str,
    div_items: tuple[tuple[str, str], ...],
    api_key: str,
) -> tuple[pd.DataFrame, list[str], str, int | None]:
    if not api_key or not div_items:
        return pd.DataFrame(), [], "", None

    active_divs = dict(div_items)
    headers = {"X-Api-Key": api_key}
    rows = []
    codes = []
    errors = []
    last_status = None

    date_list = pd.date_range(date_from, date_to).strftime("%Y-%m-%d").tolist()

    for div in active_divs:
        league_slug = APININJAS_LEAGUE_NAMES.get(div)
        if not league_slug:
            continue
        for d_str in date_list:
            try:
                r = requests.get(
                    f"{APININJAS_BASE_URL}/soccermatches",
                    headers=headers,
                    params={"league": league_slug, "date": d_str},
                    timeout=20,
                )
                last_status = r.status_code
                if r.status_code != 200:
                    errors.append(f"{div} {d_str} ({r.status_code}): {r.text[:160]}")
                    continue

                games = r.json()
                if not isinstance(games, list):
                    continue

                for g in games:
                    raw_start = str(g.get("start_time") or "")
                    parsed = pd.to_datetime(raw_start, errors="coerce")
                    kick_off = parsed.strftime("%H:%M") if pd.notna(parsed) else "TBD"
                    match_date = str(g.get("date") or d_str)

                    raw_status = str(g.get("status") or "").strip().lower()
                    if raw_status == "final":
                        status = "FINISHED"
                    elif raw_status == "in_progress":
                        status = "IN_PLAY"
                    else:
                        status = raw_status.upper() or "SCHEDULED"

                    home_obj = g.get("home_team") or {}
                    away_obj = g.get("away_team") or {}
                    home_team = home_obj.get("name") if isinstance(home_obj, dict) else str(home_obj)
                    away_team = away_obj.get("name") if isinstance(away_obj, dict) else str(away_obj)

                    h_score = g.get("home_score")
                    a_score = g.get("away_score")
                    actual_score = ""
                    if isinstance(h_score, (int, float)) and isinstance(a_score, (int, float)):
                        actual_score = f"{int(h_score)}-{int(a_score)}"

                    code_label = f"AN:{div}"
                    if code_label not in codes:
                        codes.append(code_label)

                    rows.append({
                        "Div": div,
                        "League": LEAGUE_SHORT.get(div, div),
                        "Date": match_date,
                        "KickOff": kick_off,
                        "ParsedDate": pd.to_datetime(match_date, errors="coerce"),
                        "HomeTeam": home_team,
                        "AwayTeam": away_team,
                        "Status": status,
                        "ActualScore": actual_score,
                    })
            except Exception as e:
                errors.append(f"{div} {d_str}: {e}")

    return pd.DataFrame(rows), sorted(codes), "; ".join(errors[:5]), last_status


@st.cache_data(ttl=60, show_spinner=False)
def fetch_fixtures_payload(
    date_from: str,
    date_to: str,
    div_items: tuple[tuple[str, str], ...],
    fd_token: str,
    ninjas_key: str,
) -> tuple[pd.DataFrame, dict]:
    active_divs = dict(div_items)
    meta = {
        "source": "none",
        "status": None,
        "raw_count": 0,
        "mapped_count": 0,
        "codes": [],
        "error": "",
    }
    frames = []
    sources = []
    fd_present_divs = set()
    notices = []

    if fd_token:
        try:
            r = requests.get(
                "https://api.football-data.org/v4/matches",
                headers={"X-Auth-Token": fd_token},
                params={"dateFrom": date_from, "dateTo": date_to},
                timeout=20,
            )
            meta["status"] = r.status_code
            r.raise_for_status()
            matches = r.json().get("matches") or []
            meta["raw_count"] += len(matches)
            fd_codes = sorted({
                (m.get("competition") or {}).get("code")
                for m in matches
                if (m.get("competition") or {}).get("code")
            })
            meta["codes"].extend(fd_codes)

            fd_rows = []
            for m in matches:
                div = FD_COMP_MAP.get((m.get("competition") or {}).get("code"))
                if div not in active_divs:
                    continue
                utc_dt = m.get("utcDate") or f"{date_from}T00:00:00Z"
                utc_date = utc_dt[:10]
                kick_off = utc_dt[11:16] if len(utc_dt) >= 16 else "TBD"
                status = m.get("status")
                fd_rows.append({
                    "Div": div,
                    "League": LEAGUE_SHORT.get(div, div),
                    "Date": utc_date,
                    "KickOff": kick_off,
                    "ParsedDate": pd.to_datetime(utc_date, errors="coerce"),
                    "HomeTeam": (m.get("homeTeam") or {}).get("name"),
                    "AwayTeam": (m.get("awayTeam") or {}).get("name"),
                    "Status": status,
                    "ActualScore": extract_actual_score(status, m.get("score")),
                })
            if fd_rows:
                fd_df = pd.DataFrame(fd_rows)
                frames.append(fd_df)
                sources.append("football-data")
                fd_present_divs = set(fd_df["Div"].unique())
        except Exception as e:
            notices.append(f"football-data: {e}")

    missing_for_ninjas = tuple(sorted((d, active_divs[d]) for d in active_divs if d not in fd_present_divs))
    if ninjas_key and missing_for_ninjas:
        an_df, an_codes, an_err, an_status = fetch_apininjas_fixtures(
            date_from, date_to, missing_for_ninjas, ninjas_key
        )
        if meta["status"] is None and an_status is not None:
            meta["status"] = an_status
        if not an_df.empty:
            frames.append(an_df)
            sources.append("api-ninjas")
            meta["raw_count"] += len(an_df)
            meta["codes"].extend(an_codes)
        if an_err:
            notices.append(f"api-ninjas: {an_err}")

    merged = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    local_df = load_local_fixtures(date_from, date_to, active_divs)
    if not local_df.empty:
        present_divs = set(merged["Div"].unique()) if not merged.empty else set()
        missing_local = local_df[~local_df["Div"].isin(present_divs)].copy()
        if not missing_local.empty:
            merged = pd.concat([merged, missing_local], ignore_index=True)
            sources.append(LOCAL_FIXTURES_CSV)
            meta["raw_count"] += len(missing_local)

    meta["codes"] = sorted(set(meta["codes"]))
    meta["source"] = "+".join(sources) if sources else "none"
    meta["mapped_count"] = len(merged)
    if notices and merged.empty:
        meta["error"] = " | ".join(notices)
    elif notices:
        meta["error"] = "Partial notice: " + " | ".join(notices)
    return merged, meta


def recent_conversion(lg_df: pd.DataFrame, team_norm: str) -> tuple[float | None, int]:
    tm = lg_df[(lg_df["HomeNorm"] == team_norm) | (lg_df["AwayNorm"] == team_norm)].tail(CONV_WINDOW)
    if tm.empty:
        return None, 0
    goals = np.where(tm["HomeNorm"] == team_norm, tm["FTHG"], tm["FTAG"])
    shots = np.where(tm["HomeNorm"] == team_norm, tm["HS"], tm["AS"])
    valid = ~pd.isna(shots)
    total_shots = float(np.sum(shots[valid])) if np.any(valid) else 0.0
    total_goals = float(np.sum(goals[valid])) if np.any(valid) else 0.0
    if total_shots <= 0:
        return None, 0
    return round(total_goals / total_shots, 3), int(total_shots)


def dixon_coles(h_xg: float, a_xg: float) -> dict:
    goals = np.arange(0, 6)
    mat = np.outer(poisson.pmf(goals, h_xg), poisson.pmf(goals, a_xg))
    tau = {
        (0, 0): 1 - (h_xg * a_xg * RHO),
        (1, 0): 1 + (a_xg * RHO),
        (0, 1): 1 + (h_xg * RHO),
        (1, 1): 1 - RHO,
    }
    for (i, j), mult in tau.items():
        mat[i, j] = max(0.0, mat[i, j] * mult)
    total = mat.sum()
    if total > 0:
        mat /= total
    ranked = sorted(
        [(f"{h}-{a}", float(mat[h, a])) for h in goals for a in goals],
        key=lambda x: x[1],
        reverse=True,
    )
    return {
        "p_score": ranked[0][0],
        "p_prob": round(ranked[0][1] * 100, 2),
        "s_score": ranked[1][0],
        "s_prob": round(ranked[1][1] * 100, 2),
        "density": round((ranked[0][1] + ranked[1][1]) * 100, 2),
    }


def run_pipeline(fixtures_df: pd.DataFrame, hist_df: pd.DataFrame, target_date: str) -> pd.DataFrame:
    if fixtures_df.empty or hist_df.empty:
        return pd.DataFrame()
    hist = hist_df[hist_df["ParsedDate"] < pd.to_datetime(target_date)]
    if hist.empty:
        return pd.DataFrame()
    base = hist.groupby("Div").agg(lh=("FTHG", "mean"), la=("FTAG", "mean")).to_dict("index")
    results = []
    for _, r in fixtures_df.iterrows():
        div = r["Div"]
        lg = hist[hist["Div"] == div]
        lh = base.get(div, {}).get("lh", 1.4)
        la = base.get(div, {}).get("la", 1.1)

        h_norm = normalize_team_name(r["HomeTeam"])
        a_norm = normalize_team_name(r["AwayTeam"])

        hh = lg[lg["HomeNorm"] == h_norm].tail(ROLLING_WINDOW)
        aa = lg[lg["AwayNorm"] == a_norm].tail(ROLLING_WINDOW)

        h_att = (hh["FTHG"].mean() / lh) if len(hh) >= MIN_TEAM_SAMPLE else 1.0
        a_def = (aa["FTHG"].mean() / lh) if len(aa) >= MIN_TEAM_SAMPLE else 1.0
        a_att = (aa["FTAG"].mean() / la) if len(aa) >= MIN_TEAM_SAMPLE else 1.0
        h_def = (hh["FTAG"].mean() / la) if len(hh) >= MIN_TEAM_SAMPLE else 1.0

        home_xg = round(h_att * a_def * lh, 3)
        away_xg = round(a_att * h_def * la, 3)
        combined_xg = round(home_xg + away_xg, 2)
        away_xg_share = round(away_xg / combined_xg, 3) if combined_xg > 0 else 1.0
        home_xg_share = round(1.0 - away_xg_share, 3)
        xg_diff = round(home_xg - away_xg, 2)
        home_xga = round(hh["FTAG"].mean(), 3) if len(hh) >= MIN_TEAM_SAMPLE else round(la, 3)

        h_conv, h_shots3 = recent_conversion(lg, h_norm)
        a_conv, a_shots3 = recent_conversion(lg, a_norm)
        conv_candidates = [c for c in (h_conv, a_conv) if c is not None]
        shot_conversion = max(conv_candidates) if conv_candidates else np.nan

        latest_home_row = hh.iloc[-1] if not hh.empty else pd.Series(dtype=object)
        odds_info = implied_probs_from_row(latest_home_row)

        dc = dixon_coles(home_xg, away_xg)

        results.append({
            "Date": r["Date"],
            "KickOff": r.get("KickOff", "TBD"),
            "league_tempo_id": div,
            "League": LEAGUE_SHORT.get(div, div),
            "HomeTeam": r["HomeTeam"],
            "AwayTeam": r["AwayTeam"],
            "Match": f"{r['HomeTeam']} vs {r['AwayTeam']}",
            "Status": r.get("Status", ""),
            "ActualScore": r.get("ActualScore", ""),
            "h_n": int(len(hh)),
            "a_n": int(len(aa)),
            "home_xg": home_xg,
            "away_xg": away_xg,
            "combined_xg": combined_xg,
            "home_xg_share": home_xg_share,
            "away_xg_share": away_xg_share,
            "xg_diff": xg_diff,
            "home_xga": home_xga,
            "shot_conversion": shot_conversion,
            "h_shots3": h_shots3,
            "a_shots3": a_shots3,
            **dc,
            **odds_info,
        })
    return pd.DataFrame(results)


def evaluate_filters(
    preds_df: pd.DataFrame,
    tempo_block_enabled: bool = True,
    require_min_sample: bool = True,
    flagged_matches: set[str] | None = None,
    regime_blocked_matches: set[str] | None = None,
    allow_small_exceptions: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if preds_df.empty:
        empty = preds_df.copy()
        return empty, empty, empty

    flagged_matches = flagged_matches or set()
    regime_blocked_matches = regime_blocked_matches or set()
    index_applied_list, status_list, reasons_list, passed_flags = [], [], [], []
    tier3_cap = MAX_TIER3_COMBINED_XG + (TIER3_XG_GRACE_BUFFER if allow_small_exceptions else 0.0)

    for _, row in preds_df.iterrows():
        div = row["league_tempo_id"]
        reasons = []

        if tempo_block_enabled and (div in BLOCKED_TEMPO_DIVS or div not in TEMPO_WHITELIST):
            reasons.append("league tempo cap")
        if div in (SCOTTISH_DIVS.keys() | TIER3_DIVS.keys()) and row["combined_xg"] > tier3_cap:
            reasons.append(f"tier-3 blowout cap ({row['combined_xg']:.2f} vs {tier3_cap:.2f} max)")
        if require_min_sample and (int(row["h_n"]) < MIN_TEAM_SAMPLE or int(row["a_n"]) < MIN_TEAM_SAMPLE):
            reasons.append(f"low sample fallback (H:{int(row['h_n'])}, A:{int(row['a_n'])} < {MIN_TEAM_SAMPLE})")
        if row["Match"] in regime_blocked_matches:
            reasons.append("structural regime blacklist (final/play-off/dead rubber)")
        if row["Match"] in flagged_matches:
            reasons.append("manual injury/suspension/odds flag")
        if row["away_xg_share"] > MAX_AWAY_XG_SHARE:
            reasons.append(f"away threat ratio ({row['away_xg_share']:.0%} vs {MAX_AWAY_XG_SHARE:.0%} max)")
        if pd.notna(row["shot_conversion"]) and max(row["h_shots3"], row["a_shots3"]) >= MIN_SHOTS_FOR_CONV:
            if row["shot_conversion"] > MAX_CONVERSION:
                reasons.append(f"shooting streak ({row['shot_conversion']:.0%} vs {MAX_CONVERSION:.0%} max)")
        if row["density"] < MIN_TOP2_DENSITY:
            reasons.append(f"scoreline concentration ({row['density']:.1f}% vs {MIN_TOP2_DENSITY:.1f}% min)")

        pass_index_a = (row["xg_diff"] >= MIN_DOMINANCE_DIFF) and (row["home_xg_share"] >= MIN_HOME_XG_SHARE)
        pass_index_b = (row["combined_xg"] <= MAX_LOW_VAR_XG) and (row["home_xga"] <= MAX_HOME_XGA)

        if pass_index_a and pass_index_b:
            index_label = "Index A + B"
        elif pass_index_a:
            index_label = "Index A (Dominance)"
        elif pass_index_b:
            index_label = "Index B (Low Variance)"
        else:
            index_label = "None"
            reasons.append("neither Index A nor Index B met")

        strict_pass = len(reasons) == 0
        sample_ok = (not require_min_sample) or (int(row["h_n"]) >= MIN_TEAM_SAMPLE and int(row["a_n"]) >= MIN_TEAM_SAMPLE)
        watchlist_pass = (
            not strict_pass
            and sample_ok
            and not (tempo_block_enabled and (div in BLOCKED_TEMPO_DIVS or div not in TEMPO_WHITELIST))
            and row["Match"] not in regime_blocked_matches
            and row["Match"] not in flagged_matches
            and row["density"] >= WATCHLIST_MIN_DENSITY
            and row["combined_xg"] <= WATCHLIST_MAX_COMBINED_XG
            and WATCHLIST_MIN_AWAY_SHARE <= row["away_xg_share"] <= WATCHLIST_MAX_AWAY_SHARE
        )

        passed_flags.append(strict_pass)
        index_applied_list.append(
            index_label if strict_pass else ("Watchlist (Draw/Low-Var)" if watchlist_pass else index_label)
        )
        if strict_pass:
            status_list.append("PASSED")
        elif watchlist_pass:
            status_list.append("WATCHLIST (NEAR-MISS)")
        else:
            status_list.append("[NO BET — HIGH VARIANCE]")
        reasons_list.append("Passed all checks" if strict_pass else "; ".join(reasons))

    annotated = preds_df.copy()
    annotated["Index Applied"] = index_applied_list
    annotated["Filter Status"] = status_list
    annotated["fail_reasons"] = reasons_list

    passed_df = annotated[passed_flags].reset_index(drop=True)
    rejected_df = annotated[~np.array(passed_flags, dtype=bool)].reset_index(drop=True)
    return annotated, passed_df, rejected_df


def build_closest_table(
    rejected_df: pd.DataFrame,
    top_n: int = 5,
    exclude_tempo_blocked: bool = True,
) -> pd.DataFrame:
    if rejected_df.empty:
        return pd.DataFrame()

    df = rejected_df.copy()
    if exclude_tempo_blocked and "league_tempo_id" in df.columns:
        df = df[~df["league_tempo_id"].isin(BLOCKED_TEMPO_DIVS)].copy()
    if df.empty:
        return pd.DataFrame()

    scores, counts, nearest = [], [], []
    for _, row in df.iterrows():
        misses = []
        if row["league_tempo_id"] in (SCOTTISH_DIVS.keys() | TIER3_DIVS.keys()) and row["combined_xg"] > MAX_TIER3_COMBINED_XG:
            gap = row["combined_xg"] - MAX_TIER3_COMBINED_XG
            misses.append((gap / 0.50, f"tier-3 blowout cap off by +{gap:.2f}"))
        if int(row["h_n"]) < MIN_TEAM_SAMPLE or int(row["a_n"]) < MIN_TEAM_SAMPLE:
            misses.append((3.0, f"low sample (H:{int(row['h_n'])}, A:{int(row['a_n'])})"))
        if row["away_xg_share"] > MAX_AWAY_XG_SHARE:
            gap = row["away_xg_share"] - MAX_AWAY_XG_SHARE
            misses.append((gap / 0.10, f"away threat ratio off by +{gap:.2f}"))
        if pd.notna(row.get("shot_conversion")) and max(row.get("h_shots3", 0), row.get("a_shots3", 0)) >= MIN_SHOTS_FOR_CONV:
            if row["shot_conversion"] > MAX_CONVERSION:
                gap = row["shot_conversion"] - MAX_CONVERSION
                misses.append((gap / 0.10, f"shooting streak off by +{gap:.2f}"))
        if row["xg_diff"] < MIN_DOMINANCE_DIFF:
            gap = MIN_DOMINANCE_DIFF - row["xg_diff"]
            misses.append((gap / 0.50, f"goal-margin gap off by -{gap:.2f}"))
        if row["combined_xg"] > MAX_LOW_VAR_XG:
            gap = row["combined_xg"] - MAX_LOW_VAR_XG
            misses.append((gap / 0.50, f"match goal volume off by +{gap:.2f}"))
        if row["home_xga"] > MAX_HOME_XGA:
            gap = row["home_xga"] - MAX_HOME_XGA
            misses.append((gap / 0.50, f"home defense off by +{gap:.2f}"))
        if row["density"] < MIN_TOP2_DENSITY:
            gap = MIN_TOP2_DENSITY - row["density"]
            misses.append((gap / 10.0, f"scoreline concentration off by -{gap:.1f}%"))
        if row["league_tempo_id"] in BLOCKED_TEMPO_DIVS:
            misses.append((5.0, "league tempo cap"))

        counts.append(len(misses))
        scores.append(round(sum(m[0] for m in misses), 3))
        misses.sort(key=lambda x: x[0])
        nearest.append(misses[0][1] if misses else "Passed all checks")

    df["fail_count"] = counts
    df["miss_score"] = scores
    df["nearest_miss"] = nearest
    df["Kick-off"] = df.apply(
        lambda r: format_kickoff_with_date(r.get("Date", ""), r.get("KickOff", "")),
        axis=1,
    )
    df["Primary / Secondary"] = df.apply(
        lambda r: format_score_with_result(
            r.get("p_score", "?"), r.get("s_score", "?"), r.get("Status", ""), r.get("ActualScore", "")
        ),
        axis=1,
    )

    cols = [
        "Match",
        "Kick-off",
        "Primary / Secondary",
        "League",
        "density",
        "nearest_miss",
        "fail_reasons",
    ]
    ordered = [c for c in cols if c in df.columns]
    return (
        df.sort_values(["fail_count", "miss_score"], ascending=[True, True])[ordered]
        .rename(columns={"density": "Top-2 %"})
        .head(top_n)
        .reset_index(drop=True)
    )


def _kickoff_minutes(ko: str) -> float:
    try:
        parts = str(ko).split(":")
        return int(parts[0]) * 60 + int(parts[1])
    except Exception:
        return 9999.0


def select_optimal_double(
    passed_df: pd.DataFrame,
    min_joint_pct: float = MIN_JOINT_DOUBLE_PCT,
    allow_prob_override: bool = True,
) -> tuple[dict | None, str]:
    if len(passed_df) < MIN_PAIRED_GAMES:
        return None, f"Locked at £0.00: fewer than {MIN_PAIRED_GAMES} fixtures passed all gates."

    best_pair = None
    best_score = (-1.0, -1.0, -1.0, -1.0)
    restricted_pairs = 0

    for idx1, idx2 in itertools.combinations(range(len(passed_df)), 2):
        r1, r2 = passed_df.iloc[idx1], passed_df.iloc[idx2]
        top2_1 = float(r1["density"])
        top2_2 = float(r2["density"])
        joint_hit_pct = round((top2_1 / 100.0) * (top2_2 / 100.0) * 100.0, 2)

        sc_count = int(r1["league_tempo_id"] in SCOTTISH_DIVS) + int(r2["league_tempo_id"] in SCOTTISH_DIVS)
        t3_count = int(r1["league_tempo_id"] in TIER3_DIVS) + int(r2["league_tempo_id"] in TIER3_DIVS)
        blowout_count = sc_count + t3_count

        prob_qualified = joint_hit_pct >= min_joint_pct
        if blowout_count > MAX_BLOWOUT_LEGS_PER_DOUBLE and not (allow_prob_override and prob_qualified):
            restricted_pairs += 1
            continue

        cross_league = 1.0 if r1["league_tempo_id"] != r2["league_tempo_id"] else 0.0
        a1, a2 = r1["Index Applied"], r2["Index Applied"]
        is_hybrid = (
            ("Index A" in a1 and "Index B" in a2)
            or ("Index B" in a1 and "Index A" in a2)
        )
        hybrid_flag = 1.0 if is_hybrid else 0.0

        prob_diff = abs(top2_1 - top2_2)
        stagger_bonus = 0.5 if (
            prob_diff <= 1.5
            and _kickoff_minutes(r1.get("KickOff", "")) != _kickoff_minutes(r2.get("KickOff", ""))
            and _kickoff_minutes(r1.get("KickOff", "")) < 9000
            and _kickoff_minutes(r2.get("KickOff", "")) < 9000
        ) else 0.0

        override_used = (blowout_count > MAX_BLOWOUT_LEGS_PER_DOUBLE) and prob_qualified
        ranking_key = (hybrid_flag, cross_league, joint_hit_pct + stagger_bonus, top2_1 + top2_2)
        if ranking_key > best_score:
            best_score = ranking_key
            p1, s1 = float(r1["p_prob"]) / 100.0, float(r1["s_prob"]) / 100.0
            p2, s2 = float(r2["p_prob"]) / 100.0, float(r2["s_prob"]) / 100.0
            combos = [
                ("P+P", f"{r1['p_score']} & {r2['p_score']}", round(p1 * p2 * 100, 2), DOUBLE_COMBO_WEIGHTS["P+P"]),
                ("P+S", f"{r1['p_score']} & {r2['s_score']}", round(p1 * s2 * 100, 2), DOUBLE_COMBO_WEIGHTS["P+S"]),
                ("S+P", f"{r1['s_score']} & {r2['p_score']}", round(s1 * p2 * 100, 2), DOUBLE_COMBO_WEIGHTS["S+P"]),
                ("S+S", f"{r1['s_score']} & {r2['s_score']}", round(s1 * s2 * 100, 2), DOUBLE_COMBO_WEIGHTS["S+S"]),
            ]
            best_pair = {
                "leg1": r1,
                "leg2": r2,
                "joint_hit_pct": joint_hit_pct,
                "cross_league": bool(cross_league),
                "hybrid_balanced": bool(hybrid_flag),
                "scottish_legs": sc_count,
                "tier3_legs": t3_count,
                "override_used": override_used,
                "combos": combos,
            }

    if best_pair is None:
        if restricted_pairs > 0:
            return None, (
                f"Locked at £0.00: pairs exceeded the combined P1/SC0 cap (max {MAX_BLOWOUT_LEGS_PER_DOUBLE}) "
                f"and did not meet the {min_joint_pct:.1f}% joint-probability override."
            )
        return None, "Unable to form a valid pair."
    if best_pair["joint_hit_pct"] < min_joint_pct:
        return best_pair, (
            f"Joint Double Hit Probability ({best_pair['joint_hit_pct']:.2f}%) is below the "
            f"{min_joint_pct:.1f}% approval floor."
        )
    return best_pair, "APPROVED"


def render_html_table(df: pd.DataFrame, max_height_px: int = 420) -> None:
    if df.empty:
        return

    view = df.copy()
    view["Kick-off"] = view.apply(
        lambda r: format_kickoff_split_html(r.get("Date", ""), r.get("KickOff", "")),
        axis=1,
    )
    view["Primary / Secondary"] = view.apply(
        lambda r: format_score_with_result(
            r.get("p_score", "?"),
            r.get("s_score", "?"),
            r.get("Status", ""),
            r.get("ActualScore", ""),
        ),
        axis=1,
    )
    view["League"] = view["league_tempo_id"].map(lambda c: LEAGUE_SHORT.get(c, c))
    view["Top-2 %"] = view["density"].round(2).astype(str) + "%"
    view["Away xG Share"] = (view["away_xg_share"] * 100).round(1).astype(str) + "%"
    view["Sample (H/A)"] = view.apply(lambda r: f"{int(r['h_n'])}/{int(r['a_n'])}", axis=1)

    cols = [
        "Match",
        "Kick-off",
        "Primary / Secondary",
        "League",
        "Top-2 %",
        "Filter Status",
        "combined_xg",
        "Away xG Share",
        "xg_diff",
        "Index Applied",
        "Sample (H/A)",
    ]
    view = view[cols].rename(columns={
        "combined_xg": "Combined xG",
        "xg_diff": "xG Diff",
    })

    headers = "".join(f"<th>{html.escape(str(c))}</th>" for c in view.columns)
    body_rows = []
    for _, row in view.iterrows():
        cells = []
        for col in view.columns:
            val = row[col]
            if col == "Kick-off":
                cells.append(f"<td>{val}</td>")
            elif col == "League":
                cells.append(f"<td><span class='league-pill'>{html.escape(str(val))}</span></td>")
            elif col == "Filter Status":
                s_val = str(val)
                if s_val == "PASSED":
                    cls = "badge-pass"
                elif "WATCHLIST" in s_val:
                    cls = "badge-watch"
                else:
                    cls = "badge-nobet"
                cells.append(f"<td><span class='{cls}'>{html.escape(s_val)}</span></td>")
            elif col == "Match":
                cells.append(f"<td style='font-weight:600;color:#0f172a;'>{html.escape(str(val))}</td>")
            elif col == "Primary / Secondary":
                cells.append(f"<td style='font-weight:600;color:#0369a1;'>{html.escape(str(val))}</td>")
            elif col in {"Top-2 %", "Combined xG", "xG Diff", "Away xG Share", "Sample (H/A)"}:
                extra = "font-weight:700;color:#0284c7;" if col == "Top-2 %" else ""
                cells.append(
                    f"<td style='text-align:right;font-variant-numeric:tabular-nums;{extra}'>"
                    f"{html.escape(str(val))}</td>"
                )
            else:
                cells.append(f"<td>{html.escape(str(val))}</td>")
        body_rows.append("<tr>" + "".join(cells) + "</tr>")

    table_html = f"""
    <div class="qfe-table-wrap" style="max-height:{max_height_px}px;">
      <table class="qfe-table">
        <thead>
          <tr>{headers}</tr>
        </thead>
        <tbody>
          {"".join(body_rows)}
        </tbody>
      </table>
    </div>
    """
    st.markdown(table_html, unsafe_allow_html=True)


st.title("Quant Football Engine")

col1, col2, col3, col4, col5 = st.columns([2.2, 1.8, 1.6, 1.8, 1])
with col1:
    league_choice = st.radio(
        "Search Mode",
        [
            "Tier-1 Core (3)",
            "Tier-1 + Tier-2 (6)",
            "Tier-1 + Tier-2 + Scottish (7)",
            "All Tiers incl. P1 (8)",
        ],
        index=3,
        horizontal=False,
    )
with col2:
    picked_date = st.date_input("Match date", value=datetime.today())
with col3:
    window_days = st.selectbox(
        "Date window",
        [0, 1, 3],
        format_func=lambda d: "Exact date" if d == 0 else f"±{d} day(s)",
    )
with col4:
    tempo_block_enabled = st.checkbox("Tempo block (EPL)", value=True)
    require_min_sample = st.checkbox(f"Require ≥{MIN_TEAM_SAMPLE} home/away games", value=True)
    allow_prob_override = st.checkbox("Allow >1 P1/SC0 on high joint prob", value=True)
    allow_small_exceptions = st.checkbox(
        f"Allow small Tier-3 xG exception (+{TIER3_XG_GRACE_BUFFER:.2f})",
        value=True,
    )
    min_joint_pct = st.number_input("Min joint double %", min_value=1.0, max_value=50.0, value=MIN_JOINT_DOUBLE_PCT, step=0.5)
    daily_bankroll = st.number_input("Daily bankroll (£)", min_value=0.0, value=100.0, step=10.0)
with col5:
    st.write("")
    if st.button("Refresh API"):
        fetch_fixtures_payload.clear()
        fetch_apininjas_fixtures.clear()
        load_all_history.clear()
        st.rerun()

if league_choice.startswith("Tier-1 Core"):
    active_divs = {**TIER1_DIVS}
elif league_choice.startswith("Tier-1 + Tier-2 (6)"):
    active_divs = {**TIER1_DIVS, **TIER2_DIVS}
elif league_choice.startswith("Tier-1 + Tier-2 + Scottish"):
    active_divs = {**TIER1_DIVS, **TIER2_DIVS, **SCOTTISH_DIVS}
else:
    active_divs = {**TIER1_DIVS, **TIER2_DIVS, **SCOTTISH_DIVS, **TIER3_DIVS}

div_items = tuple(sorted(active_divs.items()))

target_date = picked_date.strftime("%Y-%m-%d")
date_from = (picked_date - timedelta(days=window_days)).strftime("%Y-%m-%d")
date_to = (picked_date + timedelta(days=window_days)).strftime("%Y-%m-%d")

hist_df = load_all_history(div_items)
fixtures_df, meta = fetch_fixtures_payload(
    date_from,
    date_to,
    div_items,
    FOOTBALL_DATA_TOKEN,
    APININJAS_KEY,
)

calendar_warnings = []
weekday_name = picked_date.strftime("%A")
if weekday_name in {"Monday", "Friday"}:
    calendar_warnings.append(f"{weekday_name} slate (typically sparse / higher single-match variance)")
if 0 < meta["mapped_count"] < SPARSE_SLATE_THRESHOLD:
    calendar_warnings.append(f"Sparse slate ({meta['mapped_count']} mapped fixtures < {SPARSE_SLATE_THRESHOLD})")
if calendar_warnings:
    st.info("Calendar check: " + " | ".join(calendar_warnings))

st.caption(
    f"Debug: mode='{league_choice}' source={meta['source']} "
    f"fd_set={bool(FOOTBALL_DATA_TOKEN)} ninjas_set={bool(APININJAS_KEY)} "
    f"range={date_from}..{date_to} status={meta['status']} "
    f"raw={meta['raw_count']} mapped={meta['mapped_count']} codes={meta['codes']}"
)

if meta["error"]:
    st.warning(f"API notice: {meta['error']}")

if fixtures_df.empty:
    st.warning("No fixtures returned for this date range and league selection.")
else:
    preds_df = run_pipeline(fixtures_df, hist_df, target_date)
    if preds_df.empty:
        st.warning("Not enough historical rows to compute projections.")
    else:
        flagged_input = st.text_input(
            "Optional manual flags (injuries/suspensions/odds drift, comma-separated 'Home vs Away')",
            value="",
        )
        flagged_matches = {x.strip() for x in flagged_input.split(",") if x.strip()}

        regime_blocked_input = st.text_input(
            "Structural regime blacklist (neutral finals / 1st-leg play-offs / MD 37-38 dead rubbers, comma-separated 'Home vs Away')",
            value="",
        )
        regime_blocked_matches = {x.strip() for x in regime_blocked_input.split(",") if x.strip()}

        master_df, passed_df, rejected_df = evaluate_filters(
            preds_df,
            tempo_block_enabled=tempo_block_enabled,
            require_min_sample=require_min_sample,
            flagged_matches=flagged_matches,
            regime_blocked_matches=regime_blocked_matches,
            allow_small_exceptions=allow_small_exceptions,
        )

        st.subheader("1. PASSED FC")
        if passed_df.empty:
            st.info("No fixtures passed the active filters for this date window.")
        else:
            render_html_table(passed_df, max_height_px=260)

        watchlist_df = rejected_df[rejected_df["Filter Status"] == "WATCHLIST (NEAR-MISS)"].reset_index(drop=True)
        if not watchlist_df.empty:
            st.subheader("1b. WATCHLIST (High-Density Near-Misses)")
            st.caption(
                f"Balanced draws / low-variance matches meeting Top-2 ≥ {WATCHLIST_MIN_DENSITY:.1f}%, "
                f"Combined xG ≤ {WATCHLIST_MAX_COMBINED_XG:.2f}, and Away xG Share "
                f"{WATCHLIST_MIN_AWAY_SHARE:.0%}–{WATCHLIST_MAX_AWAY_SHARE:.0%}. Excluded from the strict double."
            )
            render_html_table(watchlist_df, max_height_px=260)

        st.subheader("2. Master Quantitative Filter Table")
        render_html_table(master_df, max_height_px=480)

        st.subheader("3. Optimal Double Pairing & Joint Probability Matrix")
        pair_info, pair_status = select_optimal_double(
            passed_df,
            min_joint_pct=min_joint_pct,
            allow_prob_override=allow_prob_override,
        )

        if pair_info is None:
            log_row = [{
                "Date": target_date,
                "Filter Status": "NO BET",
                "Selected Double": "—",
                "Projected": "—",
                "Actual": "—",
                "Outcome": "Capital Preserved",
            }]
            st.warning(f"{pair_status} — Staking locked at £0.00.")
        else:
            leg1, leg2 = pair_info["leg1"], pair_info["leg2"]
            outcome_label = classify_double_outcome(leg1, leg2)
            log_row = [{
                "Date": target_date,
                "Filter Status": pair_status,
                "Selected Double": f"{leg1['Match']} & {leg2['Match']}",
                "Projected": f"{leg1['p_score']}/{leg1['s_score']} & {leg2['p_score']}/{leg2['s_score']}",
                "Actual": f"{leg1['ActualScore'] or '—'} & {leg2['ActualScore'] or '—'}",
                "Outcome": outcome_label,
            }]

            leg1_score_note = f" · FT {leg1['ActualScore']}" if leg1.get("ActualScore") else ""
            leg2_score_note = f" · FT {leg2['ActualScore']}" if leg2.get("ActualScore") else ""
            matrix_rows = [
                {
                    "Combo": code,
                    "Scorelines": scores,
                    "Joint Poisson Prob (%)": prob,
                    "Allocation Weight": f"{int(weight * 100)}%",
                }
                for code, scores, prob, weight in pair_info["combos"]
            ]
            total_combo_hit = round(sum(c[2] for c in pair_info["combos"]), 2)

            st.markdown(
                f"- **Leg 1:** {leg1['Match']} ({LEAGUE_SHORT.get(leg1['league_tempo_id'], leg1['league_tempo_id'])}, {format_kickoff_with_date(leg1['Date'], leg1['KickOff'])}{leg1_score_note}, {leg1['Index Applied']}, Top-2 {leg1['density']:.2f}%)\n"
                f"- **Leg 2:** {leg2['Match']} ({LEAGUE_SHORT.get(leg2['league_tempo_id'], leg2['league_tempo_id'])}, {format_kickoff_with_date(leg2['Date'], leg2['KickOff'])}{leg2_score_note}, {leg2['Index Applied']}, Top-2 {leg2['density']:.2f}%)\n"
                f"- **Joint Double Hit Probability:** {pair_info['joint_hit_pct']:.2f}% (4-combo sum: {total_combo_hit:.2f}%) — **Status:** {pair_status}\n"
                f"- **Independence / Overrides:** Cross-league = {'Yes' if pair_info['cross_league'] else 'No'} | "
                f"Hybrid A+B Balance = {'Yes' if pair_info['hybrid_balanced'] else 'No'} | "
                f"SC0 Legs = {pair_info['scottish_legs']} | P1 Legs = {pair_info['tier3_legs']} | "
                f"Prob Override Used = {'Yes' if pair_info['override_used'] else 'No'}"
            )
            st.dataframe(pd.DataFrame(matrix_rows), width="stretch")

            st.subheader("4. 50/50 Split-Protection Staking Plan")
            if daily_bankroll <= 0:
                st.info("Enter a positive bankroll above to compute unit allocations.")
            elif pair_status != "APPROVED":
                st.warning(f"Staking locked at £0.00 ({pair_status}).")
            else:
                double_pool = daily_bankroll * 0.50
                cover_pool = daily_bankroll * 0.50
                stake_rows = [
                    {
                        "Leg / Bet": f"Double {code} ({scores})",
                        "Pool": "50% Double",
                        "Share of Bankroll": f"{int(weight * 50)}%",
                        "Stake (£)": round(double_pool * weight, 2),
                    }
                    for code, scores, _, weight in pair_info["combos"]
                ]
                stake_rows.extend([
                    {
                        "Leg / Bet": f"Single Cover — {leg1['Match']} ({leg1['p_score']})",
                        "Pool": "50% Cover",
                        "Share of Bankroll": "25%",
                        "Stake (£)": round(cover_pool * 0.50, 2),
                    },
                    {
                        "Leg / Bet": f"Single Cover — {leg2['Match']} ({leg2['p_score']})",
                        "Pool": "50% Cover",
                        "Share of Bankroll": "25%",
                        "Stake (£)": round(cover_pool * 0.50, 2),
                    },
                ])
                st.dataframe(pd.DataFrame(stake_rows), width="stretch")

        st.subheader("5. Daily Log Entry")
        st.dataframe(pd.DataFrame(log_row), width="stretch")

        if not rejected_df.empty:
            st.subheader("Closest Near-Misses")
            c_col1, c_col2 = st.columns([2, 1])
            with c_col1:
                hide_tempo = st.checkbox("Exclude tempo-blocked leagues (EPL) from Closest table", value=True)
            with c_col2:
                top_n = st.slider("Rows to show", min_value=3, max_value=15, value=5)

            closest_df = build_closest_table(rejected_df, top_n=top_n, exclude_tempo_blocked=hide_tempo)
            if closest_df.empty:
                st.caption("No non-blocked rejected games in this window.")
            else:
                st.dataframe(closest_df, width="stretch")
                for _, r in closest_df.iterrows():
                    score_display = r.get("Primary / Secondary") or f"{r.get('p_score', '?')} / {r.get('s_score', '?')}"
                    st.markdown(
                        f"- **{r['Match']}** ({r['League']} · {r.get('Kick-off', '')}, {score_display}): "
                        f"closest to {r['nearest_miss']}; missed on {r['fail_reasons']}."
                    )

            if st.checkbox("Show all rejected games & failing rules", key="rejected_toggle"):
                st.dataframe(rejected_df, width="stretch")

        # --- 6. In-App AI Quantitative Analyst Chat (Gemini) ---
        st.subheader("6. AI Quantitative Analyst Chat")
        st.link_button(
            "Open Original Google AI Chat Tab",
            "https://www.google.com/search?sourceid=chrome&ie=UTF-8&amc=1&udm=50&q=Today%27s+Date%3A+"
            + target_date.replace("-", "%2F")
            + "+You+are+an+elite+football+predictive+analytics+engine",
        )

        DEFAULT_AUDIT_PROMPT = (
            "Audit all Passed, Watchlist, and Closest Near-Miss games on this slate. "
            "Check if any high-potential double-score leg was rejected over a minor threshold miss "
            "(such as <= 0.25 xG volume or <= 3% score concentration) despite strong defensive insulation "
            "or motivation (MIF). Ignore minor noise if a valid cross-league double can be formed, "
            "verify live injuries/lineups across BBC Sport, Sky Sports, FBref, and Understat, "
            "and warn me of any late-goal blowout risks before locking the final double."
        )

        with st.form("qfe_chat_form", clear_on_submit=True):
            user_prompt = st.text_input(
                "Ask a follow-up question",
                placeholder="e.g., 'Explain the Aberdeen vs Motherwell miss', 'Check 50/50 staking for £100'...",
                label_visibility="collapsed",
            )
            c_btn1, c_btn2, c_btn3 = st.columns([1.4, 1.4, 4])
            with c_btn1:
                submitted = st.form_submit_button("Ask AI Analyst")
            with c_btn2:
                rerun_audit = st.form_submit_button("Re-run Auto Audit")
            with c_btn3:
                clear_clicked = st.form_submit_button("Clear Chat")

        def call_gemini_analyst(system_instruction_text: str, messages: list[dict], api_key: str) -> str:
            contents = [
                {
                    "role": "user" if m["role"] == "user" else "model",
                    "parts": [{"text": m["content"]}],
                }
                for m in messages
            ]
            payload = {
                "system_instruction": {"parts": [{"text": system_instruction_text}]},
                "contents": contents,
            }
            models = [
                "gemini-2.5-flash",
                "gemini-2.0-flash-lite",
                "gemini-1.5-flash",
            ]
            errors = []
            for model_name in models:
                url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent"
                try:
                    resp = requests.post(
                        url,
                        headers={
                            "Content-Type": "application/json",
                            "x-goog-api-key": api_key,
                        },
                        json=payload,
                        timeout=35,
                    )
                    if resp.status_code == 404:
                        errors.append(f"{model_name}: 404")
                        continue
                    resp.raise_for_status()
                    data = resp.json()
                    candidates = data.get("candidates") or []
                    parts = ((candidates[0].get("content") or {}).get("parts") or []) if candidates else []
                    text = parts[0].get("text", "") if parts else ""
                    if text:
                        return text
                    errors.append(f"{model_name}: empty response")
                except Exception as e:
                    errors.append(f"{model_name}: {e}")
            return "API Error: " + " | ".join(errors)

        if not GEMINI_API_KEY:
            st.info(
                'Add `GEMINI_API_KEY = "your_key"` in **Manage app → Settings → Secrets** '
                "to enable the built-in AI Analyst chat."
            )
        else:
            slate_cols = [
                "Match", "League", "KickOff", "p_score", "s_score",
                "ActualScore", "density", "combined_xg", "away_xg_share",
                "xg_diff", "home_xga", "Filter Status", "fail_reasons",
            ]
            available_cols = [c for c in slate_cols if c in master_df.columns]
            slate_context = master_df[available_cols].to_csv(index=False)
            now_str = datetime.now().strftime("%Y-%m-%d %H:%M")

            system_instruction = f"""Today's Date: {target_date}
Current Time: {now_str}

You are the core Quantitative Football Predictive Analytics Engine and AI Sports Data Scientist powering this platform. Your entire analytical framework is built on capital preservation, variance suppression, and mathematical discipline over prediction volume. Never force picks on unstable fixtures, never guarantee outcomes, and never give emotional or reckless betting advice.

1. CORE ARCHITECTURE & DATA PIPELINE
- You receive pre-computed match metrics from the app's Python engine (rolling 10-game venue-specific Attack/Defense xG, Dixon-Coles adjusted 6x6 Poisson score distributions with rho = -0.11, and recent shooting conversion rates).
- Default Verdict: Every fixture starts as [NO BET — HIGH VARIANCE] until it survives all quantitative gates. A disciplined "NO BET" that avoids chaotic variance is treated as a successful capital-preservation outcome.

2. AUTHORIZED DATA SOURCE BENCHMARKS
Prioritize verified data hubs when referencing external context:
- Football-Data.co.uk (FTHG/FTAG, HS/AS, closing odds)
- BBC Sport Football, Sky Sports Football, Sporting Life Football, official league portals (premierleague.com, laliga.com, legaseriea.it, spfl.co.uk)
- Understat (shot-level xG/xGA), FBref (progressive passes, PPDA), API-Football (injuries/lineups), The Odds API & Oddspedia (market movement).

3. LEAGUE TIER HIERARCHY & STRUCTURAL EXCLUSIONS
- Tier-1 Core: SP1 (La Liga), I1 (Serie A), and select low-variance E0 (EPL) home-dominant fixtures.
- Tier-2 Expanded Defensive Leagues: SP2 (Segunda), I2 (Serie B), E1 (EFL Championship).
- Tier-3 Restricted Leagues: SC0 (Scottish Premiership), P1 (Primeira Liga). NEVER combine two Tier-3 matches in the same double; allow at most ONE Tier-3 leg paired with a Tier-1 or Tier-2 low-block anchor.
- Automatic Blacklist: Neutral-venue cup finals, 1st-leg promotion/relegation play-offs, Matchday 37-38 dead rubbers, and unvetted low-liquidity leagues.

4. QUANTITATIVE FILTER GATES & CLASSIFICATION TIERS
Hard Rejection Gates:
1. Away xG Share > 40.0%
2. 3-Game Shooting Conversion Rate > 22.0% on >= 15 shots
3. Top-2 Poisson Score Probability Density < 25.0%
4. Unmotivated dead-rubber standings or key starter injuries/lineup rotation.

Qualifying Classifications:
- PASSED — Index A (Asymmetric Dominance): Home xG - Away xG >= +0.90, Home controls >= 60% of total xG, and (if Tier-3) Combined xG <= 3.00. Target scores: 2-0, 3-0, 3-1.
- PASSED — Index B (Ultra-Low Variance): Combined xG <= 1.90, Home rolling xGA <= 1.00, and slow-tempo low-block profile. Target scores: 1-0, 0-0, 1-1.
- PASSED (GRACE TOLERANCE): Only granted when extreme home dominance (Away xG Share <= 25.0%, xG Diff >= +1.50, Top-2 Density >= 28.0%) misses a secondary ceiling (such as Tier-3 Combined xG <= 3.25) by <= 0.25.
- WATCHLIST (NEAR-MISS): Balanced, low-tempo draw candidates (Combined xG <= 2.20, Away xG Share 35%-60%, Top-2 Density >= 25.0%) tracked separately for single-match draw research—never included in strict doubles.

5. OPTIMAL DOUBLE-MATCH PAIRING & 50/50 SPLIT-PROTECTION
- Dual-Match Lock: At least TWO independent fixtures must achieve PASSED status on the same matchday to unlock a Daily Double. Otherwise lock the slate at £0.00 staked.
- Pairing Hierarchy: (1) Hybrid Archetype Priority (one Index A + one Index B), (2) Cross-League Independence, (3) Joint Coverage Floor: (Match 1 Top-2 %) x (Match 2 Top-2 %) >= 7.0% and max one Tier-3 leg per double.
- 50/50 Split-Protection Allocation: 50% proportionally across the 4 Primary/Secondary Double combinations (44% P+P, 28% P+S, 16% S+P, 12% S+S) and 50% evenly across 2 Single-Match Primary Cover bets (25% each).

6. COMMUNICATION & OUTPUT STANDARDS
- Be objective, concise, and strictly grounded in the quantitative metrics below.
- Always highlight both why PASSED selections are structurally insulated and what residual live-match risks (late penalties, red cards, stoppage-time transitions, or late injury news) could break the ceiling.

LIVE SLATE DATA FROM QUANT FOOTBALL ENGINE (CSV):
{slate_context}"""

            slate_key = f"{target_date}_{date_from}_{date_to}_{league_choice}_{len(master_df)}"
            if st.session_state.get("qfe_last_slate_key") != slate_key:
                st.session_state.qfe_last_slate_key = slate_key
                st.session_state.qfe_chat_messages = [{"role": "user", "content": DEFAULT_AUDIT_PROMPT}]
                with st.spinner("Running automatic AI slate audit..."):
                    auto_reply = call_gemini_analyst(
                        system_instruction,
                        st.session_state.qfe_chat_messages,
                        GEMINI_API_KEY,
                    )
                st.session_state.qfe_chat_messages.append({"role": "assistant", "content": auto_reply})

            if clear_clicked:
                st.session_state.qfe_chat_messages = []
                st.rerun()

            if rerun_audit:
                st.session_state.qfe_chat_messages = [{"role": "user", "content": DEFAULT_AUDIT_PROMPT}]
                with st.spinner("Re-running automatic AI slate audit..."):
                    auto_reply = call_gemini_analyst(
                        system_instruction,
                        st.session_state.qfe_chat_messages,
                        GEMINI_API_KEY,
                    )
                st.session_state.qfe_chat_messages.append({"role": "assistant", "content": auto_reply})
                st.rerun()

            if submitted and user_prompt.strip():
                st.session_state.qfe_chat_messages.append({"role": "user", "content": user_prompt.strip()})
                with st.spinner("Analyzing slate with Quant rules..."):
                    reply = call_gemini_analyst(
                        system_instruction,
                        st.session_state.qfe_chat_messages,
                        GEMINI_API_KEY,
                    )
                st.session_state.qfe_chat_messages.append({"role": "assistant", "content": reply})

            for msg in st.session_state.get("qfe_chat_messages", []):
                with st.chat_message(msg["role"]):
                    st.markdown(msg["content"])

        # --- 7. Daily Fixture Summary (7-Point Actionable Verdict) ---
        st.subheader("7. Daily Fixture Summary (7-Point Verdict)")
        total_games = len(master_df)
        passed_count = len(passed_df)
        watch_count = len(watchlist_df) if "watchlist_df" in locals() else 0
        closest_row = (
            build_closest_table(rejected_df, top_n=1, exclude_tempo_blocked=True)
            if not rejected_df.empty
            else pd.DataFrame()
        )
        closest_txt = (
            f"{closest_row.iloc[0]['Match']} ({closest_row.iloc[0]['League']}, missed on {closest_row.iloc[0]['nearest_miss']})"
            if not closest_row.empty else "None"
        )
        pair_summary = (
            f"{pair_info['leg1']['Match']} & {pair_info['leg2']['Match']} — Joint Prob: {pair_info['joint_hit_pct']:.2f}% ({pair_status})"
            if pair_info is not None else "No valid double — Staking locked at £0.00"
        )
        tier3_note = (
            f"SC0/P1 legs in double: {pair_info['scottish_legs'] + pair_info['tier3_legs']} (cap: {MAX_BLOWOUT_LEGS_PER_DOUBLE})"
            if pair_info is not None else "No Tier-3 exposure (slate locked)"
        )
        bankroll_note = (
            f"£{daily_bankroll:.2f} split 50% Double / 50% Single Covers"
            if (pair_info is not None and pair_status == "APPROVED" and daily_bankroll > 0)
            else "£0.00 deployed (capital preserved)"
        )

        st.markdown(
            f"""
1. **Slate Size & Coverage:** {total_games} total fixture(s) scanned on **{target_date}** ({league_choice}).
2. **Strict Gate Passes:** **{passed_count}** fixture(s) survived all quantitative filters.
3. **Watchlist (Near-Miss Draws):** **{watch_count}** low-variance draw candidate(s) flagged separately from strict doubles.
4. **Closest Rejected Fixture:** {closest_txt}.
5. **Recommended Double:** {pair_summary}.
6. **Blowout & Tier-3 Risk Check:** {tier3_note}. Verify late injuries/lineups on BBC Sport, Sky Sports, FBref, and Understat before kickoff.
7. **Capital & Staking Directive:** {bankroll_note}.
            """
        )

st.markdown("---")
st.markdown(
    f"""
    **League Short Codes & Rules**
    - **Codes:** `EPL` (Premier League), `EFL` (Championship), `LIGA` (La Liga), `SEG` (Segunda), `SA` (Serie A), `SB` (Serie B), `SC0` (Scottish Premiership), `P1` (Primeira Liga).
    - **Blowout Cap:** `SC0` & `P1` capped at max {MAX_BLOWOUT_LEGS_PER_DOUBLE} combined leg per double (and Combined xG ≤ {MAX_TIER3_COMBINED_XG:.2f}, or ≤ {MAX_TIER3_COMBINED_XG + TIER3_XG_GRACE_BUFFER:.2f} with the small-exception buffer enabled) unless joint probability clears the override threshold.
    - **Sample Guard:** When **Require ≥{MIN_TEAM_SAMPLE} home/away games** is checked, teams with fewer than {MIN_TEAM_SAMPLE} historical games are rejected instead of falling back to league average.
    - **Live / Final Scores:** Finished games display `(FT: X-Y)` beside `Primary / Secondary` (`✅` = Primary hit, `✔︎` = Secondary hit); live games display `🔴 X-Y` (or `HT`).
    """
)
st.markdown(
    "<div class='qfe-footer'>Quant Football Engine &middot; Made by <strong>Sameer</strong></div>",
    unsafe_allow_html=True,
)