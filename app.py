import io
import os
import requests
import pandas as pd
import numpy as np
import streamlit as st
from scipy.stats import poisson
from datetime import datetime

st.set_page_config(page_title="Quant Football Engine", layout="wide")

SEASON_CODE = "2627"
BASE_URL = f"https://www.football-data.co.uk/mmz4281/{SEASON_CODE}"
FOOTBALL_DATA_TOKEN = st.secrets.get("FOOTBALL_DATA_TOKEN", os.getenv("FOOTBALL_DATA_TOKEN", ""))
FD_COMP_MAP = {
    "PL": "E0",    # Premier League
    "PD": "SP1",   # La Liga
    "SA": "I1",    # Serie A
    "SB": "I2",    # Serie B
    "PPL": "P1",   # Primeira Liga
    "ELC": "E1",   # Championship
}

TIER1_DIVS = {
    "SP1": "La Liga (Spain)",
    "I1": "Serie A (Italy)",
    "E0": "Premier League (England)",
}
EXPANDED_DIVS = {
    "SP2": "Segunda Division (Spain)",
    "I2": "Serie B (Italy)",
    "SC0": "Scottish Premiership",
    "P1": "Primeira Liga (Portugal)",
    "E1": "EFL Championship (England)",
}

MAX_AWAY_XG_SHARE = 0.40
MIN_DOMINANCE_DIFF = 0.90
MAX_LOW_VAR_XG = 1.90
MAX_HOME_XGA = 1.00
MAX_CONVERSION = 0.22
MIN_TOP2_DENSITY = 25.0
RHO = -0.11

def fetch_csv(url: str) -> pd.DataFrame:
    headers = {"User-Agent": "Mozilla/5.0"}
    r = requests.get(url, headers=headers, timeout=20)
    r.raise_for_status()
    return pd.read_csv(io.StringIO(r.text), encoding="latin1")

@st.cache_data(ttl=3600)
def load_all_history(active_divs: dict) -> pd.DataFrame:
    frames = []
    for code, name in active_divs.items():
        try:
            df = fetch_csv(f"{BASE_URL}/{code}.csv")
            df = df.dropna(subset=["HomeTeam", "AwayTeam", "FTHG", "FTAG"]).copy()
            df["Div"] = code
            df["League"] = name
            df["ParsedDate"] = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce")
            for c in ["HS", "AS"]:
                if c not in df.columns:
                    df[c] = np.nan
            frames.append(df)
        except Exception:
            continue
    return pd.concat(frames, ignore_index=True).sort_values("ParsedDate") if frames else pd.DataFrame()

@st.cache_data(ttl=1800)
def load_fixtures_api(target_date: str, active_divs: dict) -> pd.DataFrame:
    if not FOOTBALL_DATA_TOKEN:
        st.info("Set FOOTBALL_DATA_TOKEN in your environment to load fixtures via API.")
        return pd.DataFrame()
    try:
        url = "https://api.football-data.org/v4/matches"
        headers = {"X-Auth-Token": FOOTBALL_DATA_TOKEN}
        params = {"dateFrom": target_date, "dateTo": target_date}
        r = requests.get(url, headers=headers, params=params, timeout=20)
        r.raise_for_status()
        matches = r.json().get("matches", [])
        print(f"RAW_MATCHES={len(matches)} CODES={[(m.get('competition') or {}).get('code') for m in matches]}")
        rows = []
        for m in matches:
            comp_code = (m.get("competition") or {}).get("code")
            div = FD_COMP_MAP.get(comp_code)
            if div not in active_divs:
                continue
            rows.append({
                "Div": div,
                "League": active_divs[div],
                "Date": target_date,
                "ParsedDate": pd.to_datetime(target_date),
                "HomeTeam": (m.get("homeTeam") or {}).get("name"),
                "AwayTeam": (m.get("awayTeam") or {}).get("name"),
            })
        return pd.DataFrame(rows)
    except Exception as e:
        st.warning(f"API fixtures error: {e}")
        st.warning(f"API error: {r.status_code if 'r' in locals() else ''} {e}")
        return pd.DataFrame()

def dixon_coles(h_xg: float, a_xg: float) -> dict:
    goals = np.arange(0, 6)
    mat = np.outer(poisson.pmf(goals, h_xg), poisson.pmf(goals, a_xg))
    tau = {(0,0): 1-(h_xg*a_xg*RHO), (1,0): 1+(a_xg*RHO), (0,1): 1+(h_xg*RHO), (1,1): 1-RHO}
    for (i, j), mult in tau.items():
        mat[i, j] = max(0.0, mat[i, j] * mult)
    mat /= mat.sum()
    ranked = sorted([(f"{h}-{a}", float(mat[h, a])) for h in goals for a in goals], key=lambda x: x[1], reverse=True)
    return {
        "p_score": ranked[0][0], "p_prob": round(ranked[0][1]*100, 2),
        "s_score": ranked[1][0], "s_prob": round(ranked[1][1]*100, 2),
        "density": round((ranked[0][1]+ranked[1][1])*100, 2)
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
        lh, la = base.get(div, {}).get("lh", 1.4), base.get(div, {}).get("la", 1.1)
        hh = lg[lg["HomeTeam"] == r["HomeTeam"]].tail(10)
        aa = lg[lg["AwayTeam"] == r["AwayTeam"]].tail(10)
        h_att = (hh["FTHG"].mean()/lh) if len(hh) >= 3 else 1.0
        a_def = (aa["FTHG"].mean()/lh) if len(aa) >= 3 else 1.0
        a_att = (aa["FTAG"].mean()/la) if len(aa) >= 3 else 1.0
        h_def = (hh["FTAG"].mean()/la) if len(hh) >= 3 else 1.0
        h_xg, a_xg = round(h_att*a_def*lh, 3), round(a_att*h_def*la, 3)
        h_xga = round(hh["FTAG"].mean(), 3) if len(hh) >= 3 else round(la, 3)
        comb = round(h_xg + a_xg, 2)
        a_share = round(a_xg / comb, 3) if comb > 0 else 1.0
        diff = round(h_xg - a_xg, 2)
        dc = dixon_coles(h_xg, a_xg)
        results.append({
            "Div": div,
            "League": r["League"],
            "HomeTeam": r["HomeTeam"],
            "AwayTeam": r["AwayTeam"],
            "h_xg": h_xg,
            "a_xg": a_xg,
            "comb": comb,
            "a_share": a_share,
            "diff": diff,
            "h_xga": h_xga,
            **dc,
        })
    return pd.DataFrame(results)


st.title("Quant Football Engine")

league_choice = st.radio("League set", ["Tier 1", "Expanded"], horizontal=True)
active_divs = TIER1_DIVS if league_choice == "Tier 1" else {**TIER1_DIVS, **EXPANDED_DIVS}
target_date = st.date_input("Match date", value=datetime.today()).strftime("%Y-%m-%d")

hist_df = load_all_history(active_divs)
fixtures_df = load_fixtures_api(target_date, active_divs)
st.caption(f"Debug: token_set={bool(FOOTBALL_DATA_TOKEN)} date={target_date} divs={list(active_divs.keys())} rows={len(fixtures_df)}")
if fixtures_df.empty:
    st.warning("No fixtures returned for this date and league selection.")
else:
    preds_df = run_pipeline(fixtures_df, hist_df, target_date)
    if preds_df.empty:
        st.warning("Not enough historical rows to compute projections.")
    else:
        st.dataframe(preds_df, use_container_width=True)