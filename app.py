Here is the complete `app.py` with **Normal Search** (Tier-1, 3 leagues / 2 active after the `E0` tempo block) vs. **Expanded Search** (8 leagues), all **7 sequential quantitative gates** (including the 3-game shooting conversion outlier check and the dual-match pairing rule), normalized team names, and the diagnostic checkbox for rejected fixtures.

```python
import io
import os
import re
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import requests
import streamlit as st
from scipy.stats import poisson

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

# Gate 1: League-Tempo Gate
BLOCKED_TEMPO_DIVS = {"E0"}

# Gates 2-6: Quantitative thresholds
MAX_AWAY_XG_SHARE = 0.40       # Gate 2: Away xG Share Ceiling (<= 40%)
MAX_CONVERSION = 0.22          # Gate 3: 3-Game Shooting Conversion Outlier (<= 22%)
MIN_SHOTS_FOR_CONV = 15        # Gate 3: Minimum total shots over last 3 games to trigger check
MIN_DOMINANCE_DIFF = 0.90      # Gate 4: Asymmetric Dominance Index (Home xG - Away xG >= +0.90)
MAX_LOW_VAR_XG = 1.90          # Gate 5: Ultra-Low Variance Combined xG (<= 1.90)
MAX_HOME_XGA = 1.00            # Gate 5: Ultra-Low Variance Home xGA (<= 1.00)
MIN_TOP2_DENSITY = 25.0        # Gate 6: Dixon-Coles Top-2 Density (>= 25.0%)
RHO = -0.11                    # Gate 6: Dixon-Coles low-score correlation

# Gate 7: Dual-Match Pairing Rule
MIN_PAIRED_GAMES = 2

TEAM_ALIASES = {
    # England (E0 / E1)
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
    # Spain (SP1 / SP2)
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
    # Italy (I1 / I2)
    "internazionale": "inter",
    "fc internazionale milano": "inter",
    "ac milan": "milan",
    "as roma": "roma",
    "ss lazio": "lazio",
    "ssc napoli": "napoli",
    "hellas verona": "verona",
    # Portugal (P1)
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
    # Scotland (SC0)
    "heart of midlothian": "hearts",
    "hibernian fc": "hibernian",
    "celtic fc": "celtic",
    "rangers fc": "rangers",
}


def normalize_team_name(name: str) -> str:
    if not isinstance(name, str) or not name.strip():
        return ""
    s = name.lower().strip()
    s = s.replace("&", " and ").replace("'", "").replace(".", "")
    s = re.sub(r"\b(fc|afc|cf|sc|ac|as|ss|rcd|ud|cd|sd|fk|sv|calcio|de|del|la|las|los)\b", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return TEAM_ALIASES.get(s, s)


def fetch_csv(url: str) -> pd.DataFrame:
    headers = {"User-Agent": "Mozilla/5.0"}
    r = requests.get(url, headers=headers, timeout=20)
    r.raise_for_status()
    return pd.read_csv(io.StringIO(r.text), encoding="latin1")


@st.cache_data(ttl=3600, show_spinner=False)
def load_all_history(div_items: tuple[tuple[str, str], ...]) -> pd.DataFrame:
    frames = []
    for code, name in div_items:
        try:
            df = fetch_csv(f"{BASE_URL}/{code}.csv")
            df = df.dropna(subset=["HomeTeam", "AwayTeam", "FTHG", "FTAG"]).copy()
            df["Div"] = code
            df["League"] = name
            df["ParsedDate"] = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce")
            df["HomeNorm"] = df["HomeTeam"].map(normalize_team_name)
            df["AwayNorm"] = df["AwayTeam"].map(normalize_team_name)
            for c in ["HS", "AS"]:
                if c not in df.columns:
                    df[c] = np.nan
            frames.append(df)
        except Exception:
            continue
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True).sort_values("ParsedDate")


@st.cache_data(ttl=300, show_spinner=False)
def fetch_fixtures_payload(
    date_from: str,
    date_to: str,
    div_items: tuple[tuple[str, str], ...],
    token: str,
) -> tuple[pd.DataFrame, dict]:
    active_divs = dict(div_items)
    meta = {
        "status": None,
        "raw_count": 0,
        "mapped_count": 0,
        "codes": [],
        "error": "",
    }
    if not token:
        meta["error"] = "Missing FOOTBALL_DATA_TOKEN in Streamlit secrets or environment."
        return pd.DataFrame(), meta

    try:
        url = "https://api.football-data.org/v4/matches"
        headers = {"X-Auth-Token": token}
        params = {"dateFrom": date_from, "dateTo": date_to}
        r = requests.get(url, headers=headers, params=params, timeout=20)
        meta["status"] = r.status_code
        r.raise_for_status()

        payload = r.json()
        matches = payload.get("matches", []) or []
        meta["raw_count"] = len(matches)
        meta["codes"] = sorted({
            (m.get("competition") or {}).get("code")
            for m in matches
            if (m.get("competition") or {}).get("code")
        })

        rows = []
        for m in matches:
            comp_code = (m.get("competition") or {}).get("code")
            div = FD_COMP_MAP.get(comp_code)
            if div not in active_divs:
                continue
            utc_date = (m.get("utcDate") or date_from)[:10]
            rows.append({
                "Div": div,
                "League": active_divs[div],
                "Date": utc_date,
                "ParsedDate": pd.to_datetime(utc_date, errors="coerce"),
                "HomeTeam": (m.get("homeTeam") or {}).get("name"),
                "AwayTeam": (m.get("awayTeam") or {}).get("name"),
                "Status": m.get("status"),
            })
        meta["mapped_count"] = len(rows)
        return pd.DataFrame(rows), meta
    except Exception as e:
        meta["error"] = str(e)
        return pd.DataFrame(), meta


def recent_conversion(lg_df: pd.DataFrame, team_norm: str) -> tuple[float | None, int]:
    """Compute goals / shots over a team's last 3 matches (home or away)."""
    tm = lg_df[(lg_df["HomeNorm"] == team_norm) | (lg_df["AwayNorm"] == team_norm)].tail(3)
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

        hh = lg[lg["HomeNorm"] == h_norm].tail(10)
        aa = lg[lg["AwayNorm"] == a_norm].tail(10)

        h_att = (hh["FTHG"].mean() / lh) if len(hh) >= 3 else 1.0
        a_def = (aa["FTHG"].mean() / lh) if len(aa) >= 3 else 1.0
        a_att = (aa["FTAG"].mean() / la) if len(aa) >= 3 else 1.0
        h_def = (hh["FTAG"].mean() / la) if len(hh) >= 3 else 1.0

        h_xg = round(h_att * a_def * lh, 3)
        a_xg = round(a_att * h_def * la, 3)
        h_xga = round(hh["FTAG"].mean(), 3) if len(hh) >= 3 else round(la, 3)
        comb = round(h_xg + a_xg, 2)
        a_share = round(a_xg / comb, 3) if comb > 0 else 1.0
        diff = round(h_xg - a_xg, 2)

        h_conv, h_shots3 = recent_conversion(lg, h_norm)
        a_conv, a_shots3 = recent_conversion(lg, a_norm)

        dc = dixon_coles(h_xg, a_xg)

        results.append({
            "Date": r["Date"],
            "Div": div,
            "League": r["League"],
            "HomeTeam": r["HomeTeam"],
            "AwayTeam": r["AwayTeam"],
            "Status": r.get("Status", ""),
            "h_n": int(len(hh)),
            "a_n": int(len(aa)),
            "h_xg": h_xg,
            "a_xg": a_xg,
            "comb": comb,
            "a_share": a_share,
            "diff": diff,
            "h_xga": h_xga,
            "h_conv3": h_conv,
            "h_shots3": h_shots3,
            "a_conv3": a_conv,
            "a_shots3": a_shots3,
            **dc,
        })
    return pd.DataFrame(results)


def evaluate_filters(preds_df: pd.DataFrame, tempo_block_enabled: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    if preds_df.empty:
        return preds_df.copy(), preds_df.copy()

    reasons_list = []
    passed_flags = []
    for _, row in preds_df.iterrows():
        reasons = []

        # Gate 1: League-Tempo Gate
        if tempo_block_enabled and row["Div"] in BLOCKED_TEMPO_DIVS:
            reasons.append(f"G1: tempo_block ({row['Div']})")

        # Gate 2: Away xG Share Ceiling
        if row["a_share"] > MAX_AWAY_XG_SHARE:
            reasons.append(f"G2: a_share>{MAX_AWAY_XG_SHARE:.2f} ({row['a_share']:.3f})")

        # Gate 3: 3-Game Shooting Conversion Outlier Filter
        if row["h_conv3"] is not None and row["h_shots3"] >= MIN_SHOTS_FOR_CONV and row["h_conv3"] > MAX_CONVERSION:
            reasons.append(f"G3: h_conv3>{MAX_CONVERSION:.2f} ({row['h_conv3']:.3f}/{row['h_shots3']}sh)")
        if row["a_conv3"] is not None and row["a_shots3"] >= MIN_SHOTS_FOR_CONV and row["a_conv3"] > MAX_CONVERSION:
            reasons.append(f"G3: a_conv3>{MAX_CONVERSION:.2f} ({row['a_conv3']:.3f}/{row['a_shots3']}sh)")

        # Gate 4: Asymmetric Dominance Index
        if row["diff"] < MIN_DOMINANCE_DIFF:
            reasons.append(f"G4: diff<{MIN_DOMINANCE_DIFF:.2f} ({row['diff']:.2f})")

        # Gate 5: Ultra-Low Variance Index
        if row["comb"] > MAX_LOW_VAR_XG:
            reasons.append(f"G5: comb>{MAX_LOW_VAR_XG:.2f} ({row['comb']:.2f})")
        if row["h_xga"] > MAX_HOME_XGA:
            reasons.append(f"G5: h_xga>{MAX_HOME_XGA:.2f} ({row['h_xga']:.3f})")

        # Gate 6: Dixon-Coles Poisson Peak Density
        if row["density"] < MIN_TOP2_DENSITY:
            reasons.append(f"G6: density<{MIN_TOP2_DENSITY:.1f}% ({row['density']:.2f}%)")

        passed = len(reasons) == 0
        passed_flags.append(passed)
        reasons_list.append("PASS" if passed else " | ".join(reasons))

    annotated = preds_df.copy()
    annotated["fail_reasons"] = reasons_list
    passed_df = annotated[passed_flags].drop(columns=["fail_reasons"]).reset_index(drop=True)
    rejected_df = annotated[~np.array(passed_flags, dtype=bool)].reset_index(drop=True)
    return passed_df, rejected_df


st.title("Quant Football Engine")

col1, col2, col3, col4, col5 = st.columns([2, 2, 2, 1.5, 1])
with col1:
    league_choice = st.radio(
        "Search Mode",
        ["Normal Search (Tier 1)", "Expanded Search (8 Leagues)"],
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
    tempo_block_enabled = st.checkbox("Tempo block (E0)", value=True)
    daily_bankroll = st.number_input("Stake (£)", min_value=0.0, value=100.0, step=10.0)
with col5:
    st.write("")
    if st.button("Refresh API"):
        fetch_fixtures_payload.clear()
        load_all_history.clear()
        st.rerun()

is_normal = league_choice.startswith("Normal")
active_divs = TIER1_DIVS if is_normal else {**TIER1_DIVS, **EXPANDED_DIVS}
div_items = tuple(sorted(active_divs.items()))

target_date = picked_date.strftime("%Y-%m-%d")
date_from = (picked_date - timedelta(days=window_days)).strftime("%Y-%m-%d")
date_to = (picked_date + timedelta(days=window_days)).strftime("%Y-%m-%d")

hist_df = load_all_history(div_items)
fixtures_df, meta = fetch_fixtures_payload(date_from, date_to, div_items, FOOTBALL_DATA_TOKEN)

st.caption(
    f"Debug: mode={'NORMAL' if is_normal else 'EXPANDED'} token_set={bool(FOOTBALL_DATA_TOKEN)} "
    f"range={date_from}..{date_to} status={meta['status']} raw={meta['raw_count']} "
    f"mapped={meta['mapped_count']} codes={meta['codes']}"
)

if meta["error"]:
    st.warning(f"API error: {meta['error']}")

filtered_df = pd.DataFrame()
rejected_df = pd.DataFrame()
total_projected = 0

if fixtures_df.empty:
    st.warning("No fixtures returned for this date range and league selection.")
else:
    preds_df = run_pipeline(fixtures_df, hist_df, target_date)
    if preds_df.empty:
        st.warning("Not enough historical rows to compute projections.")
    else:
        total_projected = len(preds_df)
        filtered_df, rejected_df = evaluate_filters(preds_df, tempo_block_enabled=tempo_block_enabled)

        # Gate 7: Dual-Match Pairing Rule
        if len(filtered_df) >= MIN_PAIRED_GAMES:
            per_match_stake = round(daily_bankroll / len(filtered_df), 2)
            st.success(
                f"Gate 7 PASSED: {len(filtered_df)} of {total_projected} projected games qualified. "
                f"Split-protection staking unlocked (£{per_match_stake:.2f} per game)."
            )
            filtered_df["allocated_stake_gbp"] = per_match_stake
            st.dataframe(filtered_df, use_container_width=True)
        elif len(filtered_df) == 1:
            st.warning(
                f"Gate 7 LOCKED (£0.00): 1 of {total_projected} games passed Gates 1–6, "
                f"but at least {MIN_PAIRED_GAMES} independent qualifiers are required to unlock staking."
            )
            filtered_df["allocated_stake_gbp"] = 0.0
            st.dataframe(filtered_df, use_container_width=True)
        else:
            st.warning(f"0 of {total_projected} projected games passed Gates 1–6. Staking locked at £0.00.")

        if not rejected_df.empty and st.checkbox("Show rejected games & failing rules", key="rejected_toggle"):
            st.dataframe(rejected_df, use_container_width=True)

st.markdown("---")
st.markdown(
    f"""
    **Search Scope & 7 Quantitative Filter Gates**
    - **Normal Search (Tier 1):** `SP1` (La Liga), `I1` (Serie A), `E0` (Premier League — auto-blocked by Gate 1 tempo cap).
    - **Expanded Search (8 Leagues):** Adds `SP2` (Segunda División), `I2` (Serie B), `SC0` (Scottish Premiership), `P1` (Primeira Liga), and `E1` (EFL Championship).
    - **Gate 1 — League-Tempo Gate:** Disqualifies `{', '.join(sorted(BLOCKED_TEMPO_DIVS))}` when enabled.
    - **Gate 2 — Away xG Share Ceiling (`a_share <= {MAX_AWAY_XG_SHARE:.2f}`):** Rejects games where away xG exceeds 40% of total match xG (`a_xg / comb`).
    - **Gate 3 — 3-Game Shooting Conversion Outlier (`conv3 <= {MAX_CONVERSION:.2f}` with `>= {MIN_SHOTS_FOR_CONV}` shots):** Checks each team's last 3 matches (`goals / shots`) using CSV `HS`/`AS` data.
    - **Gate 4 — Asymmetric Dominance Index (`diff >= +{MIN_DOMINANCE_DIFF:.2f}`):** Requires `h_xg - a_xg >= 0.90`.
    - **Gate 5 — Ultra-Low Variance Index (`comb <= {MAX_LOW_VAR_XG:.2f}` & `h_xga <= {MAX_HOME_XGA:.2f}`):** Caps total projected goals and home recent goals conceded average.
    - **Gate 6 — Dixon-Coles Poisson Peak Density (`density >= {MIN_TOP2_DENSITY:.1f}%`):** 6×6 score matrix with `ρ = {RHO}`; top two scorelines must sum to at least 25%.
    - **Gate 7 — Dual-Match Pairing Rule (`>= {MIN_PAIRED_GAMES}` Passed Games):** Locks split-protection staking at **£0.00** unless at least two games pass Gates 1–6.
    """
)

```