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
LOCAL_FIXTURES_CSV = "fixtures.csv"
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

# Variable 1: Structured / low-tempo division whitelist
TEMPO_WHITELIST = {"SP1", "SP2", "I1", "I2", "SC0", "P1", "E1"}
BLOCKED_TEMPO_DIVS = {"E0"}

# Rolling windows & thresholds
ROLLING_WINDOW = 10
CONV_WINDOW = 3
MIN_SHOTS_FOR_CONV = 15
MAX_AWAY_XG_SHARE = 0.40       # away_xg_share <= 0.40
MAX_CONVERSION = 0.22          # shot_conversion <= 0.22
MIN_DOMINANCE_DIFF = 0.90      # xg_diff >= +0.90
MAX_LOW_VAR_XG = 1.90          # combined_xg <= 1.90
MAX_HOME_XGA = 1.00            # home_xga <= 1.00
MIN_TOP2_DENSITY = 25.0        # Dixon-Coles Top-2 >= 25.0%
RHO = -0.11                    # Dixon-Coles correlation factor
MIN_PAIRED_GAMES = 2           # Dual-match pairing lock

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
            df["League"] = name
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
        sub["League"] = sub["Div"].map(active_divs)
        sub["Date"] = sub["ParsedDate"].dt.strftime("%Y-%m-%d")
        sub["Status"] = sub.get("Status", "CSV_SCHEDULED")
        return sub[["Div", "League", "Date", "ParsedDate", "HomeTeam", "AwayTeam", "Status"]]
    except Exception:
        return pd.DataFrame()


@st.cache_data(ttl=300, show_spinner=False)
def fetch_fixtures_payload(
    date_from: str,
    date_to: str,
    div_items: tuple[tuple[str, str], ...],
    token: str,
) -> tuple[pd.DataFrame, dict]:
    active_divs = dict(div_items)
    meta = {
        "source": "api",
        "status": None,
        "raw_count": 0,
        "mapped_count": 0,
        "codes": [],
        "error": "",
    }
    if not token:
        local_df = load_local_fixtures(date_from, date_to, active_divs)
        if not local_df.empty:
            meta["source"] = LOCAL_FIXTURES_CSV
            meta["raw_count"] = len(local_df)
            meta["mapped_count"] = len(local_df)
            return local_df, meta
        meta["error"] = "Missing FOOTBALL_DATA_TOKEN and no matching fixtures.csv found."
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
        local_df = load_local_fixtures(date_from, date_to, active_divs)
        if not local_df.empty:
            meta["source"] = f"{LOCAL_FIXTURES_CSV} (fallback)"
            meta["raw_count"] = len(local_df)
            meta["mapped_count"] = len(local_df)
            meta["error"] = f"API fallback: {e}"
            return local_df, meta
        meta["error"] = str(e)
        return pd.DataFrame(), meta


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

        h_att = (hh["FTHG"].mean() / lh) if len(hh) >= 3 else 1.0
        a_def = (aa["FTHG"].mean() / lh) if len(aa) >= 3 else 1.0
        a_att = (aa["FTAG"].mean() / la) if len(aa) >= 3 else 1.0
        h_def = (hh["FTAG"].mean() / la) if len(hh) >= 3 else 1.0

        home_xg = round(h_att * a_def * lh, 3)
        away_xg = round(a_att * h_def * la, 3)
        combined_xg = round(home_xg + away_xg, 2)
        away_xg_share = round(away_xg / combined_xg, 3) if combined_xg > 0 else 1.0
        xg_diff = round(home_xg - away_xg, 2)
        home_xga = round(hh["FTAG"].mean(), 3) if len(hh) >= 3 else round(la, 3)

        h_conv, h_shots3 = recent_conversion(lg, h_norm)
        a_conv, a_shots3 = recent_conversion(lg, a_norm)
        conv_candidates = [c for c in (h_conv, a_conv) if c is not None]
        shot_conversion = max(conv_candidates) if conv_candidates else np.nan

        latest_home_row = hh.iloc[-1] if not hh.empty else pd.Series(dtype=object)
        odds_info = implied_probs_from_row(latest_home_row)

        dc = dixon_coles(home_xg, away_xg)

        results.append({
            "Date": r["Date"],
            "league_tempo_id": div,
            "League": r["League"],
            "HomeTeam": r["HomeTeam"],
            "AwayTeam": r["AwayTeam"],
            "Status": r.get("Status", ""),
            "h_n": int(len(hh)),
            "a_n": int(len(aa)),
            "home_xg": home_xg,
            "away_xg": away_xg,
            "combined_xg": combined_xg,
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


def evaluate_filters(preds_df: pd.DataFrame, tempo_block_enabled: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    if preds_df.empty:
        return preds_df.copy(), preds_df.copy()

    reasons_list = []
    passed_flags = []
    for _, row in preds_df.iterrows():
        reasons = []
        div = row["league_tempo_id"]

        if tempo_block_enabled and (div in BLOCKED_TEMPO_DIVS or div not in TEMPO_WHITELIST):
            reasons.append("league tempo cap")
        if row["away_xg_share"] > MAX_AWAY_XG_SHARE:
            reasons.append(f"away threat ratio ({row['away_xg_share']:.0%} vs {MAX_AWAY_XG_SHARE:.0%} max)")
        if pd.notna(row["shot_conversion"]) and max(row["h_shots3"], row["a_shots3"]) >= MIN_SHOTS_FOR_CONV:
            if row["shot_conversion"] > MAX_CONVERSION:
                reasons.append(f"shooting streak ({row['shot_conversion']:.0%} vs {MAX_CONVERSION:.0%} max)")
        if row["xg_diff"] < MIN_DOMINANCE_DIFF:
            reasons.append(f"goal-margin gap ({row['xg_diff']:+.2f} vs +{MIN_DOMINANCE_DIFF:.2f} min)")
        if row["combined_xg"] > MAX_LOW_VAR_XG:
            reasons.append(f"match goal volume ({row['combined_xg']:.2f} vs {MAX_LOW_VAR_XG:.2f} max)")
        if row["home_xga"] > MAX_HOME_XGA:
            reasons.append(f"home defense leakiness ({row['home_xga']:.2f} vs {MAX_HOME_XGA:.2f} max)")
        if row["density"] < MIN_TOP2_DENSITY:
            reasons.append(f"scoreline concentration ({row['density']:.1f}% vs {MIN_TOP2_DENSITY:.1f}% min)")

        passed = len(reasons) == 0
        passed_flags.append(passed)
        reasons_list.append("Passed all checks" if passed else "; ".join(reasons))

    annotated = preds_df.copy()
    annotated["fail_reasons"] = reasons_list
    passed_df = annotated[passed_flags].drop(columns=["fail_reasons"]).reset_index(drop=True)
    rejected_df = annotated[~np.array(passed_flags, dtype=bool)].reset_index(drop=True)
    return passed_df, rejected_df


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

    cols = [
        "Date",
        "league_tempo_id",
        "HomeTeam",
        "AwayTeam",
        "p_score",
        "s_score",
        "nearest_miss",
        "fail_reasons",
    ]
    ordered = [c for c in cols if c in df.columns]
    return (
        df.sort_values(["fail_count", "miss_score"], ascending=[True, True])[ordered]
        .head(top_n)
        .reset_index(drop=True)
    )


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
    f"Debug: mode={'NORMAL' if is_normal else 'EXPANDED'} source={meta['source']} "
    f"token_set={bool(FOOTBALL_DATA_TOKEN)} range={date_from}..{date_to} "
    f"status={meta['status']} raw={meta['raw_count']} mapped={meta['mapped_count']} codes={meta['codes']}"
)

if meta["error"]:
    st.warning(f"API notice: {meta['error']}")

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

        if len(filtered_df) >= MIN_PAIRED_GAMES:
            per_match_stake = round(daily_bankroll / len(filtered_df), 2)
            st.success(
                f"Pairing Lock PASSED: {len(filtered_df)} of {total_projected} games qualified. "
                f"Split-protection staking unlocked (£{per_match_stake:.2f} per game)."
            )
            filtered_df["allocated_stake_gbp"] = per_match_stake
            st.dataframe(filtered_df, use_container_width=True)
        elif len(filtered_df) == 1:
            st.warning(
                f"Pairing Lock (£0.00): 1 of {total_projected} games passed, "
                f"but at least {MIN_PAIRED_GAMES} independent qualifiers are required."
            )
            filtered_df["allocated_stake_gbp"] = 0.0
            st.dataframe(filtered_df, use_container_width=True)
        else:
            st.warning(f"0 of {total_projected} projected games passed active gates. Staking locked at £0.00.")

        if not rejected_df.empty:
            st.subheader("Closest Near-Misses")
            c_col1, c_col2 = st.columns([2, 1])
            with c_col1:
                hide_tempo = st.checkbox("Exclude tempo-blocked leagues (E0) from Closest table", value=True)
            with c_col2:
                top_n = st.slider("Rows to show", min_value=3, max_value=15, value=5)

            closest_df = build_closest_table(rejected_df, top_n=top_n, exclude_tempo_blocked=hide_tempo)
            if closest_df.empty:
                st.caption("No non-blocked rejected games in this window.")
            else:
                st.dataframe(closest_df, use_container_width=True)
                for _, r in closest_df.iterrows():
                    st.markdown(
                        f"- **{r['HomeTeam']} vs {r['AwayTeam']}** ({r['league_tempo_id']}, "
                        f"primary {r['p_score']} / secondary {r['s_score']}): "
                        f"closest to {r['nearest_miss']}; missed on {r['fail_reasons']}."
                    )

            if st.checkbox("Show all rejected games & failing rules", key="rejected_toggle"):
                st.dataframe(rejected_df, use_container_width=True)

st.markdown("---")
st.markdown(
    f"""
    **Data Sources & 8-Variable Methodology**
    - **Live Sources:** Historical results and rolling shot counts (`FTHG`, `FTAG`, `HS`, `AS`, plus `PSH`/`PSD`/`PSA` or `B365H`/`B365D`/`B365A` implied probabilities when present) are pulled from `football-data.co.uk` season `{SEASON_CODE}` CSVs. Fixtures come from `football-data.org` v4 with automatic fallback to local `{LOCAL_FIXTURES_CSV}` if present.
    - **1. `league_tempo_id`:** Division code checked against `{', '.join(sorted(TEMPO_WHITELIST))}` (with `{', '.join(sorted(BLOCKED_TEMPO_DIVS))}` blocked when Tempo block is enabled).
    - **2. `home_xg` & 3. `away_xg`:** Rolling `{ROLLING_WINDOW}`-game venue-specific attack/defense ratios multiplied by league home/away baselines.
    - **4. `combined_xg` (`<= {MAX_LOW_VAR_XG:.2f}`):** `home_xg + away_xg`.
    - **5. `away_xg_share` (`<= {MAX_AWAY_XG_SHARE:.2f}`):** `away_xg / combined_xg`.
    - **6. `xg_diff` (`>= +{MIN_DOMINANCE_DIFF:.2f}`):** `home_xg - away_xg`.
    - **7. `home_xga` (`<= {MAX_HOME_XGA:.2f}`):** Rolling `{ROLLING_WINDOW}`-game home goals conceded average.
    - **8. `shot_conversion` (`<= {MAX_CONVERSION:.2f}` with `>= {MIN_SHOTS_FOR_CONV}` shots):** Rolling `{CONV_WINDOW}`-game goals-to-shots ratio.
    - **Dixon-Coles & Pairing Lock:** 6×6 grid (`ρ = {RHO}`), Top-2 density `>= {MIN_TOP2_DENSITY:.1f}%`, and `>= {MIN_PAIRED_GAMES}` qualifiers on the same matchday before unlocking stakes.
    """
)