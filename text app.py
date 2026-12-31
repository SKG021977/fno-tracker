import gzip
import io
import json
import zipfile
from datetime import datetime, timedelta, timezone
from urllib.parse import quote

import feedparser
import pandas as pd
import plotly.express as px
import requests
import streamlit as st
import yfinance as yf

st.set_page_config(
    page_title="NSE F&O Institutional & News Tracker",
    page_icon="📊",
    layout="wide",
)

IST = timezone(timedelta(hours=5, minutes=30))


def now_ist() -> datetime:
    return datetime.now(IST)


SECTOR_MAP = {
    "Metals & Mining": ["TATASTEEL", "VEDL", "HINDALCO", "HINDCOPPER", "JSWSTEEL"],
    "Oil, Gas & Energy": ["IOC", "HPCL", "BPCL", "NTPC", "ONGC", "COALINDIA"],
    "Defense & Infra": ["HAL", "BEL", "LT"],
    "Banking & Finance": [
        "HDFCBANK",
        "ICICIBANK",
        "AXISBANK",
        "IDFCFIRSTB",
        "KOTAKBANK",
        "SBIN",
        "BAJFINANCE",
        "SHRIRAMFIN",
    ],
    "Capital Markets": ["BSE", "CDSL", "MCX", "ANGELONE"],
    "IT & Tech": ["TCS", "INFY", "TECHM", "WIPRO", "HCLTECH"],
    "Auto": ["ASHOKLEY", "M&M", "EICHERMOT", "BAJAJ-AUTO", "MARUTI"],
    "Pharma & Healthcare": ["SUNPHARMA", "CIPLA", "DRREDDY", "APOLLOHOSP", "MAXHEALTH"],
    "Cement & Materials": ["ULTRACEMCO", "GRASIM", "ASIANPAINT"],
    "FMCG & Consumer": ["ITC", "HINDUNILVR", "TATACONSUM", "NESTLEIND", "TRENT"],
}

MAX_OPEN_TRADES = 3

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "*/*",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": "https://www.nseindia.com/",
}

UPSTOX_TOKEN = st.secrets.get("UPSTOX_ANALYTICS_TOKEN", "").strip()

if "paper_trades" not in st.session_state:
    st.session_state.paper_trades = []


def get_session():
    session = requests.Session()
    session.headers.update(HEADERS)
    return session


def fetch_url(url: str, timeout: int = 20):
    session = get_session()
    resp = session.get(url, timeout=timeout)
    if resp.status_code == 200 and len(resp.content) > 200:
        return resp.content
    return None


@st.cache_data(ttl=3600, show_spinner=False)
def load_fo_bhavcopy(date_obj: datetime):
    ymd = date_obj.strftime("%Y%m%d")
    url = f"https://nsearchives.nseindia.com/content/fo/BhavCopy_NSE_FO_0_0_0_{ymd}_F_0000.csv.zip"
    content = fetch_url(url)
    if not content:
        return None
    with zipfile.ZipFile(io.BytesIO(content)) as zf:
        csv_name = zf.namelist()[0]
        with zf.open(csv_name) as f:
            df = pd.read_csv(f)
    df.columns = df.columns.str.strip()
    return df


@st.cache_data(ttl=3600, show_spinner=False)
def load_sec_bhavdata(date_obj: datetime):
    dmy = date_obj.strftime("%d%m%Y")
    url = f"https://nsearchives.nseindia.com/products/content/sec_bhavdata_full_{dmy}.csv"
    content = fetch_url(url)
    if not content:
        return None
    df = pd.read_csv(io.BytesIO(content))
    df.columns = df.columns.str.strip()
    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].astype(str).str.strip()
    return df


@st.cache_data(ttl=3600, show_spinner=False)
def load_participant_oi(date_obj: datetime):
    dmy = date_obj.strftime("%d%m%Y")
    url = f"https://nsearchives.nseindia.com/content/nsccl/fao_participant_oi_{dmy}.csv"
    content = fetch_url(url)
    if not content:
        return None
    df = pd.read_csv(io.BytesIO(content), skiprows=1)
    df.columns = df.columns.str.strip()
    if "Client Type" in df.columns:
        df["Client Type"] = df["Client Type"].astype(str).str.strip()
    return df


def get_fii_ls_summary(part_oi_df: pd.DataFrame | None) -> str:
    """Computes FII Index Futures Long-Short Ratio from fao_participant_oi CSV."""
    if part_oi_df is None or part_oi_df.empty or "Client Type" not in part_oi_df.columns:
        return "FII OI: N/A"
    try:
        fii = part_oi_df[part_oi_df["Client Type"].str.upper() == "FII"]
        if fii.empty:
            return "FII OI: N/A"
        row = fii.iloc[0]
        lng = float(pd.to_numeric(row.get("Future Index Long", 0), errors="coerce") or 0)
        sht = float(pd.to_numeric(row.get("Future Index Short", 0), errors="coerce") or 0)
        total = lng + sht
        if total <= 0:
            return "FII OI: N/A"
        long_pct = (lng / total) * 100
        net = int(lng - sht)
        return f"FII Index Long: **{long_pct:.1f}%** ({net:+,d} net)"
    except Exception:
        return "FII OI: N/A"


def elapsed_market_minutes() -> int:
    """Minutes elapsed since 9:15 AM IST (clamped between 15 and 375 for RVOL scaling)."""
    now = now_ist()
    open_dt = now.replace(hour=9, minute=15, second=0, microsecond=0)
    close_dt = now.replace(hour=15, minute=30, second=0, microsecond=0)
    if now < open_dt:
        return 375
    if now >= close_dt:
        return 375
    mins = int((now - open_dt).total_seconds() // 60)
    return max(15, min(375, mins))


def compute_rvol(live_vol: int, prev_vol: float) -> tuple[float, str, float]:
    """Calculates pace-adjusted Relative Volume (RVOL) vs yesterday's cash volume."""
    if not live_vol or not prev_vol or prev_vol <= 0:
        return 0.0, "—", 0.0
    mins = elapsed_market_minutes()
    expected_vol = prev_vol * (mins / 375.0)
    if expected_vol <= 0:
        return 0.0, "—", 0.0
    rvol = round(live_vol / expected_vol, 2)
    if rvol >= 2.0:
        return rvol, f"🔥 {rvol:.1f}x", 8.0
    elif rvol >= 1.5:
        return rvol, f"⚡ {rvol:.1f}x", 5.0
    elif rvol >= 1.0:
        return rvol, f"{rvol:.1f}x", 1.5
    return rvol, f"{rvol:.1f}x", 0.0


@st.cache_data(ttl=3600, show_spinner=False)
def load_ban_list():
    url = "https://nsearchives.nseindia.com/content/fo/fo_secban.csv"
    content = fetch_url(url)
    if not content:
        return set()
    lines = content.decode("utf-8", errors="ignore").splitlines()
    banned = set()
    for line in lines[1:]:
        parts = line.strip().split(",")
        if len(parts) >= 2:
            symbol = parts[1].strip().upper()
            if symbol:
                banned.add(symbol)
    return banned


@st.cache_data(ttl=86400, show_spinner=False)
def load_upstox_instruments():
    url = "https://assets.upstox.com/market-quote/instruments/exchange/NSE.json.gz"
    sym_map = {"NIFTY": "NSE_INDEX|Nifty 50"}
    lot_map = {}
    try:
        resp = requests.get(url, timeout=25)
        if resp.status_code != 200:
            return sym_map, lot_map
        data = json.loads(gzip.decompress(resp.content).decode("utf-8"))
        for item in data:
            seg = item.get("segment")
            itype = item.get("instrument_type")
            if (
                seg == "NSE_EQ"
                and itype == "EQ"
                and item.get("trading_symbol")
                and item.get("instrument_key")
            ):
                sym_map[item["trading_symbol"].upper()] = item["instrument_key"]
            elif seg == "NSE_FO" and itype in ("CE", "PE"):
                underlying = (item.get("underlying_symbol") or "").upper()
                lot_size = item.get("lot_size")
                if underlying and lot_size and underlying not in lot_map:
                    lot_map[underlying] = int(lot_size)
        return sym_map, lot_map
    except Exception:
        return sym_map, lot_map


@st.cache_data(ttl=15, show_spinner=False)
def fetch_upstox_quote(instrument_key: str, token: str):
    if not token or not instrument_key:
        return None, None
    url = "https://api.upstox.com/v2/market-quote/quotes"
    headers = {
        "Accept": "application/json",
        "Authorization": f"Bearer {token}",
    }
    try:
        resp = requests.get(
            url, headers=headers, params={"instrument_key": instrument_key}, timeout=10
        )
        if resp.status_code != 200:
            return None, None
        payload = resp.json().get("data", {})
        if not payload:
            return None, None
        quote_obj = next(iter(payload.values()))
        ltp = quote_obj.get("last_price")
        net_chg = quote_obj.get("net_change")
        ohlc = quote_obj.get("ohlc", {}) or {}
        prev_close = ohlc.get("close")
        if ltp is None:
            return None, None
        ltp = float(ltp)
        if net_chg is not None and float(net_chg) != 0 and (ltp - float(net_chg)) != 0:
            pct = round((float(net_chg) / (ltp - float(net_chg))) * 100, 2)
        elif prev_close and float(prev_close) > 0:
            pct = round(((ltp - float(prev_close)) / float(prev_close)) * 100, 2)
        else:
            pct = 0.0
        return round(ltp, 2), pct
    except Exception:
        return None, None


@st.cache_data(ttl=45, show_spinner=False)
def fetch_upstox_quotes_batch(instrument_keys: tuple[str, ...], token: str) -> dict:
    """Fetches LTP, % change, VWAP (average_price), OHLC, and live volume in one Upstox call."""
    if not token or not instrument_keys:
        return {}
    url = "https://api.upstox.com/v2/market-quote/quotes"
    headers = {
        "Accept": "application/json",
        "Authorization": f"Bearer {token}",
    }
    try:
        out = {}
        for start in range(0, len(instrument_keys), 250):
            chunk = instrument_keys[start : start + 250]
            resp = requests.get(
                url,
                headers=headers,
                params={"instrument_key": ",".join(chunk)},
                timeout=15,
            )
            if resp.status_code != 200:
                continue
            data = resp.json().get("data", {})
            for _, q in data.items():
                inst_key = q.get("instrument_token")
                ltp = q.get("last_price")
                if not inst_key or ltp is None:
                    continue
                ltp = float(ltp)
                net_chg = q.get("net_change")
                ohlc = q.get("ohlc", {}) or {}
                prev_close = ohlc.get("close")
                if net_chg is not None and float(net_chg) != 0 and (ltp - float(net_chg)) != 0:
                    pct = round((float(net_chg) / (ltp - float(net_chg))) * 100, 2)
                elif prev_close and float(prev_close) > 0:
                    pct = round(((ltp - float(prev_close)) / float(prev_close)) * 100, 2)
                else:
                    pct = 0.0
                vol = int(q.get("volume", 0) or 0)
                vwap = q.get("average_price")
                vwap_val = round(float(vwap), 2) if vwap else None
                open_p = float(ohlc["open"]) if ohlc.get("open") else None
                high_p = float(ohlc["high"]) if ohlc.get("high") else None
                low_p = float(ohlc["low"]) if ohlc.get("low") else None
                out[inst_key] = {
                    "ltp": round(ltp, 2),
                    "pct": pct,
                    "volume": vol,
                    "vwap": vwap_val,
                    "open": open_p,
                    "high": high_p,
                    "low": low_p,
                }
        return out
    except Exception:
        return {}


@st.cache_data(ttl=55, show_spinner=False)
def fetch_upstox_option_chain(
    instrument_key: str, expiry_iso: str, target_strike: float, opt_type: str, token: str
):
    if not token or not instrument_key or not expiry_iso or opt_type not in ("CE", "PE"):
        return None, None, None, None
    url = "https://api.upstox.com/v2/option/chain"
    headers = {
        "Accept": "application/json",
        "Authorization": f"Bearer {token}",
    }
    params = {
        "instrument_key": instrument_key,
        "expiry_date": expiry_iso,
    }
    try:
        resp = requests.get(url, headers=headers, params=params, timeout=12)
        if resp.status_code != 200:
            return None, None, None, None
        rows = resp.json().get("data", [])
        if not rows:
            return None, None, None, None

        best_row = min(
            rows,
            key=lambda r: abs(float(r.get("strike_price", 0)) - float(target_strike)),
        )
        matched_strike = float(best_row.get("strike_price", target_strike))
        side_key = "call_options" if opt_type == "CE" else "put_options"
        side_obj = best_row.get(side_key) or {}
        mdata = side_obj.get("market_data") or {}
        greeks = side_obj.get("option_greeks") or {}

        ltp = mdata.get("ltp")
        iv = greeks.get("iv")
        opt_key = side_obj.get("instrument_key")
        ltp_val = round(float(ltp), 2) if ltp is not None else None
        iv_val = round(float(iv), 2) if iv is not None else None
        return ltp_val, iv_val, opt_key, matched_strike
    except Exception:
        return None, None, None, None


@st.cache_data(ttl=120, show_spinner=False)
def fetch_yfinance_quote(ticker: str):
    try:
        t = yf.Ticker(ticker)
        hist = t.history(period="5d", interval="1d")
        if hist.empty:
            return None, None
        ltp = float(hist["Close"].iloc[-1])
        prev = float(hist["Close"].iloc[-2]) if len(hist) >= 2 else ltp
        pct = round(((ltp - prev) / prev) * 100, 2) if prev else 0.0
        return round(ltp, 2), pct
    except Exception:
        return None, None


def get_live_quote_smart(symbol: str, sym_map: dict, token: str):
    if token:
        inst_key = sym_map.get(symbol.upper())
        if inst_key:
            ltp, pct = fetch_upstox_quote(inst_key, token)
            if ltp is not None:
                return ltp, pct, "Upstox"
    yf_ticker = "^NSEI" if symbol.upper() == "NIFTY" else f"{symbol.upper()}.NS"
    ltp, pct = fetch_yfinance_quote(yf_ticker)
    return ltp, pct, "Yahoo"


def get_market_bias(sym_map: dict, token: str) -> tuple[str, float | None, float | None, str]:
    nifty_ltp, nifty_pct, nifty_src = get_live_quote_smart("NIFTY", sym_map, token)
    if nifty_ltp is None or nifty_pct is None:
        return "SIDEWAYS", None, None, nifty_src
    if nifty_pct >= 0.25:
        return "BULLISH", nifty_ltp, nifty_pct, nifty_src
    elif nifty_pct <= -0.25:
        return "BEARISH", nifty_ltp, nifty_pct, nifty_src
    return "SIDEWAYS", nifty_ltp, nifty_pct, nifty_src


def count_open_paper_trades() -> int:
    return sum(
        1
        for t in st.session_state.paper_trades
        if t.get("Exit_Price") is None or pd.isna(t.get("Exit_Price"))
    )


def find_latest_available_data(start_date: datetime, max_lookback: int = 7):
    for i in range(max_lookback + 1):
        candidate = start_date - timedelta(days=i)
        if candidate.weekday() >= 5:
            continue
        fo_raw = load_fo_bhavcopy(candidate)
        if fo_raw is not None:
            cash_raw = load_sec_bhavdata(candidate)
            part_oi = load_participant_oi(candidate)
            return candidate, fo_raw, cash_raw, part_oi
    return start_date, None, None, None


@st.cache_data(ttl=900, show_spinner=False)
def fetch_google_news(query: str, max_items: int = 8):
    encoded = quote(f"{query} NSE stock India")
    rss_url = f"https://news.google.com/rss/search?q={encoded}&hl=en-IN&gl=IN&ceid=IN:en"
    feed = feedparser.parse(rss_url)
    articles = []
    for entry in feed.entries[:max_items]:
        articles.append(
            {
                "title": entry.get("title", ""),
                "link": entry.get("link", ""),
                "published": entry.get("published", ""),
                "source": entry.get("source", {}).get("title", "Google News"),
            }
        )
    return articles


def get_live_status(ltp, entry, sl, t1, side: str) -> str:
    if ltp is None:
        return "⏳ Quote Missing"
    if side == "BUY":
        if ltp >= t1:
            return "🎯 Target 1 Hit"
        if ltp <= sl:
            return "🛑 Stop-Loss Hit"
        if ltp >= entry:
            return "🟢 Triggered (Buy Zone)"
        return "⏳ Waiting Above Entry"
    else:
        if ltp <= t1:
            return "🎯 Target 1 Hit"
        if ltp >= sl:
            return "🛑 Stop-Loss Hit"
        if ltp <= entry:
            return "🔴 Triggered (Sell Zone)"
        return "⏳ Waiting Below Entry"


def get_alignment_tag(live_pct, side: str) -> str:
    if live_pct is None:
        return "⏳ Quote Missing"
    if live_pct == 0:
        return "⏸ Market Closed / Flat"
    if side == "BUY":
        return "✅ Aligned (Bullish)" if live_pct > 0 else "⚠️ Diverging (Red)"
    else:
        return "✅ Aligned (Bearish)" if live_pct < 0 else "⚠️ Diverging (Green)"


def evaluate_vwap_trend(ltp, vwap, open_p, high_p, low_p, side: str) -> tuple[str, float]:
    """Scores VWAP alignment and Open≈Low / Open≈High trend quality."""
    if ltp is None or vwap is None or vwap <= 0:
        return "—", 0.0
    score = 0.0
    tags = []
    if side == "BUY":
        if ltp > vwap:
            score += 6.0
            tags.append("Above VWAP")
        else:
            score -= 6.0
            tags.append("Below VWAP")
        if open_p and low_p and open_p > 0 and abs(open_p - low_p) / open_p <= 0.004:
            score += 4.0
            tags.append("O≈L")
        if high_p and high_p > 0 and (high_p - ltp) / high_p <= 0.005:
            score += 3.0
            tags.append("Near High")
    else:
        if ltp < vwap:
            score += 6.0
            tags.append("Below VWAP")
        else:
            score -= 6.0
            tags.append("Above VWAP")
        if open_p and high_p and open_p > 0 and abs(high_p - open_p) / open_p <= 0.004:
            score += 4.0
            tags.append("O≈H")
        if low_p and low_p > 0 and (ltp - low_p) / low_p <= 0.005:
            score += 3.0
            tags.append("Near Low")
    return " • ".join(tags), score


def expiry_to_iso(expiry_str: str) -> str | None:
    if not expiry_str or expiry_str == "-":
        return None
    try:
        return datetime.strptime(expiry_str, "%d-%b-%Y").strftime("%Y-%m-%d")
    except ValueError:
        return None


def enrich_with_live(
    plan_df: pd.DataFrame, side: str, sym_map: dict, lot_map: dict, token: str
) -> pd.DataFrame:
    out = plan_df.copy()
    ltps, pcts, sources, statuses, aligns = [], [], [], [], []
    opt_ltps, opt_ivs, opt_keys, lot_sizes, opt_labels = [], [], [], [], []

    for _, row in out.iterrows():
        sym = row["Symbol"]
        ltp, pct, src = get_live_quote_smart(sym, sym_map, token)
        ltps.append(ltp)
        pcts.append(pct)
        sources.append(src)
        statuses.append(
            get_live_status(ltp, row["Entry_Trigger"], row["Stop_Loss"], row["Target_1"], side)
        )
        aligns.append(get_alignment_tag(pct, side))

        lot_sizes.append(lot_map.get(sym.upper(), 1))
        expected_type = "CE" if side == "BUY" else "PE"
        live_ref = ltp if ltp is not None else row.get("Fut_Close")
        strike = suggest_strike(float(live_ref)) if live_ref else None
        opt_type = expected_type
        opt_label = f"{strike:g} {opt_type}" if strike is not None else "-"
        exp_iso = expiry_to_iso(row.get("Expiry_Date", ""))
        inst_key = sym_map.get(sym.upper())

        if token and inst_key and exp_iso and strike is not None and opt_type in ("CE", "PE"):
            o_ltp, o_iv, o_key, matched_strike = fetch_upstox_option_chain(
                inst_key, exp_iso, strike, opt_type, token
            )
            if o_key:
                live_opt_ltp, _ = fetch_upstox_quote(str(o_key), token)
                if live_opt_ltp is not None:
                    o_ltp = live_opt_ltp
            opt_ltps.append(o_ltp)
            opt_ivs.append(o_iv)
            opt_keys.append(o_key)
            if matched_strike is not None:
                opt_labels.append(f"{matched_strike:g} {opt_type}")
            else:
                opt_labels.append(opt_label)
        else:
            opt_ltps.append(None)
            opt_ivs.append(None)
            opt_keys.append(None)
            opt_labels.append(opt_label)

    out["Live_LTP"] = ltps
    out["Live_Chg_%"] = pcts
    out["Feed"] = sources
    out["Live_Alignment"] = aligns
    out["Live_Status"] = statuses
    out["Suggested_Option"] = opt_labels
    out["Option_LTP"] = opt_ltps
    out["Option_IV_%"] = opt_ivs
    out["Option_Key"] = opt_keys
    out["Lot_Size"] = lot_sizes
    return out


def tag_setup_type(row, side: str) -> str:
    buildup = str(row.get("Buildup", ""))
    deliv = float(row.get("DELIV_PER", 0) or 0)
    oi_chg = float(row.get("OI_Chg_%", 0) or 0)
    if side == "BUY" and buildup == "Long Buildup" and deliv >= 50 and oi_chg >= 2.0:
        return "✅ EOD + Live"
    if side == "SELL" and buildup == "Short Buildup" and deliv >= 50 and oi_chg >= 2.0:
        return "✅ EOD + Live"
    return "🔁 Live Reversal"


def rank_live_top_3(
    pool_df: pd.DataFrame,
    side: str,
    sym_map: dict,
    lot_map: dict,
    token: str,
    aligned_only: bool = True,
    vwap_only: bool = True,
) -> pd.DataFrame:
    """Scores full non-banned F&O pool using live Upstox price, RVOL, VWAP, Open≈Low/High & volume."""
    if pool_df.empty:
        return pool_df

    df = pool_df.copy()
    keys = [sym_map.get(s.upper()) for s in df["Symbol"] if sym_map.get(s.upper())]
    batch = fetch_upstox_quotes_batch(tuple(dict.fromkeys(keys)), token) if token else {}

    ltps, pcts, vols, srcs, statuses, aligns, setups = [], [], [], [], [], [], []
    vwap_tags, vwap_scores = [], []
    rvol_vals, rvol_tags, rvol_scores = [], [], []
    for _, row in df.iterrows():
        sym = row["Symbol"]
        ikey = sym_map.get(sym.upper())
        q = batch.get(ikey) if ikey else None
        if q:
            ltp, pct, vol, src = q["ltp"], q["pct"], q["volume"], "Upstox"
            vwap, open_p, high_p, low_p = q["vwap"], q["open"], q["high"], q["low"]
        else:
            ltp, pct, src = get_live_quote_smart(sym, sym_map, token)
            vol = 0
            vwap = open_p = high_p = low_p = None
        ltps.append(ltp)
        pcts.append(pct)
        vols.append(vol)
        srcs.append(src)
        statuses.append(
            get_live_status(ltp, row["Entry_Trigger"], row["Stop_Loss"], row["Target_1"], side)
        )
        aligns.append(get_alignment_tag(pct, side))
        setups.append(tag_setup_type(row, side))
        v_tag, v_score = evaluate_vwap_trend(ltp, vwap, open_p, high_p, low_p, side)
        vwap_tags.append(v_tag)
        vwap_scores.append(v_score)
        prev_vol = float(row.get("Prev_Vol", 0) or 0)
        rv, rv_tag, rv_score = compute_rvol(vol, prev_vol)
        rvol_vals.append(rv)
        rvol_tags.append(rv_tag)
        rvol_scores.append(rv_score)

    df["Live_LTP"] = ltps
    df["Live_Chg_%"] = pcts
    df["Live_Vol"] = vols
    df["Feed"] = srcs
    df["Live_Status"] = statuses
    df["Live_Alignment"] = aligns
    df["Setup_Type"] = setups
    df["VWAP_Status"] = vwap_tags
    df["VWAP_Score"] = vwap_scores
    df["RVOL_Num"] = rvol_vals
    df["RVOL"] = rvol_tags
    df["RVOL_Score"] = rvol_scores

    if aligned_only:
        if side == "BUY":
            valid = df[
                (df["Live_Chg_%"].fillna(-99) > 0.25)
                & (~df["Live_Status"].str.contains("Stop-Loss Hit", na=False))
            ]
        else:
            valid = df[
                (df["Live_Chg_%"].fillna(99) < -0.25)
                & (~df["Live_Status"].str.contains("Stop-Loss Hit", na=False))
            ]
        if not valid.empty:
            df = valid.copy()

    if vwap_only:
        target_vwap = "Above VWAP" if side == "BUY" else "Below VWAP"
        v_valid = df[df["VWAP_Status"].str.contains(target_vwap, na=False)]
        if not v_valid.empty:
            df = v_valid.copy()

    dir_mult = 1.0 if side == "BUY" else -1.0
    df["Live_Score"] = (
        df["OI_Chg_%"].fillna(0) * 0.4
        + df["DELIV_PER"].fillna(0) * 0.2
        + (df["Live_Chg_%"].fillna(0) * dir_mult) * 10.0
        + df["VWAP_Score"].fillna(0)
        + df["RVOL_Score"].fillna(0)
    ).round(2)

    top3 = df.sort_values(["Live_Score", "RVOL_Num", "Live_Vol"], ascending=[False, False, False]).head(3).copy()
    return enrich_with_live(top3, side, sym_map, lot_map, token)


def get_sector_rotation_picks(
    full_clean_df: pd.DataFrame,
    sym_map: dict,
    lot_map: dict,
    token: str,
):
    """Finds today's strongest & weakest sectors via Upstox batch quotes and picks 1 BUY + 1 SELL."""
    all_syms = sorted({sym for syms in SECTOR_MAP.values() for sym in syms})
    keys = [sym_map.get(s.upper()) for s in all_syms if sym_map.get(s.upper())]
    batch = fetch_upstox_quotes_batch(tuple(dict.fromkeys(keys)), token) if token else {}

    sector_scores = []
    for sec_name, syms in SECTOR_MAP.items():
        pcts = []
        for s in syms:
            ikey = sym_map.get(s.upper())
            q = batch.get(ikey) if ikey else None
            if q and q.get("pct") is not None:
                pcts.append(q["pct"])
        if pcts:
            sector_scores.append((sec_name, round(sum(pcts) / len(pcts), 2)))

    if not sector_scores:
        return None, None, pd.DataFrame(), pd.DataFrame()

    sector_scores.sort(key=lambda x: x[1], reverse=True)
    top_sector, top_pct = sector_scores[0]
    weak_sector, weak_pct = sector_scores[-1]

    top_buy_pool = full_clean_df[
        (full_clean_df["Symbol"].isin(SECTOR_MAP[top_sector]))
        & (full_clean_df["Buildup"] == "Long Buildup")
    ]
    if top_buy_pool.empty:
        top_buy_pool = full_clean_df[full_clean_df["Symbol"].isin(SECTOR_MAP[top_sector])]

    weak_sell_pool = full_clean_df[
        (full_clean_df["Symbol"].isin(SECTOR_MAP[weak_sector]))
        & (full_clean_df["Buildup"] == "Short Buildup")
    ]
    if weak_sell_pool.empty:
        weak_sell_pool = full_clean_df[full_clean_df["Symbol"].isin(SECTOR_MAP[weak_sector])]

    best_buy = (
        rank_live_top_3(
            top_buy_pool, "BUY", sym_map, lot_map, token, aligned_only=True, vwap_only=True
        ).head(1)
        if not top_buy_pool.empty
        else pd.DataFrame()
    )
    best_sell = (
        rank_live_top_3(
            weak_sell_pool, "SELL", sym_map, lot_map, token, aligned_only=True, vwap_only=True
        ).head(1)
        if not weak_sell_pool.empty
        else pd.DataFrame()
    )
    return (top_sector, top_pct), (weak_sector, weak_pct), best_buy, best_sell


def log_paper_trade(row: dict, side: str, market_bias: str):
    raw_entry = row.get("Live_LTP") or row.get("Entry_Trigger") or row.get("Fut_Close")
    entry_price = round(float(raw_entry), 2)

    if side == "BUY":
        sl = round(entry_price * 0.985, 2)
        t1 = round(entry_price * 1.030, 2)
        t2 = round(entry_price * 1.048, 2)
    else:
        sl = round(entry_price * 1.015, 2)
        t1 = round(entry_price * 0.970, 2)
        t2 = round(entry_price * 0.952, 2)

    opt_entry = row.get("Option_LTP")
    opt_entry_val = round(float(opt_entry), 2) if opt_entry is not None and pd.notna(opt_entry) else None
    lot_size = int(row.get("Lot_Size", 1) or 1)

    trade = {
        "Date": now_ist().strftime("%Y-%m-%d %H:%M"),
        "Market_Bias": market_bias,
        "Symbol": row["Symbol"],
        "Side": side,
        "Option": row.get("Suggested_Option", "-"),
        "Expiry_Date": row.get("Expiry_Date", "-"),
        "Option_Key": row.get("Option_Key"),
        "Lot_Size": lot_size,
        "Option_Entry": opt_entry_val,
        "Option_Exit": None,
        "Entry_Price": entry_price,
        "Stop_Loss": sl,
        "Target_1": t1,
        "Target_2": t2,
        "Peak_Price": entry_price,
        "Trailing_Active": False,
        "Status": "Open",
        "Exit_Price": None,
        "Notes": "",
    }
    st.session_state.paper_trades.append(trade)
    opt_msg = f" | Opt ₹{opt_entry_val:,.2f} (Lot {lot_size})" if opt_entry_val is not None else ""
    st.toast(
        f"Logged Paper {side}: {row['Symbol']} ({trade['Option']} | {trade['Expiry_Date']}){opt_msg}",
        icon="📝",
    )
    st.rerun()


def suggest_strike(price: float) -> float:
    if price >= 10000:
        step = 250
    elif price >= 2500:
        step = 100
    elif price >= 1000:
        step = 20
    elif price >= 300:
        step = 10
    elif price >= 100:
        step = 5
    else:
        step = 2.5
    return round(round(price / step) * step, 1)


def add_trade_levels(row):
    price = row["Fut_Close"]
    buildup = row["Buildup"]
    strike = suggest_strike(price)
    if buildup in ("Long Buildup", "Short Covering"):
        entry = round(price * 1.003, 2)
        sl = round(price * 0.985, 2)
        t1 = round(price * 1.030, 2)
        t2 = round(price * 1.048, 2)
        opt = f"{strike:g} CE"
    elif buildup in ("Short Buildup", "Long Unwinding"):
        entry = round(price * 0.997, 2)
        sl = round(price * 1.015, 2)
        t1 = round(price * 0.970, 2)
        t2 = round(price * 0.952, 2)
        opt = f"{strike:g} PE"
    else:
        entry = sl = t1 = t2 = None
        opt = "-"
    return pd.Series([entry, sl, t1, t2, opt])


def process_institutional_data(
    fo_df: pd.DataFrame, cash_df: pd.DataFrame | None, ref_date: datetime | None = None
):
    if "FinInstrmTp" in fo_df.columns:
        fut = fo_df[fo_df["FinInstrmTp"].astype(str).str.strip() == "STF"].copy()
    else:
        return pd.DataFrame(), False

    num_cols = [
        "ClsPric",
        "PrvsClsgPric",
        "OpnIntrst",
        "ChngInOpnIntrst",
        "TtlTradgVol",
        "TtlTrfVal",
    ]
    for c in num_cols:
        if c in fut.columns:
            fut[c] = pd.to_numeric(fut[c], errors="coerce").fillna(0)

    fut["XpryDt"] = pd.to_datetime(fut["XpryDt"], errors="coerce")
    fut = fut.sort_values(["TckrSymb", "XpryDt"])

    check_dt = ref_date if ref_date is not None else now_ist().replace(tzinfo=None)
    use_next_month = check_dt.day > 20

    if use_next_month:
        next_month_fut = fut[
            (fut["XpryDt"].dt.year > check_dt.year)
            | (
                (fut["XpryDt"].dt.year == check_dt.year)
                & (fut["XpryDt"].dt.month > check_dt.month)
            )
        ]
        selected_fut = next_month_fut.groupby("TckrSymb", as_index=False).first()[
            ["TckrSymb", "XpryDt", "ClsPric", "PrvsClsgPric"]
        ]
        fallback_fut = fut.groupby("TckrSymb", as_index=False).first()[
            ["TckrSymb", "XpryDt", "ClsPric", "PrvsClsgPric"]
        ]
        near_fut = pd.concat([selected_fut, fallback_fut], ignore_index=True).drop_duplicates(
            subset=["TckrSymb"], keep="first"
        )
    else:
        near_fut = fut.groupby("TckrSymb", as_index=False).first()[
            ["TckrSymb", "XpryDt", "ClsPric", "PrvsClsgPric"]
        ]

    near_fut["Expiry_Date"] = near_fut["XpryDt"].dt.strftime("%d-%b-%Y").fillna("-")
    near_fut["Price_Chg_%"] = pd.to_numeric(
        (near_fut["ClsPric"] - near_fut["PrvsClsgPric"])
        / near_fut["PrvsClsgPric"].replace(0, float("nan"))
        * 100,
        errors="coerce",
    ).round(2)

    oi_agg = fut.groupby("TckrSymb", as_index=False).agg(
        Total_OI=("OpnIntrst", "sum"),
        Chg_OI=("ChngInOpnIntrst", "sum"),
        Turnover_Cr=("TtlTrfVal", lambda s: round(s.sum() / 1e7, 2)),
    )
    oi_agg["Prev_OI"] = oi_agg["Total_OI"] - oi_agg["Chg_OI"]
    oi_agg["OI_Chg_%"] = pd.to_numeric(
        oi_agg["Chg_OI"] / oi_agg["Prev_OI"].replace(0, float("nan")) * 100,
        errors="coerce",
    ).round(2)

    merged = near_fut.merge(oi_agg, on="TckrSymb", how="inner")

    def classify(row):
        p, oi = row["Price_Chg_%"], row["OI_Chg_%"]
        if pd.isna(p) or pd.isna(oi):
            return "Neutral"
        if p > 0 and oi > 0:
            return "Long Buildup"
        elif p < 0 and oi > 0:
            return "Short Buildup"
        elif p > 0 and oi < 0:
            return "Short Covering"
        elif p < 0 and oi < 0:
            return "Long Unwinding"
        return "Neutral"

    merged["Buildup"] = merged.apply(classify, axis=1)

    if cash_df is not None and "SYMBOL" in cash_df.columns and "SERIES" in cash_df.columns:
        eq = cash_df[cash_df["SERIES"] == "EQ"].copy()
        eq["DELIV_PER"] = pd.to_numeric(eq.get("DELIV_PER", 0), errors="coerce").fillna(0)
        eq["DELIV_QTY"] = pd.to_numeric(eq.get("DELIV_QTY", 0), errors="coerce").fillna(0)
        vol_col = "TTL_TRD_QNTY" if "TTL_TRD_QNTY" in eq.columns else None
        if vol_col:
            eq["Prev_Vol"] = pd.to_numeric(eq[vol_col], errors="coerce").fillna(0)
        else:
            eq["Prev_Vol"] = 0
        merged = merged.merge(
            eq[["SYMBOL", "DELIV_PER", "DELIV_QTY", "Prev_Vol"]].rename(
                columns={"SYMBOL": "TckrSymb"}
            ),
            on="TckrSymb",
            how="left",
        )
    else:
        merged["DELIV_PER"] = 0.0
        merged["DELIV_QTY"] = 0
        merged["Prev_Vol"] = 0

    merged["DELIV_PER"] = merged["DELIV_PER"].fillna(0).round(2)
    merged["Prev_Vol"] = merged["Prev_Vol"].fillna(0)
    merged = merged.rename(columns={"TckrSymb": "Symbol", "ClsPric": "Fut_Close"})

    merged[["Entry_Trigger", "Stop_Loss", "Target_1", "Target_2", "Suggested_Option"]] = merged.apply(
        add_trade_levels, axis=1
    )

    cols = [
        "Symbol",
        "Buildup",
        "Fut_Close",
        "Price_Chg_%",
        "OI_Chg_%",
        "DELIV_PER",
        "Prev_Vol",
        "Turnover_Cr",
        "Entry_Trigger",
        "Stop_Loss",
        "Target_1",
        "Target_2",
        "Suggested_Option",
        "Expiry_Date",
        "Total_OI",
        "Chg_OI",
    ]
    return (
        merged[cols].sort_values("Turnover_Cr", ascending=False).reset_index(drop=True),
        use_next_month,
    )


def highlight_pnl(val):
    if pd.isna(val) or not isinstance(val, (int, float)):
        return ""
    if val > 0:
        return "color: #00C853; font-weight: 600;"
    elif val < 0:
        return "color: #D50000; font-weight: 600;"
    return ""


def square_off_single_trade(idx: int, sym_map: dict, token: str):
    if idx < 0 or idx >= len(st.session_state.paper_trades):
        return False
    t = st.session_state.paper_trades[idx]
    exit_raw = t.get("Exit_Price")
    if exit_raw is not None and pd.notna(exit_raw):
        return False
    sym = t["Symbol"]
    ltp, _, _ = get_live_quote_smart(sym, sym_map, token)
    exit_price = ltp if ltp is not None else float(t["Entry_Price"])
    opt_key = t.get("Option_Key")
    opt_ltp = None
    if token and opt_key:
        opt_ltp, _ = fetch_upstox_quote(str(opt_key), token)
    t["Exit_Price"] = round(exit_price, 2)
    if opt_ltp is not None:
        t["Option_Exit"] = round(opt_ltp, 2)
    t["Status"] = "⏹️ Manual Exit"
    return True


def square_off_trades(sym_map: dict, token: str, mode: str, market_bias: str):
    closed_cnt = 0
    for t in st.session_state.paper_trades:
        exit_raw = t.get("Exit_Price")
        if exit_raw is not None and pd.notna(exit_raw):
            continue
        side = t["Side"]
        is_misaligned = (market_bias == "BULLISH" and side == "SELL") or (
            market_bias == "BEARISH" and side == "BUY"
        )
        if mode == "Square-Off Misaligned Only" and not is_misaligned:
            continue
        sym = t["Symbol"]
        ltp, _, _ = get_live_quote_smart(sym, sym_map, token)
        exit_price = ltp if ltp is not None else float(t["Entry_Price"])
        opt_key = t.get("Option_Key")
        opt_ltp = None
        if token and opt_key:
            opt_ltp, _ = fetch_upstox_quote(str(opt_key), token)
        t["Exit_Price"] = round(exit_price, 2)
        if opt_ltp is not None:
            t["Option_Exit"] = round(opt_ltp, 2)
        t["Status"] = (
            "🕒 EOD Misaligned Exit"
            if mode == "Square-Off Misaligned Only"
            else "🕒 EOD Square-Off (All)"
        )
        closed_cnt += 1
    return closed_cnt


def render_paper_trade_table(
    sym_map: dict,
    token: str,
    protect_on: bool = True,
    protect_pct: float = 1.5,
    protect_mode: str = "Auto-Book Profit",
    trail_gap_pct: float = 1.0,
    eod_sqoff_on: bool = True,
    eod_sqoff_mode: str = "Square-Off ALL Open Trades",
):
    if not st.session_state.paper_trades:
        st.info(
            "No paper trades logged yet. Go to **🎯 Smart Trade Plans (EOD + Live)** and tap "
            "**📝 Paper BUY / SELL** on 1–2 setups at 9:30 AM to start your 1-week review."
        )
        return

    current_ist = now_ist()
    is_eod_time = (current_ist.hour > 15) or (current_ist.hour == 15 and current_ist.minute >= 15)
    market_bias, nifty_ltp, nifty_pct, nifty_src = get_market_bias(sym_map, token)

    if eod_sqoff_on and is_eod_time:
        st.warning(
            f"🕒 **3:15 PM IST Square-Off Window Active** ({current_ist.strftime('%I:%M %p IST')}) — "
            f"Market Bias: **{market_bias}**"
            + (f" (Nifty {nifty_pct:+.2f}%)" if nifty_pct is not None else "")
            + f" | Mode: **{eod_sqoff_mode}**"
        )

    rows = []
    open_indices = []
    wins = 0
    losses = 0
    open_count = 0
    total_opt_pnl_rs = 0.0
    total_trade_val_rs = 0.0
    has_any_opt = False

    for i, t in enumerate(st.session_state.paper_trades):
        sym = t["Symbol"]
        side = t["Side"]
        entry = float(t["Entry_Price"])
        sl = float(t["Stop_Loss"])
        t1 = float(t["Target_1"])
        t2_raw = t.get("Target_2")
        t2 = (
            float(t2_raw)
            if t2_raw is not None and pd.notna(t2_raw)
            else (round(entry * 1.048, 2) if side == "BUY" else round(entry * 0.952, 2))
        )

        peak_raw = t.get("Peak_Price")
        peak_price = float(peak_raw) if peak_raw is not None and pd.notna(peak_raw) else entry
        trailing_raw = t.get("Trailing_Active", False)
        trailing_active = str(trailing_raw).lower() in ("true", "1", "yes")

        exit_raw = t.get("Exit_Price")
        is_closed = exit_raw is not None and pd.notna(exit_raw)
        status_saved = str(t.get("Status", "Open"))

        ltp, _, src = get_live_quote_smart(sym, sym_map, token)
        live_price = ltp if ltp is not None else entry

        opt_key = t.get("Option_Key")
        opt_entry_raw = t.get("Option_Entry")
        opt_exit_raw = t.get("Option_Exit")
        lot_size = int(t.get("Lot_Size", 1) or 1) if pd.notna(t.get("Lot_Size", 1)) else 1
        opt_entry = float(opt_entry_raw) if opt_entry_raw is not None and pd.notna(opt_entry_raw) else None
        opt_ltp = None
        if token and opt_key and not is_closed:
            fetched_opt_ltp, _ = fetch_upstox_quote(str(opt_key), token)
            opt_ltp = fetched_opt_ltp
        elif is_closed and opt_exit_raw is not None and pd.notna(opt_exit_raw):
            opt_ltp = float(opt_exit_raw)

        # Auto 3:15 PM IST Square-Off Check (before SL/Target evaluation)
        if not is_closed and eod_sqoff_on and is_eod_time:
            is_misaligned = (market_bias == "BULLISH" and side == "SELL") or (
                market_bias == "BEARISH" and side == "BUY"
            )
            if eod_sqoff_mode == "Square-Off ALL Open Trades" or (
                eod_sqoff_mode == "Square-Off Misaligned Only" and is_misaligned
            ):
                t["Exit_Price"] = round(live_price, 2)
                if opt_ltp is not None:
                    t["Option_Exit"] = round(opt_ltp, 2)
                t["Status"] = (
                    "🕒 3:15 PM Square-Off (All)"
                    if eod_sqoff_mode == "Square-Off ALL Open Trades"
                    else f"🕒 3:15 PM Misaligned Exit ({market_bias})"
                )
                exit_raw = t["Exit_Price"]
                status_saved = t["Status"]
                is_closed = True

        if is_closed:
            auto_status = status_saved
            pnl_ref = (
                (opt_ltp - opt_entry)
                if (opt_entry is not None and opt_ltp is not None)
                else ((float(exit_raw) - entry) if side == "BUY" else (entry - float(exit_raw)))
            )
            if pnl_ref > 0:
                wins += 1
            elif pnl_ref < 0:
                losses += 1
        else:
            if side == "BUY":
                if live_price > peak_price:
                    peak_price = live_price
                peak_gain_pct = ((peak_price - entry) / entry) * 100 if entry else 0.0
                live_gain_pct = ((live_price - entry) / entry) * 100 if entry else 0.0
                be_triggered = False

                if protect_on and (live_gain_pct >= protect_pct or peak_gain_pct >= protect_pct):
                    if protect_mode == "Auto-Book Profit" and live_gain_pct >= protect_pct:
                        auto_status = f"💰 Profit Booked ({protect_pct:.1f}%+)"
                        t["Exit_Price"] = round(live_price, 2)
                        if opt_ltp is not None:
                            t["Option_Exit"] = round(opt_ltp, 2)
                        wins += 1
                        is_closed = True
                    elif protect_mode == "Continuous Trail SL (Follows Profit)":
                        trailing_active = True
                        be_triggered = True
                        trailed_sl = round(peak_price * (1 - trail_gap_pct / 100.0), 2)
                        sl = max(sl, entry, trailed_sl)
                    else:
                        sl = max(sl, entry)
                        be_triggered = True

                if not is_closed:
                    if live_price >= t1:
                        trailing_active = True
                        sl = max(sl, entry)
                    if trailing_active and protect_mode != "Continuous Trail SL (Follows Profit)":
                        trailed_sl = round(peak_price * 0.985, 2)
                        sl = max(sl, trailed_sl)

                    if live_price >= t2:
                        auto_status = "🎯 Target 2 Hit (Booked)"
                        t["Exit_Price"] = round(live_price, 2)
                        if opt_ltp is not None:
                            t["Option_Exit"] = round(opt_ltp, 2)
                        wins += 1
                        is_closed = True
                    elif live_price <= sl:
                        if trailing_active and sl > entry:
                            auto_status = "🔒 Trailed SL Hit (Booked)"
                            wins += 1
                        elif (be_triggered or trailing_active) and sl == entry:
                            auto_status = "🛡️ Breakeven SL Hit (Protected)"
                            wins += 1
                        else:
                            auto_status = "🛑 Stop-Loss Hit (Loss)"
                            losses += 1
                        t["Exit_Price"] = round(sl, 2)
                        if opt_ltp is not None:
                            t["Option_Exit"] = round(opt_ltp, 2)
                        is_closed = True
                    else:
                        if trailing_active and sl > entry:
                            auto_status = "🔄 Open (SL Trailed)"
                        elif be_triggered or trailing_active:
                            auto_status = "🛡️ Open (SL at Cost)"
                        else:
                            auto_status = "🟡 Open"
                        open_count += 1
                        open_indices.append(i)
            else:
                if live_price < peak_price:
                    peak_price = live_price
                peak_gain_pct = ((entry - peak_price) / entry) * 100 if entry else 0.0
                live_gain_pct = ((entry - live_price) / entry) * 100 if entry else 0.0
                be_triggered = False

                if protect_on and (live_gain_pct >= protect_pct or peak_gain_pct >= protect_pct):
                    if protect_mode == "Auto-Book Profit" and live_gain_pct >= protect_pct:
                        auto_status = f"💰 Profit Booked ({protect_pct:.1f}%+)"
                        t["Exit_Price"] = round(live_price, 2)
                        if opt_ltp is not None:
                            t["Option_Exit"] = round(opt_ltp, 2)
                        wins += 1
                        is_closed = True
                    elif protect_mode == "Continuous Trail SL (Follows Profit)":
                        trailing_active = True
                        be_triggered = True
                        trailed_sl = round(peak_price * (1 + trail_gap_pct / 100.0), 2)
                        sl = min(sl, entry, trailed_sl)
                    else:
                        sl = min(sl, entry)
                        be_triggered = True

                if not is_closed:
                    if live_price <= t1:
                        trailing_active = True
                        sl = min(sl, entry)
                    if trailing_active and protect_mode != "Continuous Trail SL (Follows Profit)":
                        trailed_sl = round(peak_price * 1.015, 2)
                        sl = min(sl, trailed_sl)

                    if live_price <= t2:
                        auto_status = "🎯 Target 2 Hit (Booked)"
                        t["Exit_Price"] = round(live_price, 2)
                        if opt_ltp is not None:
                            t["Option_Exit"] = round(opt_ltp, 2)
                        wins += 1
                        is_closed = True
                    elif live_price >= sl:
                        if trailing_active and sl < entry:
                            auto_status = "🔒 Trailed SL Hit (Booked)"
                            wins += 1
                        elif (be_triggered or trailing_active) and sl == entry:
                            auto_status = "🛡️ Breakeven SL Hit (Protected)"
                            wins += 1
                        else:
                            auto_status = "🛑 Stop-Loss Hit (Loss)"
                            losses += 1
                        t["Exit_Price"] = round(sl, 2)
                        if opt_ltp is not None:
                            t["Option_Exit"] = round(opt_ltp, 2)
                        is_closed = True
                    else:
                        if trailing_active and sl < entry:
                            auto_status = "🔄 Open (SL Trailed)"
                        elif be_triggered or trailing_active:
                            auto_status = "🛡️ Open (SL at Cost)"
                        else:
                            auto_status = "🟡 Open"
                        open_count += 1
                        open_indices.append(i)

            t["Stop_Loss"] = round(sl, 2)
            t["Peak_Price"] = round(peak_price, 2)
            t["Trailing_Active"] = trailing_active
            t["Status"] = auto_status

        trade_val_rs = None
        if opt_entry is not None:
            trade_val_rs = round(opt_entry * lot_size, 2)
            total_trade_val_rs += trade_val_rs

        opt_pnl_rs = None
        opt_pnl_pct = None
        if opt_entry is not None and opt_entry > 0 and opt_ltp is not None:
            opt_pnl_rs = round((opt_ltp - opt_entry) * lot_size, 2)
            opt_pnl_pct = round(((opt_ltp - opt_entry) / opt_entry) * 100, 2)
            total_opt_pnl_rs += opt_pnl_rs
            has_any_opt = True

        rows.append(
            {
                "#": i + 1,
                "Symbol": sym,
                "Side": side,
                "Option": t.get("Option", "-"),
                "Expiry": t.get("Expiry_Date", "-"),
                "Lot": lot_size,
                "Opt_Entry": opt_entry,
                "Opt_LTP": opt_ltp,
                "Trade_Value_₹": trade_val_rs,
                "Opt_P&L_₹": opt_pnl_rs,
                "Opt_P&L_%": opt_pnl_pct,
                "Status": auto_status,
                "Feed": src,
            }
        )

    closed_count = wins + losses
    win_rate = round((wins / closed_count) * 100, 1) if closed_count > 0 else 0.0

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Logged", len(rows))
    m2.metric("Open / Closed", f"{open_count} / {closed_count}")
    m3.metric("Wins / Losses", f"{wins} / {losses}")
    m4.metric(
        "Option P&L (1 lot)",
        f"₹{total_opt_pnl_rs:+,.2f}" if has_any_opt else "—",
    )

    summary_row = {
        "#": "—",
        "Symbol": "TOTAL",
        "Side": f"{open_count} Open",
        "Option": f"{wins}W / {losses}L",
        "Expiry": "—",
        "Lot": None,
        "Opt_Entry": None,
        "Opt_LTP": None,
        "Trade_Value_₹": round(total_trade_val_rs, 2) if has_any_opt else None,
        "Opt_P&L_₹": round(total_opt_pnl_rs, 2) if has_any_opt else None,
        "Opt_P&L_%": None,
        "Status": f"Win Rate: {win_rate}%",
        "Feed": "—",
    }
    paper_df = pd.DataFrame(rows + [summary_row])[
        [
            "#",
            "Symbol",
            "Side",
            "Option",
            "Expiry",
            "Lot",
            "Opt_Entry",
            "Opt_LTP",
            "Trade_Value_₹",
            "Opt_P&L_₹",
            "Opt_P&L_%",
            "Status",
            "Feed",
        ]
    ]

    styled_df = paper_df.style.map(
        highlight_pnl, subset=["Opt_P&L_₹", "Opt_P&L_%"]
    ).format(
        {
            "Lot": lambda x: f"{int(x)}" if pd.notna(x) else "—",
            "Opt_Entry": lambda x: f"₹{x:,.2f}" if pd.notna(x) else "—",
            "Opt_LTP": lambda x: f"₹{x:,.2f}" if pd.notna(x) else "—",
            "Trade_Value_₹": lambda x: f"₹{x:,.2f}" if pd.notna(x) else "—",
            "Opt_P&L_₹": lambda x: f"₹{x:+,.2f}" if pd.notna(x) else "—",
            "Opt_P&L_%": lambda x: f"{x:+.2f}%" if pd.notna(x) else "—",
        }
    )

    st.dataframe(styled_df, use_container_width=True, hide_index=True)

    # Individual Manual Square-Off Buttons for Each Open Trade
    if open_indices:
        st.markdown("**⏹️ Manual Square-Off (Individual Open Trades)**")
        per_row = 4
        for start in range(0, len(open_indices), per_row):
            chunk = open_indices[start : start + per_row]
            btn_cols = st.columns(per_row)
            for col_idx, trade_idx in enumerate(chunk):
                t_obj = st.session_state.paper_trades[trade_idx]
                lbl = f"⏹️ Exit #{trade_idx + 1} {t_obj['Symbol']}"
                if btn_cols[col_idx].button(
                    lbl,
                    key=f"sqoff_single_{trade_idx}_{t_obj['Symbol']}",
                    use_container_width=True,
                ):
                    if square_off_single_trade(trade_idx, sym_map, token):
                        st.toast(
                            f"Squared off #{trade_idx + 1} {t_obj['Symbol']} ({t_obj.get('Option', '-')}).",
                            icon="⏹️",
                        )
                        st.rerun()

    st.caption(
        f"Last checked at: **{current_ist.strftime('%I:%M:%S %p IST')}** | "
        f"Live Market Bias: **{market_bias}**"
        + (f" (Nifty {nifty_pct:+.2f}%)" if nifty_pct is not None else "")
    )

    export_df = pd.DataFrame(st.session_state.paper_trades)
    st.download_button(
        "⬇️ Export Paper Log CSV (Backup for Next Day)",
        export_df.to_csv(index=False).encode("utf-8"),
        file_name=f"fno_paper_log_{current_ist.strftime('%Y%m%d')}.csv",
        mime="text/csv",
    )


@st.fragment(run_every=60)
def live_paper_trade_fragment(
    sym_map: dict,
    token: str,
    protect_on: bool,
    protect_pct: float,
    protect_mode: str,
    trail_gap_pct: float,
    eod_sqoff_on: bool,
    eod_sqoff_mode: str,
):
    render_paper_trade_table(
        sym_map,
        token,
        protect_on,
        protect_pct,
        protect_mode,
        trail_gap_pct,
        eod_sqoff_on,
        eod_sqoff_mode,
    )


def render_smart_plans(
    clean_df: pd.DataFrame,
    full_clean_df: pd.DataFrame,
    sym_map: dict,
    lot_map: dict,
    token: str,
    check_live: bool,
    aligned_only: bool,
    vwap_only: bool,
    market_mode: str,
    fii_summary: str,
):
    open_slots = count_open_paper_trades()

    if check_live:
        market_mode, nifty_ltp, nifty_pct, nifty_src = get_market_bias(sym_map, token)

        # Trade Day / No-Trade Day Banner with FII Index Futures Long-Short Ratio
        if open_slots >= MAX_OPEN_TRADES:
            st.warning(
                f"🟠 **SLOT FULL ({open_slots}/{MAX_OPEN_TRADES} Open) — MANAGE ONLY** | "
                + (
                    f"Nifty 50: **{nifty_ltp:,.2f} ({nifty_pct:+.2f}%)** [{nifty_src}] | "
                    if nifty_ltp is not None
                    else ""
                )
                + f"{fii_summary}"
            )
        elif market_mode == "BULLISH":
            st.success(
                f"🟢 **ACTIVE TRADE DAY — BULLISH** | Nifty 50: **{nifty_ltp:,.2f} ({nifty_pct:+.2f}%)** [{nifty_src}] | "
                f"{fii_summary} | Slots: **{open_slots}/{MAX_OPEN_TRADES} open**"
            )
        elif market_mode == "BEARISH":
            st.error(
                f"🔴 **ACTIVE TRADE DAY — BEARISH** | Nifty 50: **{nifty_ltp:,.2f} ({nifty_pct:+.2f}%)** [{nifty_src}] | "
                f"{fii_summary} | Slots: **{open_slots}/{MAX_OPEN_TRADES} open**"
            )
        else:
            st.warning(
                f"🟡 **NO-TRADE / WAIT DAY — SIDEWAYS** | "
                + (
                    f"Nifty 50: **{nifty_ltp:,.2f} ({nifty_pct:+.2f}%)** [{nifty_src}] | "
                    if nifty_ltp is not None
                    else ""
                )
                + f"{fii_summary} | Slots: **{open_slots}/{MAX_OPEN_TRADES} open**"
            )

        # Sector Rotation Spotlight (scans expanded SECTOR_MAP)
        top_sec, weak_sec, rot_buy, rot_sell = get_sector_rotation_picks(
            full_clean_df, sym_map, lot_map, token
        )
        if top_sec and weak_sec:
            st.markdown("#### 🔁 Sector Rotation Spotlight (1 Strongest BUY + 1 Weakest SELL)")
            r_col1, r_col2 = st.columns(2)
            with r_col1:
                st.success(f"**Strongest Sector:** {top_sec[0]} ({top_sec[1]:+.2f}%)")
                if not rot_buy.empty:
                    b = rot_buy.iloc[0]
                    opt_p = f"₹{b['Option_LTP']:,.2f}" if pd.notna(b.get("Option_LTP")) else "—"
                    st.write(
                        f"**BUY {b['Symbol']}** (`{b['Suggested_Option']}`) — {b.get('Setup_Type', '')}\n\n"
                        f"Option LTP: **{opt_p}** | Lot: **{b.get('Lot_Size', 1)}** | RVOL: **{b.get('RVOL', '—')}** | {b.get('VWAP_Status', '—')}"
                    )
                    if st.button(f"📝 Paper BUY {b['Symbol']}", key=f"rot_buy_{b['Symbol']}"):
                        log_paper_trade(b.to_dict(), "BUY", market_mode)
                else:
                    st.caption("No stock in this sector clears your filters right now.")

            with r_col2:
                st.error(f"**Weakest Sector:** {weak_sec[0]} ({weak_sec[1]:+.2f}%)")
                if not rot_sell.empty:
                    s = rot_sell.iloc[0]
                    opt_p = f"₹{s['Option_LTP']:,.2f}" if pd.notna(s.get("Option_LTP")) else "—"
                    st.write(
                        f"**SELL {s['Symbol']}** (`{s['Suggested_Option']}`) — {s.get('Setup_Type', '')}\n\n"
                        f"Option LTP: **{opt_p}** | Lot: **{s.get('Lot_Size', 1)}** | RVOL: **{s.get('RVOL', '—')}** | {s.get('VWAP_Status', '—')}"
                    )
                    if st.button(f"📝 Paper SELL {s['Symbol']}", key=f"rot_sell_{s['Symbol']}"):
                        log_paper_trade(s.to_dict(), "SELL", market_mode)
                else:
                    st.caption("No stock in this sector clears your filters right now.")

    # Full non-banned F&O pool so big intraday Vol Shockers & day-1 movers are never missed
    sell_pool = clean_df.copy()
    buy_pool = clean_df.copy()

    if check_live:
        with st.spinner("Scanning all non-banned F&O stocks with live Upstox quotes, RVOL, VWAP & volume..."):
            top_sell = rank_live_top_3(
                sell_pool, "SELL", sym_map, lot_map, token, aligned_only, vwap_only
            )
            top_buy = rank_live_top_3(
                buy_pool, "BUY", sym_map, lot_map, token, aligned_only, vwap_only
            )
    else:
        top_sell = sell_pool[sell_pool["Buildup"] == "Short Buildup"].head(3)
        top_buy = buy_pool[buy_pool["Buildup"] == "Long Buildup"].head(3)

    plan_cols = [
        "Symbol",
        "Suggested_Option",
        "Expiry_Date",
        "OI_Chg_%",
        "DELIV_PER",
    ]
    if check_live:
        plan_cols = [
            "Symbol",
            "Setup_Type",
            "Suggested_Option",
            "Expiry_Date",
            "Option_LTP",
            "Option_IV_%",
            "Lot_Size",
            "RVOL",
            "VWAP_Status",
            "Live_Alignment",
            "Live_Status",
            "OI_Chg_%",
            "DELIV_PER",
            "Feed",
        ]

    def show_buy_block(is_primary: bool):
        label = (
            "### 🔺 Top 3 Buy Setups (PRIMARY FOCUS — Call / Long)"
            if is_primary
            else "### 🔺 Top 3 Buy Setups (Secondary / Counter-Trend)"
        )
        st.markdown(label)
        if top_buy.empty:
            st.caption("No Buy setups match the current filters/sectors.")
            return
        st.dataframe(top_buy[plan_cols], use_container_width=True, hide_index=True)
        btn_cols = st.columns(len(top_buy))
        for idx, (_, r) in enumerate(top_buy.iterrows()):
            if btn_cols[idx].button(
                f"📝 Paper BUY {r['Symbol']}",
                key=f"p_buy_{r['Symbol']}",
            ):
                log_paper_trade(r.to_dict(), "BUY", market_mode)

    def show_sell_block(is_primary: bool):
        label = (
            "### 🔻 Top 3 Sell Setups (PRIMARY FOCUS — Put / Short)"
            if is_primary
            else "### 🔻 Top 3 Sell Setups (Secondary / Counter-Trend)"
        )
        st.markdown(label)
        if top_sell.empty:
            st.caption("No Sell setups match the current filters/sectors.")
            return
        st.dataframe(top_sell[plan_cols], use_container_width=True, hide_index=True)
        btn_cols = st.columns(len(top_sell))
        for idx, (_, r) in enumerate(top_sell.iterrows()):
            if btn_cols[idx].button(
                f"📝 Paper SELL {r['Symbol']}",
                key=f"p_sell_{r['Symbol']}",
            ):
                log_paper_trade(r.to_dict(), "SELL", market_mode)

    if market_mode == "BEARISH":
        show_sell_block(is_primary=True)
        show_buy_block(is_primary=False)
    elif market_mode == "BULLISH":
        show_buy_block(is_primary=True)
        show_sell_block(is_primary=False)
    else:
        show_sell_block(is_primary=False)
        show_buy_block(is_primary=False)

    st.caption(
        f"Legend: **🔥 ≥2.0x / ⚡ ≥1.5x** = RVOL Volume Shocker  |  "
        f"**✅ EOD + Live** = Strict EOD Buildup + ≥50% Delivery + ≥2% OI  |  "
        f"**O≈L / O≈H** = Clean Trend Open  •  "
        f"Updated: **{now_ist().strftime('%I:%M:%S %p IST')}**"
    )


@st.fragment(run_every=60)
def live_smart_plans_fragment(
    clean_df: pd.DataFrame,
    full_clean_df: pd.DataFrame,
    sym_map: dict,
    lot_map: dict,
    token: str,
    check_live: bool,
    aligned_only: bool,
    vwap_only: bool,
    market_mode: str,
    fii_summary: str,
):
    render_smart_plans(
        clean_df,
        full_clean_df,
        sym_map,
        lot_map,
        token,
        check_live,
        aligned_only,
        vwap_only,
        market_mode,
        fii_summary,
    )


def render_gtt_order_sheet(
    sym_map: dict,
    token: str,
    trail_gap_pct: float = 1.0,
    profit_target_pct: float = 1.5,
    default_delta: float = 0.50,
):
    open_trades = [
        t
        for t in st.session_state.paper_trades
        if t.get("Exit_Price") is None or pd.isna(t.get("Exit_Price"))
    ]
    if not open_trades:
        st.info(
            "No open trades found. Load your saved CSV in **📝 Paper Trade** or log a setup from "
            "**🎯 Smart Trade Plans** to generate ready-to-place Upstox GTT numbers."
        )
        return

    sheet_rows = []
    for t in open_trades:
        sym = t["Symbol"]
        side = t["Side"]
        opt_label = t.get("Option", "-")
        expiry = t.get("Expiry_Date", "-")
        lot = int(t.get("Lot_Size", 1) or 1) if pd.notna(t.get("Lot_Size", 1)) else 1

        entry_spot = float(t["Entry_Price"])
        sl_spot = float(t["Stop_Loss"])
        t_auto_spot = (
            round(entry_spot * (1 + profit_target_pct / 100.0), 2)
            if side == "BUY"
            else round(entry_spot * (1 - profit_target_pct / 100.0), 2)
        )

        opt_entry_raw = t.get("Option_Entry")
        opt_entry = (
            float(opt_entry_raw)
            if opt_entry_raw is not None and pd.notna(opt_entry_raw)
            else None
        )
        opt_key = t.get("Option_Key")

        spot_ltp, _, _ = get_live_quote_smart(sym, sym_map, token)
        live_spot = spot_ltp if spot_ltp is not None else entry_spot

        opt_ltp = None
        if token and opt_key:
            opt_ltp, _ = fetch_upstox_quote(str(opt_key), token)
        if opt_ltp is None:
            opt_ltp = opt_entry

        live_pnl_rs = None
        live_pnl_pct = None
        if opt_entry is not None and opt_entry > 0 and opt_ltp is not None:
            live_pnl_rs = round((opt_ltp - opt_entry) * lot, 2)
            live_pnl_pct = round(((opt_ltp - opt_entry) / opt_entry) * 100, 2)

        delta_est = default_delta
        if opt_entry is not None and opt_ltp is not None:
            spot_move = (live_spot - entry_spot) if side == "BUY" else (entry_spot - live_spot)
            opt_move = opt_ltp - opt_entry
            if abs(spot_move) >= entry_spot * 0.005 and opt_move > 0:
                calc_delta = opt_move / spot_move
                if 0.15 <= calc_delta <= 0.95:
                    delta_est = round(calc_delta, 2)

        if opt_entry is not None and opt_entry > 0:
            if side == "BUY":
                sl_dist_spot = sl_spot - entry_spot
                t_auto_dist_spot = t_auto_spot - entry_spot
            else:
                sl_dist_spot = entry_spot - sl_spot
                t_auto_dist_spot = entry_spot - t_auto_spot

            opt_sl_trigger = max(0.10, round(opt_entry + sl_dist_spot * delta_est, 2))
            opt_t_auto = max(0.10, round(opt_entry + t_auto_dist_spot * delta_est, 2))

            sl_pct = round(((opt_sl_trigger - opt_entry) / opt_entry) * 100, 1)
            tgt_pct = round(((opt_t_auto - opt_entry) / opt_entry) * 100, 1)

            base_ltp = opt_ltp if opt_ltp is not None else opt_entry
            raw_gap = round((live_spot * (trail_gap_pct / 100.0)) * delta_est, 2)
            min_upstox_gap = round(abs(base_ltp - opt_sl_trigger) * 0.10, 2)
            trail_gap_rs = max(0.05, round(max(raw_gap, min_upstox_gap), 2))
            trail_gap_pct_opt = round((trail_gap_rs / opt_entry) * 100, 1)

            capital_rs = round(opt_entry * lot, 2)
            est_risk_rs = round((opt_sl_trigger - opt_entry) * lot, 2)
            est_reward_rs = round((opt_t_auto - opt_entry) * lot, 2)

            box1_entry = f"₹{opt_entry:,.2f}"
            box2_sl = f"₹{opt_sl_trigger:,.2f} ({sl_pct:+.1f}%)"
            box3_tsl = f"₹{trail_gap_rs:,.2f} ({trail_gap_pct_opt:.1f}%)"
            box4_tgt = f"₹{opt_t_auto:,.2f} ({tgt_pct:+.1f}%)"
        else:
            capital_rs = est_risk_rs = est_reward_rs = None
            box1_entry = box2_sl = box3_tsl = box4_tgt = "—"

        sheet_rows.append(
            {
                "Contract": f"{sym} {expiry} {opt_label}",
                "Qty (Lot)": lot,
                "Capital (₹)": capital_rs,
                "1. Place Order If (Entry)": box1_entry,
                "Live Opt LTP": opt_ltp,
                "Live P&L (₹)": live_pnl_rs,
                "Live P&L (%)": live_pnl_pct,
                "2. Stop-Loss (Sell)": box2_sl,
                "3. Trailing SL (Gap)": box3_tsl,
                "4. Target (Sell)": box4_tgt,
                "Est_Risk (₹)": est_risk_rs,
                "Est_Reward (₹)": est_reward_rs,
                "Est_Delta": delta_est,
            }
        )

    df_gtt = pd.DataFrame(sheet_rows)
    styled_gtt = df_gtt.style.map(
        highlight_pnl, subset=["Live P&L (₹)", "Live P&L (%)"]
    ).format(
        {
            "Qty (Lot)": lambda x: f"{int(x)}",
            "Capital (₹)": lambda x: f"₹{x:,.2f}" if pd.notna(x) else "—",
            "Live Opt LTP": lambda x: f"₹{x:,.2f}" if pd.notna(x) else "—",
            "Live P&L (₹)": lambda x: f"₹{x:+,.2f}" if pd.notna(x) else "—",
            "Live P&L (%)": lambda x: f"{x:+.2f}%" if pd.notna(x) else "—",
            "Est_Risk (₹)": lambda x: f"₹{x:+,.2f}" if pd.notna(x) else "—",
            "Est_Reward (₹)": lambda x: f"₹{x:+,.2f}" if pd.notna(x) else "—",
            "Est_Delta": lambda x: f"{x:.2f}",
        }
    )
    st.dataframe(styled_gtt, use_container_width=True, hide_index=True)

    st.markdown("#### 📌 Quick Copy Cards (Upstox GTT Order Form)")
    for row in sheet_rows:
        ltp_str = f"₹{row['Live Opt LTP']:,.2f}" if pd.notna(row["Live Opt LTP"]) else "—"
        pnl_str = (
            f"₹{row['Live P&L (₹)']:+,.2f} ({row['Live P&L (%)']:+.2f}%)"
            if pd.notna(row["Live P&L (₹)"])
            else "—"
        )
        with st.container(border=True):
            st.markdown(
                f"**{row['Contract']}** &nbsp;|&nbsp; Qty: **{row['Qty (Lot)']}** &nbsp;|&nbsp; "
                f"Live LTP: **{ltp_str}** &nbsp;|&nbsp; Live P&L: **{pnl_str}** &nbsp;|&nbsp; Delta: `{row['Est_Delta']:.2f}`"
            )
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("1. Place Order If (Entry)", row["1. Place Order If (Entry)"])
            c2.metric("2. Stop-Loss (Sell)", row["2. Stop-Loss (Sell)"])
            c3.metric("3. Trailing SL (Gap)", row["3. Trailing SL (Gap)"])
            c4.metric("4. Target (Sell)", row["4. Target (Sell)"])

    st.download_button(
        "⬇️ Export Live GTT Order Sheet CSV",
        df_gtt.to_csv(index=False).encode("utf-8"),
        file_name=f"upstox_gtt_sheet_{now_ist().strftime('%Y%m%d_%H%M')}.csv",
        mime="text/csv",
    )

    st.caption(
        f"Last updated at: **{now_ist().strftime('%I:%M:%S %p IST')}** | "
        "Option levels are delta-based estimates—actual fills can shift slightly with IV and Theta."
    )


@st.fragment(run_every=60)
def live_gtt_order_sheet_fragment(
    sym_map: dict,
    token: str,
    trail_gap_pct: float,
    profit_target_pct: float,
    default_delta: float,
):
    render_gtt_order_sheet(
        sym_map,
        token,
        trail_gap_pct=trail_gap_pct,
        profit_target_pct=profit_target_pct,
        default_delta=default_delta,
    )


# ---------------- UI ----------------
st.title("📊 NSE F&O Institutional Activity & News Tracker")
st.caption(
    "Uses NSE EOD Bhavcopy + Cash Delivery data, excludes F&O ban stocks, "
    "auto-rolls to next month expiry after the 20th, scans all non-banned F&O stocks live with Upstox RVOL (Volume Shockers) + VWAP + Open≈Low/High + FII Index Long-Short Ratio + Sector Rotation Spotlight, "
    "and tracks option-only paper trades with synced Upstox LTP (15s cache), Auto-Book Profit (1.5% default), 3:15 PM IST Full Square-Off, Individual Exits & GTT Quick Copy Cards."
)

with st.sidebar:
    st.header("⚙️ Controls")
    if UPSTOX_TOKEN:
        st.success("🔒 Upstox Read-Only Token Connected")
    else:
        st.warning("Using Yahoo Finance (no Upstox token in Secrets)")

    default_date = now_ist().replace(tzinfo=None)
    if default_date.weekday() >= 5:
        default_date -= timedelta(days=default_date.weekday() - 4)
    selected_date = st.date_input("Select Trading Date (EOD)", value=default_date)
    auto_fallback = st.toggle("🗓️ Auto-Use Last Trading Day on Holidays", value=True)
    check_live = st.toggle("📡 Auto-Check Live Market & Option Chain", value=True)
    if st.button("🔄 Refresh Live Prices Now"):
        fetch_upstox_quote.clear()
        fetch_upstox_quotes_batch.clear()
        fetch_upstox_option_chain.clear()
        fetch_yfinance_quote.clear()
        st.rerun()

    st.divider()
    buildup_filter = st.multiselect(
        "Filter by Buildup",
        ["Long Buildup", "Short Buildup", "Short Covering", "Long Unwinding"],
        default=["Long Buildup", "Short Buildup", "Short Covering", "Long Unwinding"],
    )
    high_delivery_only = st.toggle("🔥 High Delivery Only (> 50%)", value=False)
    min_delivery = st.slider("Min Cash Delivery %", 0, 90, 0, step=5)
    min_oi_chg = st.slider("Min Abs OI Change %", 0.0, 20.0, 0.0, step=0.5)

with st.spinner("Fetching NSE EOD files & F&O Ban list..."):
    req_dt = datetime.combine(selected_date, datetime.min.time())
    if auto_fallback:
        effective_date, fo_raw, cash_raw, part_oi = find_latest_available_data(req_dt, max_lookback=7)
    else:
        effective_date = req_dt
        fo_raw = load_fo_bhavcopy(req_dt)
        cash_raw = load_sec_bhavdata(req_dt)
        part_oi = load_participant_oi(req_dt)
    ban_symbols = load_ban_list()
    fii_summary = get_fii_ls_summary(part_oi)
    if UPSTOX_TOKEN:
        sym_map, lot_map = load_upstox_instruments()
    else:
        sym_map, lot_map = {"NIFTY": "NSE_INDEX|Nifty 50"}, {}

if fo_raw is not None and effective_date.date() != selected_date:
    st.info(
        f"No data for **{selected_date.strftime('%d-%b-%Y')}** (holiday/weekend/not yet published). "
        f"Automatically loaded the latest available trading day: **{effective_date.strftime('%d-%b-%Y')}**."
    )

paper_count = len(st.session_state.paper_trades)
tab_plans, tab_paper, tab_gtt, tab_scanner, tab_fii, tab_news = st.tabs(
    [
        "🎯 Smart Trade Plans (EOD + Live)",
        f"📝 Paper Trade ({paper_count})",
        "📋 Live Order Sheet (Upstox GTT)",
        "🔍 F&O Stock Scanner",
        "🏦 FII / DII / Pro OI",
        "📰 Live Stock & Market News",
    ]
)

df_full = pd.DataFrame()
rolled_to_next_month = False
if fo_raw is not None:
    df_full, rolled_to_next_month = process_institutional_data(
        fo_raw, cash_raw, ref_date=now_ist().replace(tzinfo=None)
    )

with tab_plans:
    st.subheader(
        f"Top 3 Buy & Top 3 Sell — Based on {effective_date.strftime('%d-%b-%Y')} EOD + Live Option Chain"
    )
    if rolled_to_next_month and not df_full.empty:
        sample_exp = df_full["Expiry_Date"].mode().iloc[0]
        st.caption(
            f"📅 Day > 20 of current month — **auto-rolled to Next Month Expiry ({sample_exp})**"
        )
    elif not df_full.empty:
        sample_exp = df_full["Expiry_Date"].mode().iloc[0]
        st.caption(f"📅 Active Expiry Series: **{sample_exp}**")

    if ban_symbols:
        st.caption(f"🚫 Auto-excluded from F&O Ban List: {', '.join(sorted(ban_symbols))}")

    if df_full.empty:
        st.warning("No F&O Bhavcopy found in the last 7 days.")
    else:
        full_clean = df_full[
            (df_full["Price_Chg_%"].abs() <= 15)
            & (df_full["OI_Chg_%"] <= 100)
            & (df_full["Turnover_Cr"] >= 500)
            & (~df_full["Symbol"].isin(ban_symbols))
        ].copy()

        clean = full_clean.copy()
        selected_sectors = st.multiselect(
            "Filter Top 3 Tables by Preferred Sectors (leave empty to scan all F&O stocks)",
            options=list(SECTOR_MAP.keys()),
            default=[],
            key="plans_sector_filter",
        )
        if selected_sectors:
            allowed_syms = {sym for sec in selected_sectors for sym in SECTOR_MAP[sec]}
            clean = clean[clean["Symbol"].isin(allowed_syms)].copy()

        c_t1, c_t2, c_t3 = st.columns(3)
        with c_t1:
            aligned_only = st.toggle(
                "🔥 Aligned Live Movers Only",
                value=True,
                key="plans_aligned_only",
            )
        with c_t2:
            vwap_only = st.toggle(
                "📊 VWAP Trend Filter Only",
                value=True,
                key="plans_vwap_only",
            )
        with c_t3:
            auto_refresh_plans = st.toggle(
                "⏱️ Auto-Refresh (60s)",
                value=True,
                key="plans_auto_refresh",
            )

        if auto_refresh_plans and check_live:
            live_smart_plans_fragment(
                clean,
                full_clean,
                sym_map,
                lot_map,
                UPSTOX_TOKEN,
                check_live,
                aligned_only,
                vwap_only,
                "SIDEWAYS",
                fii_summary,
            )
        else:
            render_smart_plans(
                clean,
                full_clean,
                sym_map,
                lot_map,
                UPSTOX_TOKEN,
                check_live,
                aligned_only,
                vwap_only,
                "SIDEWAYS",
                fii_summary,
            )

        st.info(
            "Tap any **📝 Paper BUY / SELL** button above to log the trade—including its live **Option Premium (`Opt_Entry`)** and **Lot Size**—into your **Paper Trade** tab."
        )

with tab_paper:
    st.subheader("📝 1-Week Paper Trade Review Log (Auto-Book Profit + 3:15 PM IST Exit)")
    st.caption(
        "Manages Profit Protection (defaults to **Auto-Book Profit at +1.5%**), SL/Target, and **3:15 PM IST Full Square-Off** "
        "on the **underlying stock**, and displays **Option-only P&L (`(Opt_LTP - Opt_Entry) × Lot_Size`)**."
    )

    p1, p2, p3 = st.columns([1.2, 1.4, 1.4])
    with p1:
        protect_on = st.toggle(
            "🛡️ Enable Profit Protection",
            value=True,
            key="protect_profit_on",
        )
    with p2:
        protect_pct = st.slider(
            "Trigger Profit %",
            min_value=0.5,
            max_value=3.0,
            value=1.5,
            step=0.25,
            key="protect_profit_pct",
            disabled=not protect_on,
        )
    with p3:
        trail_gap_pct = st.slider(
            "Trail Gap % Behind Peak",
            min_value=0.5,
            max_value=2.5,
            value=1.0,
            step=0.25,
            key="trail_gap_pct",
            disabled=not protect_on,
        )

    protect_mode = st.radio(
        "Action at Trigger",
        [
            "Continuous Trail SL (Follows Profit)",
            "Move SL to Breakeven (Let Ride)",
            "Auto-Book Profit",
        ],
        index=2,
        horizontal=True,
        key="protect_profit_mode",
        disabled=not protect_on,
    )

    e1, e2 = st.columns([1.2, 2.8])
    with e1:
        eod_sqoff_on = st.toggle(
            "🕒 Enable 3:15 PM IST Square-Off",
            value=True,
            key="eod_sqoff_on",
        )
    with e2:
        eod_sqoff_mode = st.radio(
            "3:15 PM Action",
            ["Square-Off Misaligned Only", "Square-Off ALL Open Trades"],
            index=1,
            horizontal=True,
            key="eod_sqoff_mode",
            disabled=not eod_sqoff_on,
        )

    auto_refresh_paper = st.toggle(
        "⏱️ Auto-Refresh Every 60 Seconds (Keep This Tab Open)",
        value=True,
        key="paper_auto_refresh",
    )

    col_up, col_sq, col_clear = st.columns([2.5, 1.2, 0.9])
    with col_up:
        uploaded_csv = st.file_uploader(
            "📂 Reload Saved Paper Trade CSV (from previous day)",
            type=["csv"],
            key="paper_csv_upload",
        )
        if uploaded_csv is not None and st.button("Load CSV into Log"):
            try:
                loaded_df = pd.read_csv(uploaded_csv)
                loaded_df.columns = loaded_df.columns.str.strip()
                required_cols = {"Symbol", "Side", "Entry_Price", "Stop_Loss", "Target_1"}
                missing = required_cols - set(loaded_df.columns)
                if missing:
                    st.error(
                        f"Wrong CSV format — missing columns: {', '.join(sorted(missing))}. "
                        "Please upload an exported fno_paper_log_*.csv file."
                    )
                else:
                    st.session_state.paper_trades = loaded_df.to_dict(orient="records")
                    st.success(f"Loaded {len(st.session_state.paper_trades)} trades from CSV.")
                    st.rerun()
            except Exception as e:
                st.error(f"Could not read CSV: {e}")

    with col_sq:
        st.write("")
        st.write("")
        if st.button("⏹️ Square-Off All"):
            m_bias, _, _, _ = get_market_bias(sym_map, UPSTOX_TOKEN)
            cnt = square_off_trades(sym_map, UPSTOX_TOKEN, "Square-Off ALL Open Trades", m_bias)
            st.toast(f"Squared off {cnt} trade(s) (ALL).", icon="🕒")
            st.rerun()

    with col_clear:
        st.write("")
        st.write("")
        if st.button("🗑️ Clear Log"):
            st.session_state.paper_trades = []
            st.rerun()

    if auto_refresh_paper:
        live_paper_trade_fragment(
            sym_map,
            UPSTOX_TOKEN,
            protect_on,
            protect_pct,
            protect_mode,
            trail_gap_pct,
            eod_sqoff_on,
            eod_sqoff_mode,
        )
    else:
        render_paper_trade_table(
            sym_map,
            UPSTOX_TOKEN,
            protect_on,
            protect_pct,
            protect_mode,
            trail_gap_pct,
            eod_sqoff_on,
            eod_sqoff_mode,
        )

with tab_gtt:
    st.subheader("📋 Ready-to-Copy Upstox GTT Order Sheet")
    st.caption(
        "Matches the exact 4 input boxes on **pro.upstox.com** / Upstox app: "
        "**Place Order If**, **Stop-Loss**, **Trailing SL**, and **Target** — with live Option LTP & P&L."
    )
    g1, g2, g3 = st.columns([1.4, 1.4, 1.0])
    with g1:
        default_delta = st.slider(
            "Fallback ATM Option Delta (used before sufficient spot move is observed)",
            min_value=0.30,
            max_value=0.70,
            value=0.50,
            step=0.05,
            key="gtt_default_delta",
        )
    with g2:
        gtt_target_pct = st.slider(
            "Auto-Book Profit Target % (Spot)",
            min_value=0.5,
            max_value=3.0,
            value=1.5,
            step=0.25,
            key="gtt_profit_target_pct",
        )
    with g3:
        auto_refresh_gtt = st.toggle(
            "⏱️ Auto-Refresh (60s)",
            value=True,
            key="gtt_auto_refresh",
        )

    if auto_refresh_gtt:
        live_gtt_order_sheet_fragment(
            sym_map,
            UPSTOX_TOKEN,
            trail_gap_pct=trail_gap_pct,
            profit_target_pct=gtt_target_pct,
            default_delta=default_delta,
        )
    else:
        render_gtt_order_sheet(
            sym_map,
            UPSTOX_TOKEN,
            trail_gap_pct=trail_gap_pct,
            profit_target_pct=gtt_target_pct,
            default_delta=default_delta,
        )

with tab_scanner:
    if df_full.empty:
        st.warning("No F&O Bhavcopy available.")
    else:
        effective_min_deliv = max(min_delivery, 50) if high_delivery_only else min_delivery
        filtered = df_full[
            df_full["Buildup"].isin(buildup_filter)
            & (df_full["DELIV_PER"] >= effective_min_deliv)
            & (df_full["OI_Chg_%"].abs() >= min_oi_chg)
        ]

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Long Buildup", int((df_full["Buildup"] == "Long Buildup").sum()))
        c2.metric("Short Buildup", int((df_full["Buildup"] == "Short Buildup").sum()))
        c3.metric("Short Covering", int((df_full["Buildup"] == "Short Covering").sum()))
        c4.metric("Long Unwinding", int((df_full["Buildup"] == "Long Unwinding").sum()))

        search_text = st.text_input(
            "🔎 Search Stock Symbol (e.g., RELIANCE, HDFC, TATASTEEL, BEL)",
            value="",
        ).strip().upper()

        if search_text:
            filtered = filtered[filtered["Symbol"].str.contains(search_text, case=False, na=False)]

        st.subheader(f"Filtered F&O Stocks ({len(filtered)} stocks found)")
        st.dataframe(filtered, use_container_width=True, height=420)

        csv_data = filtered.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Download Filtered CSV",
            csv_data,
            file_name=f"fno_institutional_{effective_date.strftime('%Y%m%d')}.csv",
            mime="text/csv",
        )

        st.subheader("Price % vs OI Change % (Institutional Footprint Map)")
        if not filtered.empty:
            fig = px.scatter(
                filtered,
                x="OI_Chg_%",
                y="Price_Chg_%",
                size="Turnover_Cr",
                color="Buildup",
                hover_name="Symbol",
                hover_data=["DELIV_PER", "Fut_Close", "Suggested_Option", "Expiry_Date"],
                color_discrete_map={
                    "Long Buildup": "#00C853",
                    "Short Buildup": "#D50000",
                    "Short Covering": "#2962FF",
                    "Long Unwinding": "#FF6D00",
                },
            )
            fig.add_hline(y=0, line_dash="dash", line_color="gray")
            fig.add_vline(x=0, line_dash="dash", line_color="gray")
            st.plotly_chart(fig, use_container_width=True)

with tab_fii:
    st.subheader(f"Aggregate Participant-Wise Open Interest ({effective_date.strftime('%d-%b-%Y')})")
    if part_oi is None:
        st.info("Participant OI CSV not available for this date.")
    else:
        st.dataframe(part_oi, use_container_width=True)

with tab_news:
    st.subheader("Live News & Catalyst Tracker")
    col_a, col_b = st.columns([2, 1])
    with col_a:
        if fo_raw is not None:
            symbols = sorted(
                fo_raw[fo_raw["FinInstrmTp"].astype(str).str.strip() == "STF"]["TckrSymb"].unique()
            )
        else:
            symbols = ["RELIANCE", "HDFCBANK", "TATASTEEL", "BEL", "HAL", "ICICIBANK"]
        chosen_stock = st.selectbox("Select F&O Stock for News", symbols)
    with col_b:
        news_mode = st.radio(
            "Feed Type", ["Selected Stock", "FII / DII / Market News"], horizontal=True
        )

    query = chosen_stock if news_mode == "Selected Stock" else "FII DII Nifty F&O bulk block deal"
    with st.spinner(f"Fetching news for {query}..."):
        articles = fetch_google_news(query, max_items=10)

    if not articles:
        st.info("No recent news articles returned.")
    else:
        for art in articles:
            with st.container(border=True):
                st.markdown(f"**[{art['title']}]({art['link']})**")
                st.caption(f"{art['source']}  •  {art['published']}")
