import io
import zipfile
from datetime import datetime, timedelta
from urllib.parse import quote

import feedparser
import pandas as pd
import plotly.express as px
import requests
import streamlit as st

st.set_page_config(
    page_title="NSE F&O Institutional & News Tracker",
    page_icon="📊",
    layout="wide",
)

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


def process_institutional_data(fo_df: pd.DataFrame, cash_df: pd.DataFrame | None):
    if "FinInstrmTp" in fo_df.columns:
        fut = fo_df[fo_df["FinInstrmTp"].astype(str).str.strip() == "STF"].copy()
    else:
        return pd.DataFrame()

    num_cols = ["ClsPric", "PrvsClsgPric", "OpnIntrst", "ChngInOpnIntrst", "TtlTradgVol", "TtlTrfVal"]
    for c in num_cols:
        if c in fut.columns:
            fut[c] = pd.to_numeric(fut[c], errors="coerce").fillna(0)

    fut["XpryDt"] = pd.to_datetime(fut["XpryDt"], errors="coerce")
    fut = fut.sort_values(["TckrSymb", "XpryDt"])

    near_fut = fut.groupby("TckrSymb", as_index=False).first()[
        ["TckrSymb", "ClsPric", "PrvsClsgPric"]
    ]
    near_fut["Price_Chg_%"] = (
        (near_fut["ClsPric"] - near_fut["PrvsClsgPric"])
        / near_fut["PrvsClsgPric"].replace(0, pd.NA)
        * 100
    ).round(2)

    oi_agg = fut.groupby("TckrSymb", as_index=False).agg(
        Total_OI=("OpnIntrst", "sum"),
        Chg_OI=("ChngInOpnIntrst", "sum"),
        Turnover_Cr=("TtlTrfVal", lambda s: round(s.sum() / 1e7, 2)),
    )
    oi_agg["Prev_OI"] = oi_agg["Total_OI"] - oi_agg["Chg_OI"]
    oi_agg["OI_Chg_%"] = (
        oi_agg["Chg_OI"] / oi_agg["Prev_OI"].replace(0, pd.NA) * 100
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
        merged = merged.merge(
            eq[["SYMBOL", "DELIV_PER", "DELIV_QTY"]].rename(columns={"SYMBOL": "TckrSymb"}),
            on="TckrSymb",
            how="left",
        )
    else:
        merged["DELIV_PER"] = 0.0
        merged["DELIV_QTY"] = 0

    merged["DELIV_PER"] = merged["DELIV_PER"].fillna(0).round(2)
    merged = merged.rename(columns={"TckrSymb": "Symbol", "ClsPric": "Fut_Close"})

    cols = [
        "Symbol",
        "Buildup",
        "Fut_Close",
        "Price_Chg_%",
        "OI_Chg_%",
        "DELIV_PER",
        "Turnover_Cr",
        "Total_OI",
        "Chg_OI",
    ]
    return merged[cols].sort_values("Turnover_Cr", ascending=False).reset_index(drop=True)


# ---------------- UI ----------------
st.title("📊 NSE F&O Institutional Activity & News Tracker")
st.caption(
    "Tracks stock-level institutional footprints (Futures OI Buildup + Cash Delivery %), "
    "Aggregate FII/DII/Pro OI, and live Google News RSS."
)

with st.sidebar:
    st.header("⚙️ Controls")
    default_date = datetime.now()
    if default_date.weekday() >= 5:
        default_date -= timedelta(days=default_date.weekday() - 4)
    selected_date = st.date_input("Select Trading Date (EOD)", value=default_date)
    st.info(
        "Tip: NSE typically publishes EOD Bhavcopy files after 6:00 PM IST on trading days. "
        "If today's file isn't live yet, select the previous trading day."
    )
    buildup_filter = st.multiselect(
        "Filter by Buildup",
        ["Long Buildup", "Short Buildup", "Short Covering", "Long Unwinding"],
        default=["Long Buildup", "Short Buildup", "Short Covering", "Long Unwinding"],
    )
    high_delivery_only = st.toggle("🔥 High Delivery Only (> 50%)", value=False)
    min_delivery = st.slider("Min Cash Delivery %", 0, 90, 0, step=5)
    min_oi_chg = st.slider("Min Abs OI Change %", 0.0, 20.0, 0.0, step=0.5)

with st.spinner("Fetching NSE EOD files..."):
    fo_raw = load_fo_bhavcopy(datetime.combine(selected_date, datetime.min.time()))
    cash_raw = load_sec_bhavdata(datetime.combine(selected_date, datetime.min.time()))
    part_oi = load_participant_oi(datetime.combine(selected_date, datetime.min.time()))

tab_scanner, tab_fii, tab_news = st.tabs(
    ["🔍 F&O Stock Scanner", "🏦 FII / DII / Pro OI", "📰 Live Stock & Market News"]
)

with tab_scanner:
    if fo_raw is None:
        st.warning(
            f"No F&O Bhavcopy available for **{selected_date.strftime('%d-%b-%Y')}** "
            "(weekend, holiday, or NSE hasn't uploaded it yet). Try an earlier trading day."
        )
    else:
        df = process_institutional_data(fo_raw, cash_raw)

        # Apply sidebar filters
        effective_min_deliv = max(min_delivery, 50) if high_delivery_only else min_delivery
        filtered = df[
            df["Buildup"].isin(buildup_filter)
            & (df["DELIV_PER"] >= effective_min_deliv)
            & (df["OI_Chg_%"].abs() >= min_oi_chg)
        ]

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Long Buildup", int((df["Buildup"] == "Long Buildup").sum()))
        c2.metric("Short Buildup", int((df["Buildup"] == "Short Buildup").sum()))
        c3.metric("Short Covering", int((df["Buildup"] == "Short Covering").sum()))
        c4.metric("Long Unwinding", int((df["Buildup"] == "Long Unwinding").sum()))

        # Stock Search Bar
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
            file_name=f"fno_institutional_{selected_date.strftime('%Y%m%d')}.csv",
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
                hover_data=["DELIV_PER", "Fut_Close"],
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
    st.subheader("Aggregate Participant-Wise Open Interest (EOD)")
    if part_oi is None:
        st.info("Participant OI CSV not available for this date.")
    else:
        st.dataframe(part_oi, use_container_width=True)

with tab_news:
    st.subheader("Live News & Catalyst Tracker")
    col_a, col_b = st.columns([2, 1])
    with col_a:
        if fo_raw is not None:
            symbols = sorted(fo_raw[fo_raw["FinInstrmTp"].astype(str).str.strip() == "STF"]["TckrSymb"].unique())
        else:
            symbols = ["RELIANCE", "HDFCBANK", "TATASTEEL", "BEL", "HAL", "ICICIBANK"]
        chosen_stock = st.selectbox("Select F&O Stock for News", symbols)
    with col_b:
        news_mode = st.radio("Feed Type", ["Selected Stock", "FII / DII / Market News"], horizontal=True)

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
