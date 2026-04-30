"""
streamlit_crypto.py — CryptoDW-ETL Dashboard (TV5 task 5.6)
Reuse: 70% từ streamlit.py cũ — đổi nguồn CSV → PostgreSQL Gold, đổi Ticker → symbol.

Run:
    streamlit run streamlit_crypto.py
"""

import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from sqlalchemy import create_engine, text

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="CryptoDW Dashboard",
    page_icon="₿",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    [data-testid="stAppViewContainer"] { background: #0d1117; }
    [data-testid="stSidebar"]          { background: #161b22; border-right: 1px solid #30363d; }
    .metric-card {
        background: linear-gradient(135deg, #161b22 0%, #1c2333 100%);
        border: 1px solid #30363d; border-radius: 12px;
        padding: 18px 22px; text-align: center;
    }
    .metric-card h3 { color: #8b949e; font-size: 0.78rem; margin: 0 0 6px 0;
                      text-transform: uppercase; letter-spacing: 0.08em; }
    .metric-card p  { color: #e6edf3; font-size: 1.7rem; font-weight: 700; margin: 0; }
    .metric-card span { font-size: 0.82rem; }
    .section-header {
        border-left: 4px solid #58a6ff; padding-left: 12px;
        color: #e6edf3; margin: 24px 0 12px 0;
    }
    div[data-testid="metric-container"] { background: #161b22; border: 1px solid #30363d;
        border-radius: 10px; padding: 12px; }
</style>
""", unsafe_allow_html=True)

PLOTLY_THEME = "plotly_dark"
ACCENT       = "#58a6ff"
GREEN        = "#3fb950"
RED          = "#f85149"
YELLOW       = "#d29922"

# ── DB connection (cached) ────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Connecting to PostgreSQL…")
def get_engine():
    def _env(path):
        cfg = {}
        for p in [path, path.replace(".env", ".env.example")]:
            if os.path.exists(p):
                for line in open(p, encoding="utf-8"):
                    line = line.strip()
                    if line and not line.startswith("#") and "=" in line:
                        k, v = line.split("=", 1)
                        cfg[k.strip()] = v.strip()
                break
        return cfg

    e = _env(".env")
    dsn = (
        f"postgresql+psycopg2://{e.get('PG_USER','crypto_etl')}"
        f":{e.get('PG_PASSWORD','crypto_etl')}"
        f"@{e.get('PG_HOST','127.0.0.1')}"
        f":{e.get('PG_PORT','5432')}"
        f"/{e.get('PG_DATABASE','crypto_dw_etl')}"
    )
    return create_engine(dsn, pool_pre_ping=True)


# ── Data loaders (cached) ─────────────────────────────────────────────────────
@st.cache_data(ttl=300, show_spinner="Loading market data…")
def load_fact() -> pd.DataFrame:
    sql = """
    SELECT d.full_date, d.year, d.month, d.week, d.quarter,
           c.symbol, c.full_name, cat.category_name, cat.risk_level,
           f.open, f.high, f.low, f.close,
           f.volume_base, f.volume_usd, f.return_pct, f.log_return,
           f.volatility, f.average_price, f.z_score_close,
           f.is_anomaly, f.volume_rank, f.market_dominance_pct, f.regime_label
    FROM gold.fact_market_daily f
    JOIN gold.dim_date d   ON d.date_id  = f.date_id
    JOIN gold.dim_coin c   ON c.coin_id  = f.coin_id
    JOIN gold.dim_category cat ON cat.category_id = f.category_id
    ORDER BY c.symbol, d.full_date
    """
    return pd.read_sql(sql, get_engine(), parse_dates=["full_date"])


@st.cache_data(ttl=300)
def load_weekly() -> pd.DataFrame:
    return pd.read_sql(
        "SELECT * FROM gold.v_weekly_return_by_category ORDER BY year, week",
        get_engine(), parse_dates=["week_start_date", "week_end_date"],
    )


@st.cache_data(ttl=300)
def load_anomalies() -> pd.DataFrame:
    return pd.read_sql(
        "SELECT * FROM gold.v_top_anomalies ORDER BY abs_z_score_close DESC",
        get_engine(), parse_dates=["full_date"],
    )


# ── Sidebar ───────────────────────────────────────────────────────────────────
def sidebar(df: pd.DataFrame):
    st.sidebar.image(
        "https://upload.wikimedia.org/wikipedia/commons/4/46/Bitcoin.svg",
        width=48,
    )
    st.sidebar.title("CryptoDW")
    st.sidebar.caption("Data Warehouse · ETL Pipeline")
    st.sidebar.markdown("---")

    all_symbols = sorted(df["symbol"].unique())
    selected = st.sidebar.multiselect(
        "📌 Coins", all_symbols, default=all_symbols, key="coins"
    )

    min_d, max_d = df["full_date"].min().date(), df["full_date"].max().date()
    date_range = st.sidebar.date_input(
        "📅 Date range", value=(min_d, max_d),
        min_value=min_d, max_value=max_d, key="dates",
    )

    st.sidebar.markdown("---")
    st.sidebar.caption(
        f"🗃 Gold layer · {len(df):,} rows\n\n"
        f"⏰ Last refresh: {pd.Timestamp.now().strftime('%H:%M:%S')}"
    )

    start = pd.Timestamp(date_range[0]) if len(date_range) > 0 else pd.Timestamp(min_d)
    end   = pd.Timestamp(date_range[1]) if len(date_range) > 1 else pd.Timestamp(max_d)
    return selected, start, end


def apply_filters(df, symbols, start, end):
    mask = (
        df["symbol"].isin(symbols) &
        (df["full_date"] >= start) &
        (df["full_date"] <= end)
    )
    return df[mask].copy()


# ── KPI row ───────────────────────────────────────────────────────────────────
def kpi_row(df: pd.DataFrame):
    total_vol   = df["volume_usd"].sum()
    avg_return  = df["return_pct"].mean()
    n_anomaly   = df["is_anomaly"].sum()
    n_bull      = (df["regime_label"] == "Bull").sum()
    n_bear      = (df["regime_label"] == "Bear").sum()
    days        = df["full_date"].nunique()

    c1, c2, c3, c4, c5 = st.columns(5)
    metrics = [
        (c1, "Total Volume (USD)", f"${total_vol/1e9:.2f}B", ""),
        (c2, "Avg Daily Return",   f"{avg_return:.3f}%",
             f"{'▲' if avg_return >= 0 else '▼'}"),
        (c3, "Anomaly Days",       f"{n_anomaly:,}",
             f"{n_anomaly/len(df)*100:.1f}% of rows"),
        (c4, "Bull / Bear Days",   f"{n_bull:,} / {n_bear:,}", f"{days} trading days"),
        (c5, "Coins Selected",     str(df["symbol"].nunique()), ""),
    ]
    for col, label, val, sub in metrics:
        col.markdown(
            f'<div class="metric-card"><h3>{label}</h3>'
            f'<p>{val}</p><span style="color:#8b949e">{sub}</span></div>',
            unsafe_allow_html=True,
        )


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 1 — Overview
# ═══════════════════════════════════════════════════════════════════════════════
def tab_overview(df: pd.DataFrame):
    st.markdown('<h3 class="section-header">Price Overview</h3>', unsafe_allow_html=True)

    # Close price line chart
    fig = px.line(
        df, x="full_date", y="close", color="symbol",
        labels={"close": "Close Price (USD)", "full_date": "Date", "symbol": "Coin"},
        template=PLOTLY_THEME, height=420,
        title="Daily Close Price — All Selected Coins",
    )
    fig.update_traces(line=dict(width=1.8))
    fig.update_layout(legend=dict(orientation="h", y=1.02))
    st.plotly_chart(fig, use_container_width=True)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown('<h4 class="section-header">Regime Distribution</h4>', unsafe_allow_html=True)
        regime_cnt = df.groupby(["symbol", "regime_label"]).size().reset_index(name="days")
        fig2 = px.bar(
            regime_cnt, x="symbol", y="days", color="regime_label",
            barmode="stack",
            color_discrete_map={"Bull": GREEN, "Sideways": YELLOW, "Bear": RED},
            template=PLOTLY_THEME, height=340,
            labels={"days": "Days", "regime_label": "Regime"},
        )
        fig2.update_layout(legend=dict(orientation="h", y=1.02))
        st.plotly_chart(fig2, use_container_width=True)

    with col2:
        st.markdown('<h4 class="section-header">Market Dominance (Avg %)</h4>', unsafe_allow_html=True)
        dom = df.groupby("symbol")["market_dominance_pct"].mean().reset_index()
        fig3 = px.pie(
            dom, names="symbol", values="market_dominance_pct",
            hole=0.45, template=PLOTLY_THEME, height=340,
            color_discrete_sequence=px.colors.qualitative.Set3,
        )
        fig3.update_traces(textposition="inside", textinfo="percent+label")
        st.plotly_chart(fig3, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 2 — Price & Volume
# ═══════════════════════════════════════════════════════════════════════════════
def tab_price(df: pd.DataFrame):
    coin = st.selectbox("Select coin for candlestick", sorted(df["symbol"].unique()), key="price_coin")
    df_c = df[df["symbol"] == coin].sort_values("full_date")

    # Candlestick
    fig = go.Figure(go.Candlestick(
        x=df_c["full_date"],
        open=df_c["open"], high=df_c["high"],
        low=df_c["low"],   close=df_c["close"],
        increasing_line_color=GREEN, decreasing_line_color=RED,
        name=coin,
    ))
    # Volume bars
    fig.add_trace(go.Bar(
        x=df_c["full_date"], y=df_c["volume_usd"],
        name="Volume USD", yaxis="y2",
        marker_color=np.where(df_c["return_pct"] >= 0, GREEN, RED),
        opacity=0.35,
    ))
    fig.update_layout(
        title=f"{coin} — Candlestick + Volume",
        yaxis=dict(title="Price (USD)", domain=[0.28, 1]),
        yaxis2=dict(title="Volume USD", domain=[0, 0.24], showgrid=False),
        xaxis_rangeslider_visible=False,
        template=PLOTLY_THEME, height=560,
        legend=dict(orientation="h", y=1.02),
    )
    st.plotly_chart(fig, use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<h4 class="section-header">Return Distribution</h4>', unsafe_allow_html=True)
        fig_h = px.histogram(
            df_c, x="return_pct", nbins=50,
            color_discrete_sequence=[ACCENT],
            labels={"return_pct": "Daily Return (%)"},
            template=PLOTLY_THEME, height=320,
        )
        fig_h.add_vline(x=0, line_dash="dot", line_color="white")
        fig_h.add_vline(x=3,  line_dash="dash", line_color=GREEN,
                        annotation_text="Bull +3%")
        fig_h.add_vline(x=-3, line_dash="dash", line_color=RED,
                        annotation_text="Bear −3%")
        st.plotly_chart(fig_h, use_container_width=True)

    with col2:
        st.markdown('<h4 class="section-header">Volatility (High−Low) Over Time</h4>', unsafe_allow_html=True)
        fig_v = px.area(
            df_c, x="full_date", y="volatility",
            color_discrete_sequence=[YELLOW],
            labels={"volatility": "Volatility (USD)", "full_date": "Date"},
            template=PLOTLY_THEME, height=320,
        )
        fig_v.update_traces(line=dict(width=1))
        st.plotly_chart(fig_v, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 3 — Anomaly Detection
# ═══════════════════════════════════════════════════════════════════════════════
def tab_anomaly(df: pd.DataFrame, df_top: pd.DataFrame):
    coin = st.selectbox("Select coin", sorted(df["symbol"].unique()), key="anm_coin")
    df_c = df[df["symbol"] == coin].sort_values("full_date")
    df_c_anm = df_c[df_c["is_anomaly"]]

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df_c["full_date"], y=df_c["z_score_close"],
        mode="lines", name="Z-Score",
        line=dict(color=ACCENT, width=1.5),
    ))
    fig.add_trace(go.Scatter(
        x=df_c_anm["full_date"], y=df_c_anm["z_score_close"],
        mode="markers", name="Anomaly (|z|>2)",
        marker=dict(color=RED, size=9, symbol="circle-open", line=dict(width=2)),
    ))
    for thr, col, pos in [(2, YELLOW, "top right"), (-2, YELLOW, "bottom right")]:
        fig.add_hline(y=thr, line_dash="dash", line_color=col,
                      annotation_text=f"±2σ", annotation_position=pos)
    fig.update_layout(
        title=f"{coin} — Z-Score Rolling 30d (anomalies in red)",
        xaxis_title="Date", yaxis_title="Z-Score",
        template=PLOTLY_THEME, height=420,
        legend=dict(orientation="h", y=1.02),
    )
    st.plotly_chart(fig, use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<h4 class="section-header">Anomaly Rate per Coin</h4>', unsafe_allow_html=True)
        rate = (
            df.groupby("symbol")["is_anomaly"]
            .agg(rate=lambda x: x.mean() * 100, count="sum")
            .reset_index()
            .sort_values("rate", ascending=True)
        )
        fig2 = px.bar(
            rate, x="rate", y="symbol", orientation="h",
            color="rate", color_continuous_scale="Reds",
            labels={"rate": "Anomaly %", "symbol": ""},
            template=PLOTLY_THEME, height=380,
        )
        fig2.update_layout(coloraxis_showscale=False)
        st.plotly_chart(fig2, use_container_width=True)

    with col2:
        st.markdown('<h4 class="section-header">Top 10 Extreme Anomalies</h4>', unsafe_allow_html=True)
        top10 = df_top.head(10)[
            ["full_date", "symbol", "close", "return_pct",
             "abs_z_score_close", "regime_label"]
        ].copy()
        top10["full_date"] = top10["full_date"].dt.date
        top10.columns = ["Date", "Coin", "Close", "Return%", "|Z|", "Regime"]
        st.dataframe(
            top10.style.format({"Close": "${:,.2f}", "Return%": "{:.2f}%", "|Z|": "{:.3f}"}),
            use_container_width=True, hide_index=True,
        )


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 4 — OLAP Views
# ═══════════════════════════════════════════════════════════════════════════════
def tab_olap(df_weekly: pd.DataFrame, df: pd.DataFrame):
    st.markdown('<h3 class="section-header">Weekly Return by Category</h3>', unsafe_allow_html=True)

    fig = px.line(
        df_weekly, x="week_start_date", y="avg_return_pct",
        color="category_name", facet_col="category_name",
        facet_col_wrap=2,
        labels={"avg_return_pct": "Avg Return (%)", "week_start_date": "Week"},
        template=PLOTLY_THEME, height=480,
        title="Weekly Avg Return — by Category",
    )
    fig.add_hline(y=0, line_dash="dot", line_color="gray")
    fig.update_layout(showlegend=False)
    st.plotly_chart(fig, use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<h4 class="section-header">Correlation Heatmap (return_pct)</h4>', unsafe_allow_html=True)
        pivot_ret = df.pivot_table(
            index="full_date", columns="symbol", values="return_pct"
        )
        corr = pivot_ret.corr()
        fig2 = px.imshow(
            corr, text_auto=".2f",
            color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
            template=PLOTLY_THEME, height=420,
            title="Pearson Correlation of Daily Returns",
        )
        fig2.update_layout(coloraxis_showscale=True)
        st.plotly_chart(fig2, use_container_width=True)

    with col2:
        st.markdown('<h4 class="section-header">Volume Leaderboard (avg daily)</h4>', unsafe_allow_html=True)
        vol_avg = (
            df.groupby("symbol")["volume_usd"]
            .mean()
            .reset_index()
            .sort_values("volume_usd", ascending=True)
        )
        fig3 = px.bar(
            vol_avg, x="volume_usd", y="symbol", orientation="h",
            color="volume_usd", color_continuous_scale="Blues",
            labels={"volume_usd": "Avg Daily Volume (USD)", "symbol": ""},
            template=PLOTLY_THEME, height=420,
        )
        fig3.update_traces(texttemplate="$%{x:.2s}", textposition="outside")
        fig3.update_layout(coloraxis_showscale=False)
        st.plotly_chart(fig3, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 5 — Data Explorer
# ═══════════════════════════════════════════════════════════════════════════════
def tab_data(df: pd.DataFrame):
    st.markdown('<h3 class="section-header">Raw Data Explorer</h3>', unsafe_allow_html=True)

    col1, col2 = st.columns([1, 3])
    with col1:
        regime_filter = st.multiselect(
            "Regime", ["Bull", "Sideways", "Bear"],
            default=["Bull", "Sideways", "Bear"],
        )
        anomaly_only = st.checkbox("Anomaly days only", value=False)

    df_show = df[df["regime_label"].isin(regime_filter)]
    if anomaly_only:
        df_show = df_show[df_show["is_anomaly"]]

    display_cols = [
        "full_date", "symbol", "open", "high", "low", "close",
        "volume_usd", "return_pct", "z_score_close", "is_anomaly", "regime_label",
    ]
    st.dataframe(
        df_show[display_cols]
        .sort_values(["symbol", "full_date"])
        .style.format({
            "open": "${:.2f}", "high": "${:.2f}", "low": "${:.2f}",
            "close": "${:.2f}", "volume_usd": "${:,.0f}",
            "return_pct": "{:.4f}%", "z_score_close": "{:.4f}",
        })
        .applymap(lambda v: f"color: {RED}" if v is True else "", subset=["is_anomaly"]),
        use_container_width=True, height=480,
    )

    with col2:
        st.metric("Filtered rows", f"{len(df_show):,}")

    csv = df_show[display_cols].to_csv(index=False).encode("utf-8")
    st.download_button(
        "⬇ Download CSV", csv,
        file_name="crypto_gold_filtered.csv", mime="text/csv",
    )


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════
def main():
    # Header
    st.markdown(
        """
        <div style="display:flex;align-items:center;gap:16px;margin-bottom:8px">
            <span style="font-size:2.4rem">₿</span>
            <div>
                <h1 style="margin:0;color:#e6edf3;font-size:1.8rem;font-weight:700">
                    CryptoDW Analytics</h1>
                <p style="margin:0;color:#8b949e;font-size:0.88rem">
                    Cryptocurrency Data Warehouse · ETL Pipeline · Gold Layer</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Load data
    try:
        df_fact = load_fact()
        df_weekly = load_weekly()
        df_top_anm = load_anomalies()
    except Exception as e:
        st.error(f"❌ Cannot connect to PostgreSQL: {e}")
        st.info("Make sure PostgreSQL is running and pipeline has been executed.")
        st.code("run_pipeline.bat  # or run_pipeline.sh on Linux/WSL")
        st.stop()

    # Sidebar filters
    selected_coins, start_date, end_date = sidebar(df_fact)
    df = apply_filters(df_fact, selected_coins, start_date, end_date)

    if df.empty:
        st.warning("⚠️ No data for selected filters. Adjust coin or date range.")
        st.stop()

    # KPI row
    st.markdown("<br>", unsafe_allow_html=True)
    kpi_row(df)
    st.markdown("<br>", unsafe_allow_html=True)

    # Tabs
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📊 Overview",
        "🕯 Price & Volume",
        "🚨 Anomaly Detection",
        "🔍 OLAP Views",
        "📋 Data Explorer",
    ])

    with tab1:
        tab_overview(df)
    with tab2:
        tab_price(df)
    with tab3:
        tab_anomaly(df, df_top_anm)
    with tab4:
        tab_olap(df_weekly, df)
    with tab5:
        tab_data(df)


if __name__ == "__main__":
    main()
