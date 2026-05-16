import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from backtester import INITIAL_CAPITAL, compute_metrics, run_backtest
from data_loader import calculate_indicators, get_confirmations, load_btc_data
from regime_detector import BEAR_LABEL, BULL_LABEL, RegimeDetector

st.set_page_config(
    page_title="BTC Regime Trading",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
  [data-testid="metric-container"] {
    background: #161b22;
    border: 1px solid #30363d;
    border-radius: 8px;
    padding: 14px 18px;
  }
  [data-testid="stMetricLabel"]  { font-size: 0.78rem; color: #8b949e; }
  [data-testid="stMetricValue"]  { font-size: 1.45rem; font-weight: 700; }
</style>
""",
    unsafe_allow_html=True,
)

REGIME_FILL = {
    BULL_LABEL: "rgba(0, 230, 118, 0.13)",
    BEAR_LABEL: "rgba(255, 82,  82,  0.16)",
}
NEUTRAL_FILL = "rgba(120, 120, 120, 0.05)"


# ─────────────────────────────────────────────────────────────────────────────
# Data pipeline (cached for 1 hour)
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_data(ttl=3600, show_spinner="Fetching BTC-USD · Training HMM · Running backtest…")
def build_dataset():
    df = load_btc_data(days=730)
    df = calculate_indicators(df)
    df = get_confirmations(df)

    detector = RegimeDetector(n_components=7)
    detector.fit(df)
    df["Regime_Label"] = detector.predict(df)

    trades, equity = run_backtest(df)
    metrics = compute_metrics(trades, equity, df)
    state_df = detector.state_means_df()

    return df, trades, equity, metrics, state_df


# ─────────────────────────────────────────────────────────────────────────────
# Chart builder
# ─────────────────────────────────────────────────────────────────────────────
def _regime_fill(label: str) -> str:
    return REGIME_FILL.get(label, NEUTRAL_FILL)


def build_chart(
    df: pd.DataFrame,
    equity: pd.Series,
    trades: list,
) -> go.Figure:
    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        row_heights=[0.60, 0.20, 0.20],
        vertical_spacing=0.025,
        subplot_titles=("BTC-USD Price (Regime-Shaded)", "Strategy Equity ($)", "RSI-14"),
    )

    # ── Regime background bands ───────────────────────────────────────────────
    regimes = df["Regime_Label"]
    i = 0
    while i < len(regimes):
        lbl = regimes.iloc[i]
        j = i + 1
        while j < len(regimes) and regimes.iloc[j] == lbl:
            j += 1
        x1_idx = min(j, len(regimes) - 1)
        x0, x1 = regimes.index[i], regimes.index[x1_idx]
        if x0 != x1:
            fig.add_vrect(
                x0=x0,
                x1=x1,
                fillcolor=_regime_fill(lbl),
                opacity=1.0,
                layer="below",
                line_width=0,
            )
        i = j

    # ── Candlestick ───────────────────────────────────────────────────────────
    fig.add_trace(
        go.Candlestick(
            x=df.index,
            open=df["Open"],
            high=df["High"],
            low=df["Low"],
            close=df["Close"],
            name="BTC-USD",
            increasing_line_color="#00e676",
            decreasing_line_color="#ff5252",
            showlegend=False,
        ),
        row=1, col=1,
    )

    # ── EMA-200 ───────────────────────────────────────────────────────────────
    fig.add_trace(
        go.Scatter(
            x=df.index,
            y=df["EMA_200"],
            line=dict(color="#ffd600", width=1.2, dash="dot"),
            name="EMA 200",
        ),
        row=1, col=1,
    )

    # ── Trade entry / exit markers ────────────────────────────────────────────
    if trades:
        fig.add_trace(
            go.Scatter(
                x=[t["Entry Time"] for t in trades],
                y=[t["Entry Price"] for t in trades],
                mode="markers",
                marker=dict(
                    symbol="triangle-up",
                    color="lime",
                    size=11,
                    line=dict(color="white", width=1),
                ),
                name="Entry",
            ),
            row=1, col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=[t["Exit Time"] for t in trades],
                y=[t["Exit Price"] for t in trades],
                mode="markers",
                marker=dict(
                    symbol="triangle-down",
                    color="#ff5252",
                    size=11,
                    line=dict(color="white", width=1),
                ),
                name="Exit",
            ),
            row=1, col=1,
        )

    # ── Equity curve ──────────────────────────────────────────────────────────
    fig.add_trace(
        go.Scatter(
            x=equity.index,
            y=equity.values,
            line=dict(color="#40c4ff", width=1.5),
            fill="tozeroy",
            fillcolor="rgba(64,196,255,0.08)",
            name="Equity ($)",
        ),
        row=2, col=1,
    )

    # ── RSI ───────────────────────────────────────────────────────────────────
    fig.add_trace(
        go.Scatter(
            x=df.index,
            y=df["RSI"],
            line=dict(color="#ce93d8", width=1),
            name="RSI",
        ),
        row=3, col=1,
    )
    for lvl, clr in [(70, "#ff5252"), (50, "#555555"), (30, "#00e676")]:
        fig.add_hline(
            y=lvl,
            line=dict(color=clr, dash="dash", width=0.7),
            row=3, col=1,
        )

    fig.update_layout(
        template="plotly_dark",
        height=860,
        margin=dict(l=0, r=0, t=36, b=0),
        paper_bgcolor="#0e1117",
        plot_bgcolor="#0e1117",
        font=dict(family="monospace", color="#e0e0e0", size=12),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.01,
            xanchor="right",
            x=1,
        ),
    )
    fig.update_xaxes(rangeslider_visible=False, showgrid=False, zeroline=False)
    fig.update_yaxes(showgrid=True, gridcolor="#1e1e2e", zeroline=False)

    return fig


# ─────────────────────────────────────────────────────────────────────────────
# Main app
# ─────────────────────────────────────────────────────────────────────────────
def main() -> None:
    st.title("BTC Regime-Based Trading Dashboard")
    st.caption(
        "HMM 7-State · 8 Confirmations (≥7 required) · 2.5× Leverage · 48-h Cooldown"
    )

    df, trades, equity, metrics, state_df = build_dataset()

    # ── Current signal ────────────────────────────────────────────────────────
    regime_now = df["Regime_Label"].iloc[-1]
    confs_now = int(df["Confirmations"].iloc[-1])
    signal = "LONG" if (regime_now == BULL_LABEL and confs_now >= 7) else "CASH"
    close_now = float(df["Close"].iloc[-1])

    col_sig, col_reg, col_conf, col_px = st.columns(4)
    col_sig.metric(
        "Current Signal",
        signal,
        delta="Active" if signal == "LONG" else "Waiting",
        delta_color="normal" if signal == "LONG" else "off",
    )
    col_reg.metric("Detected Regime", regime_now)
    col_conf.metric("Confirmations", f"{confs_now} / 8")
    col_px.metric("BTC Price", f"${close_now:,.0f}")

    st.divider()

    # ── Performance metrics ───────────────────────────────────────────────────
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Total Return", f"{metrics['Total Return (%)']:+.2f}%")
    m2.metric(
        "Alpha vs B&H",
        f"{metrics['Alpha (%)']:+.2f}%",
        delta=f"B&H: {metrics['Buy & Hold Return (%)']:+.2f}%",
    )
    m3.metric("Win Rate", f"{metrics['Win Rate (%)']:.1f}%")
    m4.metric("Max Drawdown", f"{metrics['Max Drawdown (%)']:.2f}%")
    m5.metric("Total Trades", str(metrics["Total Trades"]))

    st.divider()

    # ── Chart ─────────────────────────────────────────────────────────────────
    lookback = st.slider(
        "Chart lookback (hours)",
        min_value=168,
        max_value=len(df),
        value=min(2160, len(df)),
        step=24,
    )
    plot_df = df.iloc[-lookback:].copy()
    plot_equity = equity.iloc[-lookback:]
    cutoff = plot_df.index[0]
    plot_trades = [t for t in trades if pd.Timestamp(t["Entry Time"]) >= cutoff]

    st.plotly_chart(
        build_chart(plot_df, plot_equity, plot_trades),
        use_container_width=True,
    )

    # ── Trade log ─────────────────────────────────────────────────────────────
    st.subheader("Trade Log")
    if trades:
        tdf = (
            pd.DataFrame(trades)
            .sort_values("Entry Time", ascending=False)
            .reset_index(drop=True)
        )
        tdf["Win"] = tdf["Win"].map({True: "✅", False: "❌"})
        st.dataframe(tdf, use_container_width=True, hide_index=True)
    else:
        st.info("No trades were generated in the backtest period.")

    # ── Sidebar ───────────────────────────────────────────────────────────────
    with st.sidebar:
        st.header("Strategy Config")
        st.markdown(
            f"""
| Parameter | Value |
|---|---|
| HMM States | 7 |
| Features | Returns · Range · Vol-Vol |
| Min Confirmations | ≥ 7 / 8 |
| Leverage | 2.5× |
| Cooldown | 48 h |
| Starting Capital | ${INITIAL_CAPITAL:,.0f} |
"""
        )

        st.subheader("8 Confirmations")
        st.markdown(
            """
1. RSI < 90
2. Momentum > 1 %
3. Volatility < 6 %
4. Volume > SMA-20
5. ADX > 25
6. Price > EMA-200
7. MACD > Signal Line
8. Stochastic %K < 80
"""
        )

        st.subheader("HMM State Rankings")
        st.dataframe(state_df, use_container_width=True, hide_index=True)

        st.subheader("Regime Legend")
        st.markdown(
            """
🟢 **Bull Run** — highest mean return state
🔴 **Bear/Crash** — lowest mean return state
⬜ **Neutral** — transitional / ranging states
"""
        )


if __name__ == "__main__":
    main()
