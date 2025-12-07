import streamlit as st
import pandas as pd
import yfinance as yf
import plotly.graph_objects as go
import plotly.express as px
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import requests

from backtester import backtest_signals
from signal_engine import (
    compute_macd_signals,
    compute_ema_signals,
    compute_rsi_signals,
    compute_hybrid_macd_rsi,
    compute_hybrid_ema_rsi,
    walkforward_optimize_hybrid,
)

st.set_page_config(page_title="Stock Dashboard", layout="wide")

# ==============================
# Sidebar
# ==============================
st.sidebar.title("🔍 Stock Dashboard")
ticker = st.sidebar.text_input("Enter Stock Ticker", "AAPL")
period = st.sidebar.selectbox("Period (trading days)", [30, 60, 90, 180, 252], index=4)

indicator_type = st.sidebar.radio(
    "Select Indicator",
    ("MACD", "EMA", "RSI", "MACD+RSI", "EMA+RSI"),
    index=0
)

# --- Hybrid (RSI filter) settings ---
st.sidebar.subheader("Hybrid Settings (RSI filter)")
rsi_lower = st.sidebar.slider("RSI lower (entry band)", 40, 60, 50)
rsi_upper = st.sidebar.slider("RSI upper (entry band)", 55, 75, 65)
rsi_exit  = st.sidebar.slider("RSI overbought (exit)", 60, 90, 70)

# --- Walk-Forward ---
st.sidebar.markdown("**Walk-Forward (optimize RSI bands per segment)**")
wf_enabled = st.sidebar.checkbox("Enable walk-forward (hybrid)", value=True)
wf_train_days = st.sidebar.number_input(
    "Train window (trading days)", min_value=40, max_value=252, value=90, step=10, key="wf_train"
)
wf_test_days = st.sidebar.number_input(
    "Test window (trading days)", min_value=10, max_value=120, value=30, step=5, key="wf_test"
)

# --- Trading costs / risk ---
st.sidebar.subheader("Risk / Sizing")
st.sidebar.markdown("**Trading Costs**")
fee_pct = st.sidebar.number_input("Commission (% per side)", min_value=0.0, max_value=1.0, value=0.10, step=0.01, key="fee")
slip_pct = st.sidebar.number_input("Slippage (% per side)",  min_value=0.0, max_value=1.0, value=0.05, step=0.01, key="slip")

st.sidebar.subheader("Backtest Options")
mtm = st.sidebar.checkbox("Mark-to-Market equity (update every bar)", value=True)
close_on_last = st.sidebar.checkbox("Force close open trade at end", value=True,
                                    help="If a trade is still open on the last bar, sell it at the last close.")

sl_pct = st.sidebar.number_input("Stop-Loss (%)", min_value=0.0, max_value=50.0, value=8.0, step=0.5, key="sl")
tp_pct = st.sidebar.number_input("Take-Profit (%)", min_value=0.0, max_value=100.0, value=10.0, step=0.5, key="tp")
position_pct = st.sidebar.slider("Position Size (% of capital)", 1, 100, 100)

# --- Display options ---
st.sidebar.markdown("**Display**")
show_param_badge = st.sidebar.checkbox("Show WF/Hybrid params badge", value=True)
show_rsi_bands   = st.sidebar.checkbox("Show RSI panel with bands", value=True)

# ==============================
# Data
# ==============================
stock = yf.Ticker(ticker)
hist = stock.history(period="1y")[['Open', 'High', 'Low', 'Close', 'Volume']].dropna()
hist = hist.tail(period).copy()

# Ensure clean price index (unique, timezone-naive)
hist.index = pd.to_datetime(hist.index).tz_localize(None)
hist = hist[~hist.index.duplicated(keep="last")].sort_index()


# ==============================
# Signals (with optional WF for hybrids)
# ==============================
segments_df = pd.DataFrame()
latest_params = None      # (lower, upper, exit)
wf_df = None              # stitched signals from WF (test windows)
wf_banner = None

if indicator_type == "MACD":
    hist = compute_macd_signals(hist)
    signal_col = "MACD_signal_type"

elif indicator_type == "EMA":
    hist = compute_ema_signals(hist)
    signal_col = "EMA_signal_type"

elif indicator_type == "RSI":
    hist = compute_rsi_signals(hist)
    signal_col = "RSI_signal_type"

elif indicator_type in ("MACD+RSI", "EMA+RSI"):
    # Run WF (try), else fall back to slider bands
    if wf_enabled:
        try:
            mode = "MACD" if indicator_type == "MACD+RSI" else "EMA"
            wf_df, segments_df, latest_params = walkforward_optimize_hybrid(
                hist.copy(), mode, wf_train_days, wf_test_days,
                rsi_lower, rsi_upper, rsi_exit
            )
        except Exception:
            wf_df, segments_df, latest_params = None, pd.DataFrame(), None

    # Sidebar: “Use latest WF params now”
    use_wf_params = False
    if wf_enabled and latest_params is not None:
        lo, up, ex = latest_params
        st.sidebar.markdown(f"**WF suggestion:** RSI lower **{lo}**, upper **{up}**, exit **{ex}**")
        use_wf_params = st.sidebar.checkbox("Use latest WF params now", value=False)

    if wf_enabled and wf_df is not None and not use_wf_params:
        # Use the stitched WF signals (test windows)
        hist = wf_df
        signal_col = "Hybrid_signal_type" if "Hybrid_signal_type" in hist.columns else "EMA_signal_type"
        wf_banner = f"Walk-Forward enabled ({indicator_type}). Segments: {len(segments_df)}"
    else:
        # Apply current sliders or the latest WF params globally
        lo, up, ex = (latest_params if (wf_enabled and latest_params and use_wf_params) else (rsi_lower, rsi_upper, rsi_exit))
        if indicator_type == "MACD+RSI":
            hist = compute_hybrid_macd_rsi(hist, lower=lo, upper=up, exit_thr=ex)
        else:
            hist = compute_hybrid_ema_rsi(hist, lower=lo, upper=up, exit_thr=ex)
        signal_col = "Hybrid_signal_type"
        if wf_enabled and latest_params and use_wf_params:
            wf_banner = f"Walk-Forward latest bands APPLIED → ({lo},{up},{ex})"

# ==============================
# Backtest
# ==============================
trades_df, equity_df, summary = backtest_signals(
    hist,
    signal_column=signal_col,
    sl_pct=sl_pct,
    tp_pct=tp_pct,
    position_pct=position_pct,
    fee_pct=fee_pct,
    slippage_pct=slip_pct
)

# Bind exits back to table for plotting exit markers
hist["Exit_Signal"] = pd.NA
if not trades_df.empty and "Sell Date" in trades_df.columns:
    trades_df["Sell Date"] = pd.to_datetime(trades_df["Sell Date"])
    for _, tr in trades_df.iterrows():
        dt = tr["Sell Date"]
        if dt in hist.index:
            hist.at[dt, "Exit_Signal"] = tr.get("Exit", "Exit")

# ==============================
# Header & WF banner
# ==============================
st.header("📊 Backtest Summary")
st.markdown(f"**Initial Capital:** ${summary['Initial Capital']:,}")
st.markdown(f"**Final Capital:** ${summary['Final Capital']:,}")
st.markdown(f"**Total Trades:** {summary['Total Trades']}")
st.markdown(f"**Win Rate:** {summary['Win Rate']}%")
st.markdown(f"**Total Fees Paid:** ${summary.get('Total Fees Paid', 0):,.2f}")

st.caption(
    f"SL: {sl_pct:.1f}% | TP: {tp_pct:.1f}% | Position: {position_pct:.0f}% "
    f"| Fees: {fee_pct:.2f}%/side | Slippage: {slip_pct:.2f}%/side "
    f"| MTM: {'On' if mtm else 'Off'} | Close@End: {'Yes' if close_on_last else 'No'}"
)

if indicator_type in ("MACD+RSI", "EMA+RSI"):
    msg = f"Walk-Forward {'enabled' if wf_enabled else 'disabled'} ({indicator_type})."
    if not segments_df.empty:
        msg += f" Segments: {len(segments_df)}."
    if latest_params:
        lb, ub, ex = latest_params
        msg += f" Latest params → RSI lower: {lb}, upper: {ub}, exit: {ex}"
    if wf_banner:
        msg += f"  |  {wf_banner}"
    st.info(msg)

# Show segments table if any
if not segments_df.empty:
    st.subheader("🧭 Walk-Forward Segments")
    st.dataframe(segments_df, use_container_width=True)


# --- Walk-Forward parameter evolution plots ---
if not segments_df.empty:
    st.subheader("🧩 Walk-Forward Parameter Evolution")

    # Parse segment parameters
    seg = segments_df.copy()
    seg["start"] = pd.to_datetime(seg["start"])
    seg["end"] = pd.to_datetime(seg["end"])
    seg["mid"] = seg["start"] + (seg["end"] - seg["start"]) / 2

    # Split "params" -> lower, upper, exit
    try:
        parts = seg["params"].str.split(",", expand=True).astype(int)
        seg["RSI_lower"] = parts[0]
        seg["RSI_upper"] = parts[1]
        seg["RSI_exit"]  = parts[2]
    except Exception:
        # Fallback in case of unexpected formatting
        parsed = seg["params"].str.extract(r"(?P<lo>\d+)\s*,\s*(?P<up>\d+)\s*,\s*(?P<ex>\d+)").astype(int)
        seg["RSI_lower"] = parsed["lo"]
        seg["RSI_upper"] = parsed["up"]
        seg["RSI_exit"]  = parsed["ex"]

    # Line plot (midpoint of each segment) for quick trend view
    pfig = go.Figure()
    pfig.add_trace(go.Scatter(x=seg["mid"], y=seg["RSI_lower"], mode="lines+markers", name="RSI Lower"))
    pfig.add_trace(go.Scatter(x=seg["mid"], y=seg["RSI_upper"], mode="lines+markers", name="RSI Upper"))
    pfig.add_trace(go.Scatter(x=seg["mid"], y=seg["RSI_exit"],  mode="lines+markers", name="RSI Exit"))
    pfig.update_layout(
        title="RSI Bands per WF Segment (at segment midpoints)",
        xaxis_title="Time",
        yaxis_title="RSI Threshold",
        yaxis=dict(range=[30, 90])
    )
    st.plotly_chart(pfig, use_container_width=True)

    # Segment-span plot (Gantt-like lines showing each segment's thresholds)
    span_fig = go.Figure()
    for _, r in seg.iterrows():
        span_fig.add_trace(go.Scatter(x=[r["start"], r["end"]], y=[r["RSI_lower"], r["RSI_lower"]],
                                      mode="lines", name="RSI Lower", showlegend=False))
        span_fig.add_trace(go.Scatter(x=[r["start"], r["end"]], y=[r["RSI_upper"], r["RSI_upper"]],
                                      mode="lines", name="RSI Upper", showlegend=False))
        span_fig.add_trace(go.Scatter(x=[r["start"], r["end"]], y=[r["RSI_exit"], r["RSI_exit"]],
                                      mode="lines", name="RSI Exit", showlegend=False))
    span_fig.update_layout(
        title="WF Segments — RSI Thresholds Over Time",
        xaxis_title="Date",
        yaxis_title="RSI Threshold",
        yaxis=dict(range=[30, 90])
    )
    st.plotly_chart(span_fig, use_container_width=True)

# ==============================
# Strategy analytics (simple)
# ==============================
def _safe_mean(s):
    return float(s.mean()) if len(s) else 0.0

if not trades_df.empty:
    avg_trade = _safe_mean(trades_df["Return %"])
    wins = (trades_df["Return %"] > 0).sum()
    pf = (
        (trades_df.loc[trades_df["Return %"] > 0, "Return %"].sum() /
         abs(trades_df.loc[trades_df["Return %"] <= 0, "Return %"].sum()))
        if (trades_df["Return %"] <= 0).any() else float("inf")
    )
else:
    avg_trade, wins, pf = 0.0, 0, 0.0

st.subheader("📈 Strategy Analytics")
c1, c2, c3 = st.columns(3)
c1.metric("Avg Trade %", f"{avg_trade:.2f}%")
c2.metric("Profit Factor", f"{pf:.2f}")
c3.metric("Trades (Wins)", f"{len(trades_df)} ({wins})")
m1, m2, m3 = st.columns(3)
m1.metric("CAGR", f"{summary.get('CAGR', 0.0)*100:.2f}%")
m2.metric("Sharpe", f"{summary.get('Sharpe', 0.00):.2f}")
m3.metric("Max Drawdown", f"{summary.get('MaxDrawdown', 0.0)*100:.2f}%")

# ==============================
# Price chart
# ==============================
st.subheader(f"📉 {ticker.upper()} Price & {indicator_type} Signals")
fig = go.Figure()
fig.add_trace(go.Scatter(x=hist.index, y=hist['Close'], name='Close Price', line=dict(color='blue')))

if indicator_type == "MACD":
    if "MACD" in hist and "MACD_signal" in hist:
        fig.add_trace(go.Scatter(x=hist.index, y=hist['MACD'], name='MACD', line=dict(color='cyan')))
        fig.add_trace(go.Scatter(x=hist.index, y=hist['MACD_signal'], name='Signal Line', line=dict(color='red')))
elif indicator_type == "EMA":
    if "EMA_fast" in hist and "EMA_slow" in hist:
        fig.add_trace(go.Scatter(x=hist.index, y=hist["EMA_fast"], name="EMA 12", line=dict(color="purple")))
        fig.add_trace(go.Scatter(x=hist.index, y=hist["EMA_slow"], name="EMA 26", line=dict(color="orange")))
elif indicator_type in ("MACD+RSI", "EMA+RSI"):
    if "EMA_fast" in hist and "EMA_slow" in hist:
        fig.add_trace(go.Scatter(x=hist.index, y=hist["EMA_fast"], name="EMA 12", line=dict(color="purple")))
        fig.add_trace(go.Scatter(x=hist.index, y=hist["EMA_slow"], name="EMA 26", line=dict(color="orange")))
    if "MACD" in hist and "MACD_signal" in hist and indicator_type == "MACD+RSI":
        fig.add_trace(go.Scatter(x=hist.index, y=hist['MACD'], name='MACD', line=dict(color='cyan')))
        fig.add_trace(go.Scatter(x=hist.index, y=hist['MACD_signal'], name='Signal Line', line=dict(color='red')))

# buy/sell markers
mask_b = (hist[signal_col] == "Buy") if signal_col in hist.columns else pd.Series(False, index=hist.index)
mask_s = (hist[signal_col] == "Sell") if signal_col in hist.columns else pd.Series(False, index=hist.index)

if mask_b.any():
    fig.add_trace(go.Scatter(
        x=hist.index[mask_b], y=hist["Close"][mask_b],
        mode='markers', marker=dict(symbol='triangle-up', color='green', size=10),
        name='Buy'
    ))
if mask_s.any():
    fig.add_trace(go.Scatter(
        x=hist.index[mask_s], y=hist["Close"][mask_s],
        mode='markers', marker=dict(symbol='triangle-down', color='red', size=10),
        name='Sell'
    ))

# Exit markers (TP/SL/Signal)
exit_mask = hist["Exit_Signal"].notna()
if exit_mask.any():
    fig.add_trace(go.Scatter(
        x=hist.index[exit_mask],
        y=hist["Close"][exit_mask],
        text=hist["Exit_Signal"][exit_mask],
        mode="markers+text",
        textposition="top center",
        marker=dict(symbol="x", color="black", size=9),
        name="Exit (TP/SL/Signal)",
        hovertemplate="Exit: %{text}<br>Price: %{y:.2f}<extra></extra>"
    ))

# Active bands for badge & RSI panel
if indicator_type in ("MACD+RSI", "EMA+RSI"):
    active_bands = latest_params if (wf_enabled and latest_params and wf_df is not None and not st.session_state.get("use_wf_params", False)) else (rsi_lower, rsi_upper, rsi_exit)
    # If user applied latest params globally:
    if wf_enabled and latest_params:
        lo_applied = st.session_state.get("applied_wf_bands", None)
else:
    active_bands = (rsi_lower, rsi_upper, rsi_exit) if indicator_type == "RSI" else None

# Param badge
if show_param_badge and (indicator_type in ("MACD+RSI", "EMA+RSI", "RSI")):
    lb, ub, ex = (latest_params if (wf_enabled and latest_params and wf_df is not None and not st.session_state.get("use_wf_params", False)) else (rsi_lower, rsi_upper, rsi_exit))
    fig.add_annotation(
        xref="paper", yref="paper", x=0.99, y=0.99,
        text=f"RSI bands: L={lb}, U={ub}, Exit={ex}" +
             (" (WF)" if (indicator_type in ("MACD+RSI","EMA+RSI") and wf_enabled and latest_params and wf_df is not None and not st.session_state.get("use_wf_params", False)) else ""),
        showarrow=False, align="right",
        bgcolor="rgba(0,0,0,0.6)", bordercolor="rgba(255,255,255,0.6)",
        font=dict(color="white", size=12), borderpad=6
    )

st.plotly_chart(fig, use_container_width=True)

# --- RSI PANEL WITH BANDS ---
if show_rsi_bands and (indicator_type in ("MACD+RSI","EMA+RSI","RSI")):
    # ensure RSI exists
    if "RSI" not in hist.columns or hist["RSI"].isna().all():
        try:
            from ta.momentum import RSIIndicator
            hist["RSI"] = RSIIndicator(close=hist["Close"]).rsi()
        except Exception:
            hist["RSI"] = None

    if "RSI" in hist.columns and hist["RSI"] is not None and hist["RSI"].notna().any():
        # decide active bands for panel
        bands = latest_params if (indicator_type in ("MACD+RSI","EMA+RSI") and wf_enabled and latest_params and wf_df is not None and not st.session_state.get("use_wf_params", False)) else (rsi_lower, rsi_upper, rsi_exit)
        lb, ub, ex = bands

        rsi_fig = go.Figure()
        rsi_fig.add_trace(go.Scatter(x=hist.index, y=hist["RSI"], name="RSI", line=dict(color="steelblue")))

        rsi_fig.add_hline(y=lb, line=dict(color="green", width=1, dash="dash"),
                          annotation_text=f"Lower {lb}", annotation_position="right")
        rsi_fig.add_hline(y=ub, line=dict(color="orange", width=1, dash="dash"),
                          annotation_text=f"Upper {ub}", annotation_position="right")
        rsi_fig.add_hline(y=ex, line=dict(color="red", width=1, dash="dash"),
                          annotation_text=f"Exit {ex}", annotation_position="right")

        rsi_fig.update_yaxes(range=[0, 100], title_text="RSI (0–100)")
        rsi_fig.update_layout(title=dict(text="RSI & Bands", x=0.01, xanchor="left"),
                              height=240, margin=dict(l=40, r=20, t=40, b=30))
        st.plotly_chart(rsi_fig, use_container_width=True)

# ==============================
# Equity Over Time (Strategy vs Buy & Hold)
# ==============================
st.subheader("📉 Equity Over Time (Strategy vs Buy & Hold)")

if not equity_df.empty and "Equity" in equity_df.columns:
    # 1) Clean & align indexes (drop duplicates, ensure datetime, sorted)
    eq = equity_df.copy()
    eq.index = pd.to_datetime(eq.index)
    eq = eq[~eq.index.duplicated(keep="last")].sort_index()

    px_idx = pd.to_datetime(hist.index)
    px_idx = pd.Index(px_idx).unique().sort_values()

    # 2) Reindex strategy equity across visible price dates
    equity_plot = eq.reindex(px_idx).ffill()

    # 3) Buy & Hold from the first visible bar
    bh = (hist["Close"] / hist["Close"].iloc[0]) * summary["Initial Capital"]
    bh.index = pd.to_datetime(bh.index)
    bh = bh[~bh.index.duplicated(keep="last")].sort_index()
    bh = bh.reindex(px_idx).ffill()
    bh.name = "Buy & Hold"

    # 4) Plot
    eq_fig = go.Figure()
    eq_fig.add_trace(go.Scatter(x=equity_plot.index, y=equity_plot["Equity"],
                                name="Strategy Equity", mode="lines"))
    eq_fig.add_trace(go.Scatter(x=bh.index, y=bh,
                                name="Buy & Hold", mode="lines"))
    eq_fig.update_layout(title="Equity Over Time", xaxis_title="Date", yaxis_title="Equity ($)")
    st.plotly_chart(eq_fig, use_container_width=True)
else:
    st.warning("No equity data available to plot.")


# ==============================
# Trade Log
# ==============================
st.subheader("📈 Trade Log")
st.dataframe(trades_df, use_container_width=True)

# ==============================
# Raw data tail + CSV
# ==============================
st.dataframe(hist.tail(period))
csv = hist.to_csv().encode('utf-8')
st.download_button("📤 Download Data as CSV", csv, file_name=f"{ticker}_data.csv")

# ==============================
# News Sentiment
# ==============================
st.subheader("📰 Recent News Headlines & Sentiment")
api_key = 'e7039e161c2846138a375bf3d1101b5c'
url = (
    f"https://newsapi.org/v2/everything?q={ticker}&"
    f"language=en&sortBy=publishedAt&pageSize=10&"
    f"domains=finance.yahoo.com,cnbc.com,marketwatch.com,wsj.com,bloomberg.com,forbes.com&"
    f"apiKey={api_key}"
)
try:
    response = requests.get(url, timeout=10)
    data = response.json()
except Exception:
    data = {}

analyzer = SentimentIntensityAnalyzer()
if data.get("status") == "ok" and data.get("articles"):
    for article in data["articles"][:10]:
        title = article.get("title") or ""
        if not title:
            continue
        score = analyzer.polarity_scores(title)["compound"]
        st.markdown(f"**📰 {title}**")
        st.markdown(f"📊 Sentiment: `{score:.3f}`")
        st.markdown("---")
else:
    st.warning("No news articles found.")
