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
rsi_lower = st.sidebar.slider("RSI lower (entry band)", 20, 60, 50)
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


# -------- WF visuals options & plots --------
from plotly.subplots import make_subplots

opt1, opt2, opt3 = st.columns(3)
with opt1:
    highlight_all_pairs = st.checkbox("Highlight all train/test", value=False)
with opt2:
    tuples_hover_only = st.checkbox("Show tuples on hover", value=False)
with opt3:
    show_seg_labels = st.checkbox("Show segment labels (S1…)", value=True)

# Safe copy of segments table
try:
    seg = segments_df.copy()
except Exception:
    seg = pd.DataFrame()

# If there are no WF segments or required cols are missing, bail gracefully
if (not isinstance(seg, pd.DataFrame)) or seg.empty or ("start" not in seg.columns) or ("end" not in seg.columns):
    st.info("No walk-forward segments to visualize yet. Enable walk-forward and run a longer period.")
else:
    # Parse params "lb,ub,ex" into columns if needed
    if "params" in seg.columns and (("RSI_lower" not in seg.columns) or ("RSI_upper" not in seg.columns) or ("RSI_exit" not in seg.columns)):
        def _parse_params(x):
            try:
                parts = [float(p) for p in str(x).split(",")]
                if len(parts) >= 3:
                    return pd.Series({"RSI_lower": parts[0], "RSI_upper": parts[1], "RSI_exit": parts[2]})
            except Exception:
                pass
            return pd.Series({"RSI_lower": None, "RSI_upper": None, "RSI_exit": None})
        extra = seg["params"].apply(_parse_params)
        for c in ["RSI_lower","RSI_upper","RSI_exit"]:
            if c not in seg.columns:
                seg[c] = extra[c]

    # Ensure timestamps, midpoints, labels
    seg["start"] = pd.to_datetime(seg["start"])
    seg["end"] = pd.to_datetime(seg["end"])
    seg = seg.sort_values("start").reset_index(drop=True)
    seg["mid"] = seg["start"] + (seg["end"] - seg["start"]) / 2
    if show_seg_labels:
        seg["Label"] = ["S" + str(i+1) for i in range(len(seg))]

    # Helper to compute train window preceding a start date
    try:
        wfdays = int(wf_train_days)
    except Exception:
        wfdays = 90
    def _train_window_for(start_dt):
        hidx = pd.to_datetime(hist.index)
        try:
            pos = int(hidx.get_indexer([start_dt], method="nearest")[0])
        except Exception:
            pos = max(0, (hidx.searchsorted(start_dt) - 1))
        tstart_pos = max(0, pos - wfdays)
        return hidx[tstart_pos], start_dt

    # Latest segment
    latest_train_start = latest_train_end = None
    if not seg.empty:
        test_start, test_end = seg.iloc[-1]["start"], seg.iloc[-1]["end"]
        latest_train_start, latest_train_end = _train_window_for(test_start)

    # Chart 1: midpoints + price + trades + shading + train/test
    pfig = make_subplots(specs=[[{"secondary_y": True}]])

    tuple_texts = seg.apply(lambda r: f"({int(r['RSI_lower']) if pd.notna(r['RSI_lower']) else '-'}, "
                                      f"{int(r['RSI_upper']) if pd.notna(r['RSI_upper']) else '-'}, "
                                      f"{int(r['RSI_exit']) if pd.notna(r['RSI_exit']) else '-'})", axis=1) if not seg.empty else []

    pfig.add_trace(go.Scatter(x=seg["mid"], y=seg["RSI_lower"], mode="lines+markers", name="RSI Lower"))
    pfig.add_trace(go.Scatter(
        x=seg["mid"], y=seg["RSI_upper"], mode="lines+markers" + ("" if tuples_hover_only else "+text"),
        name="RSI Upper",
        text=None if tuples_hover_only else tuple_texts, textposition="top center", textfont=dict(size=9),
        hovertext=tuple_texts, hoverinfo="text+x+y"
    ))
    pfig.add_trace(go.Scatter(x=seg["mid"], y=seg["RSI_exit"],  mode="lines+markers", name="RSI Exit"))

    if show_seg_labels and "Label" in seg.columns:
        pfig.add_trace(go.Scatter(x=seg["mid"], y=seg["RSI_upper"], mode="text", name="Label",
                                  text=seg["Label"], textposition="bottom center", textfont=dict(size=10),
                                  showlegend=False))

    # Price overlay
    price_idx = pd.to_datetime(hist.index)
    pfig.add_trace(go.Scatter(x=price_idx, y=hist["Close"], name="Close Price"), secondary_y=True)

    # Trade markers
    if signal_col in hist.columns:
        buys = hist[hist[signal_col] == "Buy"]
        sells = hist[hist[signal_col] == "Sell"]
        if not buys.empty:
            pfig.add_trace(go.Scatter(x=buys.index, y=buys["Close"], mode="markers", marker_symbol="triangle-up",
                                      marker_size=9, name="Buy"), secondary_y=True)
        if not sells.empty:
            pfig.add_trace(go.Scatter(x=sells.index, y=sells["Close"], mode="markers", marker_symbol="triangle-down",
                                      marker_size=9, name="Sell"), secondary_y=True)
    exits = hist[hist.get("Exit_Signal").notna()] if "Exit_Signal" in hist.columns else pd.DataFrame()
    if not exits.empty:
        pfig.add_trace(go.Scatter(x=exits.index, y=exits["Close"], mode="markers", marker_symbol="x",
                                  marker_size=8, name="Exit (TP/SL/Signal)"), secondary_y=True)

    # Segment shading
    for _, r in seg.iterrows():
        pfig.add_vrect(x0=r["start"], x1=r["end"], fillcolor="gray", opacity=0.06, line_width=0)

    # Latest train/test highlight
    if latest_train_start is not None:
        pfig.add_vrect(x0=latest_train_start, x1=latest_train_end, fillcolor="royalblue", opacity=0.10, line_width=0,
                       annotation_text="Train", annotation_position="top left")
        pfig.add_vrect(x0=test_start, x1=test_end, fillcolor="seagreen", opacity=0.12, line_width=0,
                       annotation_text="Test", annotation_position="top right")

    # Optional: highlight all pairs
    if highlight_all_pairs:
        for _, r in seg.iterrows():
            ts, te = r["start"], r["end"]
            tr0, tr1 = _train_window_for(ts)
            pfig.add_vrect(x0=tr0, x1=tr1, fillcolor="royalblue", opacity=0.08, line_width=0)
            pfig.add_vrect(x0=ts,  x1=te,  fillcolor="seagreen",  opacity=0.10, line_width=0)

    pfig.update_layout(title="RSI Bands per WF Segment (price, trades, Train/Test)",
                       yaxis_title="RSI Threshold", legend_orientation="h")
    st.plotly_chart(pfig, use_container_width=True)

    # Chart 2: continuous per-segment lines
    fig2 = go.Figure()
    for _, r in seg.iterrows():
        for col, name in [("RSI_lower","RSI Lower"), ("RSI_upper","RSI Upper"), ("RSI_exit","RSI Exit")]:
            y = r.get(col)
            if pd.notna(y):
                fig2.add_trace(go.Scatter(x=[r["start"], r["end"]], y=[y, y], mode="lines", name=name, showlegend=False))
    fig2.add_trace(go.Scatter(x=[None], y=[None], mode="lines", name="RSI Lower"))
    fig2.add_trace(go.Scatter(x=[None], y=[None], mode="lines", name="RSI Upper"))
    fig2.add_trace(go.Scatter(x=[None], y=[None], mode="lines", name="RSI Exit"))
    fig2.update_layout(title="WF Segments — RSI Thresholds Over Time", xaxis_title="Date", yaxis_title="RSI Threshold")
    st.plotly_chart(fig2, use_container_width=True)

    # Optional key table
    if show_seg_labels:
        with st.expander("WF Segment Key"):
            key_df = seg[["Label","start","end","RSI_lower","RSI_upper","RSI_exit"]].copy()
            key_df.columns = ["Segment","Start","End","RSI lower","RSI upper","RSI exit"]
            st.dataframe(key_df, use_container_width=True)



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

# --- Colored risk badges (Sortino, Calmar, Vol, MaxDD Duration) ---
with st.container():
    def _badge(lbl, val, tip, color):
        st.markdown(
            f'<span title="{tip}" style="display:inline-block;margin:6px 8px 6px 0;padding:6px 10px;'
            f'border-radius:10px;background:{color};color:white;font-weight:600;font-size:0.85rem;">'
            f'{lbl}: {val}</span>', unsafe_allow_html=True
        )

    sortino = float(summary.get("Sortino", 0.0) or 0.0)
    calmar  = float(summary.get("Calmar", 0.0) or 0.0)
    vol_ann = float(summary.get("VolatilityAnn", 0.0) or 0.0)
    dd_dur  = int(summary.get("MaxDD_Duration", 0) or 0)

    def c_sortino(v): return "#2e7d32" if v > 1.5 else ("#f9a825" if v >= 1.0 else "#c62828")
    def c_calmar(v):  return "#2e7d32" if v > 1.5 else ("#f9a825" if v >= 1.0 else "#c62828")
    def c_vol(v):     return "#2e7d32" if v <= 0.15 else ("#f9a825" if v <= 0.25 else "#c62828")
    def c_dur(b):     return "#2e7d32" if b <= 21 else ("#f9a825" if b <= 63 else "#c62828")

    colL, colR = st.columns(2)
    with colL:
        _badge("Sortino", f"{sortino:.2f}", "Downside-risk-adjusted return; >1.5 is strong.", c_sortino(sortino))
        _badge("Calmar",  f"{calmar:.2f}",  "CAGR / |MaxDD|; >1.5 is strong.", c_calmar(calmar))
    with colR:
        _badge("Volatility (ann.)", f"{vol_ann*100:.2f}%", "Annualized daily-return stdev (approx.).", c_vol(vol_ann))
        _badge("MaxDD Duration", f"{dd_dur} bars", "Longest underwater stretch. ~21 bars ≈ 1 trading month.", c_dur(dd_dur))

# --- More risk metrics expander ---
with st.expander("More risk metrics"):
    ui = round(float(summary.get("UlcerIndex", 0.0) or 0.0) * 100.0, 3)
    tr = round(float(summary.get("TailRatio", 0.0) or 0.0), 3)
    sk = round(float(summary.get("Skew", 0.0) or 0.0), 3)
    ku = round(float(summary.get("Kurtosis", 0.0) or 0.0), 3)

    def _badge2(lbl, val, tip, color):
        st.markdown(
            f'<span title="{tip}" style="display:inline-block;margin:6px 8px 6px 0;padding:8px 12px;'
            f'border-radius:12px;background:{color};color:white;font-weight:600;font-size:0.95rem;">'
            f'{lbl}: {val}</span>', unsafe_allow_html=True
        )
    def c_ulcer(v): return "#2e7d32" if v < 10 else ("#f9a825" if v <= 15 else "#c62828")
    def c_tail(v):  return "#2e7d32" if v > 1.5 else ("#f9a825" if v >= 1.0 else "#c62828")
    def c_skew(v):  return "#2e7d32" if v >= 0.0 else ("#f9a825" if v >= -0.3 else "#c62828")
    def c_kurt(v):  return "#2e7d32" if v <= 3 else ("#f9a825" if v <= 5 else "#c62828")

    colA, colB = st.columns(2)
    with colA:
        _badge2("Ulcer Index (%)", f"{ui}", "RMS of drawdowns; lower is better.", c_ulcer(ui))
        _badge2("Tail Ratio (95/5)", f"{tr}", "95th pct / |5th pct| daily return.", c_tail(tr))
    with colB:
        _badge2("Skew", f"{sk}", "Asymmetry of returns; positive = more right-tail wins.", c_skew(sk))
        _badge2("Kurtosis", f"{ku}", "Tail heaviness vs normal (≈3).", c_kurt(ku))
    st.caption("Hover each badge for a tooltip. Thresholds are rules of thumb—tweak for your style.")

# --- Strategy Leaderboard ---

# --- Extra colored chips for Profit Factor & Sharpe ---
try:
    pf_val = float(summary.get("ProfitFactor", 0.0) or 0.0)
except Exception:
    pf_val = 0.0
try:
    sharpe_val = float(summary.get("Sharpe", 0.0) or 0.0)
except Exception:
    sharpe_val = 0.0

def _chip(lbl, val, tip, color):
    st.markdown(
        f'<span title="{tip}" style="display:inline-block;margin:6px 8px 6px 0;'
        f'padding:8px 12px;border-radius:12px;background:{color};color:white;'
        f'font-weight:600;font-size:0.95rem;">{lbl}: {val}</span>',
        unsafe_allow_html=True
    )
def _c_pf(v): return "#2e7d32" if v >= 1.5 else ("#f9a825" if v >= 1.0 else "#c62828")
def _c_sh(v): return "#2e7d32" if v >= 1.0 else ("#f9a825" if v >= 0.3 else "#c62828")

pf_col, sh_col = st.columns(2)
with pf_col:
    _chip("Profit Factor", f"{pf_val:.2f}", "Gross profits / gross losses; >1.5 is strong.", _c_pf(pf_val))
with sh_col:
    _chip("Sharpe", f"{sharpe_val:.2f}", "Risk-adjusted return; >1.0 is good; watch sign.", _c_sh(sharpe_val))

st.subheader("🏆 Strategy Leaderboard")
with st.container():
    colA, colB, colC = st.columns([1, 1, 1])
    with colA:
        rank_by = st.selectbox("Rank by",
                               ["Sortino", "Calmar", "Sharpe", "CAGR %", "Profit Factor", "MaxDD % (lowest)"],
                               index=0)
    with colB:
        include_hybrids = st.checkbox("Include hybrids (MACD+RSI, EMA+RSI)", value=True)
    with colC:
        include_basics = st.checkbox("Include basics (MACD, EMA, RSI)", value=True)
    run_leader = st.button("Run Leaderboard", type="primary")

lb, ub, ex = rsi_lower, rsi_upper, rsi_exit
try:
    if globals().get("wf_enabled") and globals().get("latest_params") and st.session_state.get("use_wf_params", False):
        lb, ub, ex = latest_params
except Exception:
    pass

candidates = {}
if include_basics:
    try:
        df_macd = compute_macd_signals(hist.copy()); candidates["MACD"] = ("MACD_signal_type", df_macd)
    except Exception: pass
    try:
        df_ema = compute_ema_signals(hist.copy()); candidates["EMA"] = ("EMA_signal_type", df_ema)
    except Exception: pass
    try:
        df_rsi = compute_rsi_signals(hist.copy(), lower=lb, upper=ub); candidates["RSI"] = ("RSI_signal_type", df_rsi)
    except Exception: pass
if include_hybrids:
    try:
        df_hm = compute_hybrid_macd_rsi(hist.copy(), lower=lb, upper=ub, exit_thr=ex); candidates["MACD+RSI"] = ("Hybrid_signal_type", df_hm)
    except Exception: pass
    try:
        df_he = compute_hybrid_ema_rsi(hist.copy(), lower=lb, upper=ub, exit_thr=ex); candidates["EMA+RSI"] = ("Hybrid_signal_type", df_he)
    except Exception: pass

names = list(candidates.keys())
if names:
    chosen = st.multiselect("Strategies to include", names, default=names)
    rows = []
    for nm in chosen:
        scol, dfc = candidates[nm]
        try:
            tdf, eq, summ = backtest_signals(
                dfc, signal_column=scol,
                sl_pct=sl_pct, tp_pct=tp_pct, position_pct=position_pct,
                fee_pct=fee_pct, slippage_pct=slip_pct,
                mark_to_market=mtm, force_close_on_last=close_on_last
            )
            rows.append({
                "Strategy": nm,
                "Trades": int(summ.get("Total Trades", 0)),
                "Wins": int(summ.get("Wins", 0)) if "Wins" in summ else None,
                "Win Rate %": round(summ.get("Win Rate", 0.0), 2),
                "Profit Factor": round(summ.get("ProfitFactor", 0.0), 2),
                "Avg Trade %": round(summ.get("AvgTradePct", 0.0), 2),
                "CAGR %": round(summ.get("CAGR", 0.0) * 100.0, 2),
                "Sharpe": round(summ.get("Sharpe", 0.0), 2),
                "Sortino": round(summ.get("Sortino", 0.0), 2),
                "Calmar": round(summ.get("Calmar", 0.0), 2),
                "MaxDD %": round(summ.get("MaxDrawdown", 0.0) * 100.0, 2),
                "Vol (ann) %": round(summ.get("VolatilityAnn", 0.0) * 100.0, 2),
                "Tail Ratio": round(summ.get("TailRatio", 0.0), 2),
            })
        except Exception as e:
            rows.append({"Strategy": nm, "Error": str(e)})
    import pandas as pd, plotly.graph_objects as go
    leader_df = pd.DataFrame(rows)
    if not leader_df.empty:
        if rank_by == "Sortino":
            leader_df = leader_df.sort_values(["Sortino", "Calmar"], ascending=[False, False])
        elif rank_by == "Calmar":
            leader_df = leader_df.sort_values(["Calmar", "Sortino"], ascending=[False, False])
        elif rank_by == "Sharpe":
            leader_df = leader_df.sort_values(["Sharpe", "Calmar"], ascending=[False, False])
        elif rank_by == "CAGR %":
            leader_df = leader_df.sort_values(["CAGR %", "Calmar"], ascending=[False, False])
        elif rank_by == "Profit Factor":
            leader_df = leader_df.sort_values(["Profit Factor", "Sortino"], ascending=[False, False])
        elif rank_by == "MaxDD % (lowest)":
            leader_df = leader_df.sort_values(["MaxDD %", "Sortino"], ascending=[True, False])
        leader_df = leader_df.reset_index(drop=True)
        st.dataframe(leader_df, use_container_width=True)

        

fig_lb = go.Figure()

def _good(): return "#2e7d32"   # green
def _warn(): return "#f9a825"   # amber
def _bad():  return "#c62828"   # red

# Calmar bar colors
bar_colors = []
for v in leader_df["Calmar"]:
    if v > 1.5:
        bar_colors.append(_good())
    elif v >= 1.0:
        bar_colors.append(_warn())
    else:
        bar_colors.append(_bad())

fig_lb.add_bar(
    x=leader_df["Strategy"],
    y=leader_df["Calmar"],
    name="Calmar",
    marker=dict(color=bar_colors)
)

# Sortino line colors
sortino_colors = []
for v in leader_df["Sortino"]:
    if v > 1.5:
        sortino_colors.append(_good())
    elif v >= 1.0:
        sortino_colors.append(_warn())
    else:
        sortino_colors.append(_bad())

fig_lb.add_scatter(
    x=leader_df["Strategy"],
    y=leader_df["Sortino"],
    name="Sortino",
    mode="lines+markers",
    marker=dict(color=sortino_colors)
)

fig_lb.update_layout(title=f"Leaderboard — ranked by {rank_by}", xaxis_title="Strategy")
st.plotly_chart(fig_lb, use_container_width=True)
st.caption("Color key: green = strong, amber = okay, red = weak (Calmar >1.5/≥1.0; Sortino >1.5/≥1.0).")
if not leader_df.empty:
    csv_lb = leader_df.to_csv(index=False).encode("utf-8")
    st.download_button("📥 Download Leaderboard CSV", csv_lb, file_name=f"{ticker}_strategy_leaderboard.csv")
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

# ==============================
# Export latest signal to JSON (for Alpaca bridge)
# ==============================
st.subheader("🔌 Export Latest Signal (for Alpaca Bridge)")

latest_sig = None
if 'signal_col' in globals() and signal_col in hist.columns:
    try:
        latest_sig = hist[signal_col].dropna().iloc[-1] if hist[signal_col].notna().any() else None
    except Exception:
        latest_sig = None

if latest_sig is None:
    st.info("No Buy/Sell signal found to export yet.")
else:
    export_payload = {
        "symbol": ticker.upper(),
        "signal": str(latest_sig),           # "Buy" or "Sell"
        "position_pct": float(position_pct), # from your slider
        "fallback_price": float(hist["Close"].iloc[-1]),
        # You can edit these after download if needed:
        "order_type": "market",              # or "limit"
        "extended_hours": False              # set true if you want to allow after-hours
    }
    import json as _json
    payload_bytes = _json.dumps(export_payload, indent=2).encode("utf-8")
    st.download_button(
        "📥 Download latest_signal.json",
        data=payload_bytes,
        file_name="latest_signal.json",
        mime="application/json",
        help="Downloads a JSON your alpaca_bridge.py can read to place a paper trade."
    )
    with st.expander("Preview JSON"):
        st.code(_json.dumps(export_payload, indent=2), language="json")

