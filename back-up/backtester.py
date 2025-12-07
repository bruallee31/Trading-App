# backtester.py
import pandas as pd
import numpy as np
import math


def _metrics_from_equity(equity_df: pd.DataFrame):
    """Compute advanced metrics from the equity curve.
    Returns dict with:
      CAGR, MaxDrawdown, Sharpe, Sortino, Calmar, VolatilityAnn,
      MaxDD_Duration (bars), UlcerIndex, TailRatio, Skew, Kurtosis
    """
    if equity_df is None or equity_df.empty or "Equity" not in equity_df.columns:
        return dict(
            CAGR=0.0, MaxDrawdown=0.0, Sharpe=0.0, Sortino=0.0, Calmar=0.0,
            VolatilityAnn=0.0, MaxDD_Duration=0, UlcerIndex=0.0,
            TailRatio=0.0, Skew=0.0, Kurtosis=0.0
        )

    eq = equity_df["Equity"].astype(float)
    rets = eq.pct_change().dropna()
    n = len(eq)
    if n < 2:
        return dict(
            CAGR=0.0, MaxDrawdown=0.0, Sharpe=0.0, Sortino=0.0, Calmar=0.0,
            VolatilityAnn=0.0, MaxDD_Duration=0, UlcerIndex=0.0,
            TailRatio=0.0, Skew=0.0, Kurtosis=0.0
        )

    years = max((n - 1) / 252.0, 1e-9)
    cagr = (eq.iloc[-1] / max(eq.iloc[0], 1e-9)) ** (1.0 / years) - 1.0

    # Drawdown & duration
    roll_max = eq.cummax()
    dd = (eq / roll_max) - 1.0
    max_dd = float(dd.min()) if not dd.empty else 0.0
    max_dur = 0
    cur = 0
    for v in dd:
        if v < 0:
            cur += 1
            if cur > max_dur:
                max_dur = cur
        else:
            cur = 0

    # Ulcer Index (RMS of drawdowns, fraction)
    ulcer = float((dd.pow(2).mean() ** 0.5)) if not dd.empty else 0.0

    # Volatility (annualized)
    vol_ann = float(rets.std(ddof=0) * (252.0 ** 0.5)) if len(rets) > 1 else 0.0

    # Sharpe (rf≈0)
    sharpe = float((rets.mean() / rets.std(ddof=0)) * (252.0 ** 0.5)) if (len(rets) > 1 and rets.std(ddof=0) > 0) else 0.0

    # Sortino (downside dev)
    neg = rets[rets < 0]
    dd_std = float(neg.std(ddof=0)) if len(neg) > 1 else 0.0
    sortino = float((rets.mean() / dd_std) * (252.0 ** 0.5)) if dd_std > 0 else 0.0

    # Calmar
    calmar = float(cagr / abs(max_dd)) if abs(max_dd) > 1e-9 else 0.0

    # Tail ratio (95th/|5th|)
    try:
        q95 = float(rets.quantile(0.95))
        q05 = float(rets.quantile(0.05))
        tail_ratio = float(q95 / abs(q05)) if abs(q05) > 1e-12 else (float("inf") if q95 > 0 else 0.0)
    except Exception:
        tail_ratio = 0.0

    skew = float(rets.skew()) if len(rets) > 2 else 0.0
    kurt = float(rets.kurtosis()) if len(rets) > 3 else 0.0

    return dict(
        CAGR=float(cagr), MaxDrawdown=float(max_dd), Sharpe=float(sharpe),
        Sortino=float(sortino), Calmar=float(calmar), VolatilityAnn=float(vol_ann),
        MaxDD_Duration=int(max_dur), UlcerIndex=float(ulcer), TailRatio=float(tail_ratio),
        Skew=float(skew), Kurtosis=float(kurt)
    )


def _metrics_from_trades(trade_df: pd.DataFrame):
    """Compute Profit Factor and Avg Trade % from trade log."""
    if trade_df is None or trade_df.empty or "Return %" not in trade_df.columns:
        return dict(ProfitFactor=0.0, AvgTradePct=0.0)

    rets = trade_df["Return %"].astype(float)
    gains = rets[rets > 0].sum()
    losses = -rets[rets < 0].sum()
    profit_factor = float(gains / losses) if losses > 0 else (float("inf") if gains > 0 else 0.0)
    avg_trade = float(rets.mean()) if len(rets) else 0.0
    return dict(ProfitFactor=profit_factor, AvgTradePct=avg_trade)


def backtest_signals(
    df,
    signal_column="Signal",
    initial_capital=100000,
    sl_pct=5.0,
    tp_pct=10.0,
    position_pct=25.0,
    fee_pct=0.10,             # commission per side, in %
    slippage_pct=0.05,        # slippage per side, in %
    mark_to_market=True,      # update equity every bar using close
    force_close_on_last=True  # if a trade is open on the last bar, exit at last close
):
    """
    Long-only, bar-close execution.
    - Enters on 'Buy' if flat (uses position_pct of current cash).
    - Exits on 'Sell' OR Stop-Loss OR Take-Profit (SL/TP priority).
    - Fees & slippage on each fill.
    - Equity recorded every bar (MTM toggle respected).
    """
    price_df  = df.copy()
    sig_series = df[signal_column] if signal_column in df.columns else pd.Series(index=df.index, dtype=object)

    cash = float(initial_capital)
    shares = 0.0
    entry_price = None       # executed entry (with slippage) used for SL/TP logic & display
    entry_date  = None
    total_fees  = 0.0

    trades = []
    equity_curve = []

    # Risk / sizing
    sl_mult   = 1.0 - sl_pct/100.0 if sl_pct and sl_pct > 0 else None
    tp_mult   = 1.0 + tp_pct/100.0 if tp_pct and tp_pct > 0 else None
    pos_frac  = max(0.0, min(1.0, position_pct/100.0))

    # Costs
    fee_rate  = (fee_pct or 0.0) / 100.0
    slip_rate = (slippage_pct or 0.0) / 100.0
    slip_in   = 1.0 + slip_rate   # worse buy
    slip_out  = 1.0 - slip_rate   # worse sell

    # For net-of-fee return calc
    entry_cost_net = None  # (gross buy + buy_fee)

    def record_equity(date, px):
        if mark_to_market:
            eq = cash + shares * px
        else:
            # step-like: value shares at entry price while open
            base_px = entry_price if (shares > 0 and entry_price is not None) else px
            eq = cash + shares * base_px
        equity_curve.append({"Date": date, "Equity": eq})

    for date, row in price_df.iterrows():
        px  = float(row["Close"])
        sig = sig_series.get(date, np.nan)

        # Risk exits first
        exit_reason = None
        if shares > 0 and entry_price is not None:
            if sl_mult and px <= entry_price * sl_mult:
                exit_reason = "Stop-Loss"
            elif tp_mult and px >= entry_price * tp_mult:
                exit_reason = "Take-Profit"

        # Exits (risk or signal)
        if shares > 0 and (exit_reason or sig == "Sell"):
            sell_exec = px * slip_out
            gross_sell = shares * sell_exec
            sell_fee = gross_sell * fee_rate
            cash += (gross_sell - sell_fee)
            total_fees += sell_fee

            # Net return (includes fees)
            net_pnl = (gross_sell - sell_fee) - (entry_cost_net or 0.0)
            net_ret = (net_pnl / entry_cost_net) if entry_cost_net else 0.0

            trades.append({
                "Buy Date":  entry_date,
                "Buy Price": round(entry_price, 4),
                "Sell Date": date,
                "Sell Price": round(sell_exec, 4),
                "Return %": round(net_ret * 100.0, 2),
                "Exit": exit_reason or "Signal",
            })

            shares = 0.0
            entry_price = None
            entry_cost_net = None
            entry_date = None

        # Entry
        if shares == 0.0 and sig == "Buy":
            alloc = cash * pos_frac
            if alloc > 0:
                buy_exec = px * slip_in
                new_shares = alloc / buy_exec
                gross_buy = new_shares * buy_exec
                buy_fee = gross_buy * fee_rate

                cash -= (gross_buy + buy_fee)
                total_fees += buy_fee
                shares = new_shares
                entry_price = buy_exec
                entry_cost_net = gross_buy + buy_fee
                entry_date = date

        # Equity each bar
        record_equity(date, px)

    # Force close remaining position at end
    if force_close_on_last and shares > 0:
        last_date = price_df.index[-1]
        last_px   = float(price_df["Close"].iloc[-1])
        sell_exec = last_px * slip_out
        gross_sell = shares * sell_exec
        sell_fee = gross_sell * fee_rate

        cash += (gross_sell - sell_fee)
        total_fees += sell_fee

        net_pnl = (gross_sell - sell_fee) - (entry_cost_net or 0.0)
        net_ret = (net_pnl / entry_cost_net) if entry_cost_net else 0.0

        trades.append({
            "Buy Date":  entry_date,
            "Buy Price": round(entry_price, 4),
            "Sell Date": last_date,
            "Sell Price": round(sell_exec, 4),
            "Return %": round(net_ret * 100.0, 2),
            "Exit": "Force-Close",
        })

        shares = 0.0
        entry_price = None
        entry_cost_net = None
        entry_date = None
        # ensure last equity point reflects forced close
        record_equity(last_date, last_px)

    trade_df = pd.DataFrame(trades)
    equity_df = pd.DataFrame(equity_curve).set_index("Date") if equity_curve else pd.DataFrame(columns=["Equity"])
    equity_df.index = pd.to_datetime(equity_df.index)
    equity_df = equity_df[~equity_df.index.duplicated(keep="last")].sort_index()


    # Summary (existing fields)
    final_equity = float(equity_df["Equity"].iloc[-1]) if not equity_df.empty else initial_capital
    summary = {
        "Initial Capital": initial_capital,
        "Final Capital": round(final_equity, 2),
        "Total Trades": len(trade_df),
        "Win Rate": round((trade_df["Return %"] > 0).mean() * 100, 2) if len(trade_df) > 0 else 0.0,
        "Total Fees Paid": round(total_fees, 2),
        "Fee % per side": fee_pct,
        "Slippage % per side": slippage_pct
    }

    # NEW: advanced metrics
    summary.update(_metrics_from_equity(equity_df))
    summary.update(_metrics_from_trades(trade_df))

    return trade_df, equity_df, summary
