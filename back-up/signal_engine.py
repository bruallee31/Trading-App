import numpy as np
import pandas as pd
from ta.trend import MACD, EMAIndicator
from ta.momentum import RSIIndicator

# used only by walk-forward scoring
try:
    from backtester import backtest_signals  # your function
except Exception:
    backtest_signals = None  # graceful fallback


# ---------- utilities ----------

def _ensure_object_signal_like(df: pd.DataFrame, name: str) -> pd.Series:
    """Make an object-dtype signal column aligned to df.index."""
    return pd.Series([None] * len(df), index=df.index, dtype="object", name=name)

def _ensure_rsi(df: pd.DataFrame, length: int = 14) -> pd.DataFrame:
    """Always attach RSI column (if not present or all NaN)."""
    if "RSI" not in df.columns or df["RSI"].isna().all():
        try:
            df["RSI"] = RSIIndicator(close=df["Close"], window=length).rsi()
        except Exception:
            df["RSI"] = np.nan
    return df


# ---------- base indicators ----------

def compute_macd_signals(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    _ensure_rsi(df)  # ensure RSI exists for downstream panels/plots

    macd_i = MACD(close=df["Close"])
    df["MACD"] = macd_i.macd()
    df["MACD_signal"] = macd_i.macd_signal()

    sig = _ensure_object_signal_like(df, "MACD_signal_type")
    cross_up = (df["MACD"] > df["MACD_signal"]) & (df["MACD"].shift(1) <= df["MACD_signal"].shift(1))
    cross_dn = (df["MACD"] < df["MACD_signal"]) & (df["MACD"].shift(1) >= df["MACD_signal"].shift(1))
    sig[cross_up] = "Buy"
    sig[cross_dn] = "Sell"
    df["MACD_signal_type"] = sig
    return df


def compute_ema_signals(df: pd.DataFrame, fast: int = 12, slow: int = 26) -> pd.DataFrame:
    df = df.copy()
    _ensure_rsi(df)  # ensure RSI exists for downstream panels/plots

    df["EMA_fast"] = EMAIndicator(close=df["Close"], window=fast).ema_indicator()
    df["EMA_slow"] = EMAIndicator(close=df["Close"], window=slow).ema_indicator()

    sig = _ensure_object_signal_like(df, "EMA_signal_type")
    cross_up = (df["EMA_fast"] > df["EMA_slow"]) & (df["EMA_fast"].shift(1) <= df["EMA_slow"].shift(1))
    cross_dn = (df["EMA_fast"] < df["EMA_slow"]) & (df["EMA_fast"].shift(1) >= df["EMA_slow"].shift(1))
    sig[cross_up] = "Buy"
    sig[cross_dn] = "Sell"
    df["EMA_signal_type"] = sig
    return df


def compute_rsi_signals(df: pd.DataFrame, lower: int = 30, upper: int = 70) -> pd.DataFrame:
    df = df.copy()
    _ensure_rsi(df)

    sig = _ensure_object_signal_like(df, "RSI_signal_type")
    sig[df["RSI"] < lower] = "Buy"
    sig[df["RSI"] > upper] = "Sell"
    df["RSI_signal_type"] = sig
    return df


# ---------- helpers for hybrid signals ----------

def _macd_cross(df: pd.DataFrame) -> pd.Series:
    macd_i = MACD(close=df["Close"])
    macd = macd_i.macd()
    macds = macd_i.macd_signal()
    sig = _ensure_object_signal_like(df, "MACD_base")
    sig[(macd > macds) & (macd.shift(1) <= macds.shift(1))] = "Buy"
    sig[(macd < macds) & (macd.shift(1) >= macds.shift(1))] = "Sell"
    return sig

def _ema_cross(df: pd.DataFrame, fast=12, slow=26) -> pd.Series:
    f = EMAIndicator(close=df["Close"], window=fast).ema_indicator()
    s = EMAIndicator(close=df["Close"], window=slow).ema_indicator()
    sig = _ensure_object_signal_like(df, "EMA_base")
    sig[(f > s) & (f.shift(1) <= s.shift(1))] = "Buy"
    sig[(f < s) & (f.shift(1) >= s.shift(1))] = "Sell"
    return sig

def _apply_rsi_filter(df: pd.DataFrame, base_sig: pd.Series, lower: int, upper: int, exit_thr: int) -> pd.Series:
    df = _ensure_rsi(df.copy())
    sig = _ensure_object_signal_like(df, "Hybrid_signal_type")
    buy  = (base_sig == "Buy")  & (df["RSI"] >= lower) & (df["RSI"] <= upper)
    sell = (base_sig == "Sell") | (df["RSI"] >= exit_thr)
    sig[buy]  = "Buy"
    sig[sell] = "Sell"
    return sig


# ---------- hybrid builders ----------

def compute_hybrid_macd_rsi(df: pd.DataFrame, lower=50, upper=65, exit_thr=70) -> pd.DataFrame:
    df = df.copy()
    _ensure_rsi(df)
    base = _macd_cross(df)
    df["Hybrid_signal_type"] = _apply_rsi_filter(df, base, lower, upper, exit_thr)
    # attach macd lines for plotting convenience
    macd_i = MACD(close=df["Close"])
    df["MACD"] = macd_i.macd()
    df["MACD_signal"] = macd_i.macd_signal()
    return df

def compute_hybrid_ema_rsi(df: pd.DataFrame, lower=50, upper=65, exit_thr=70, fast=12, slow=26) -> pd.DataFrame:
    df = df.copy()
    _ensure_rsi(df)
    base = _ema_cross(df, fast=fast, slow=slow)
    df["Hybrid_signal_type"] = _apply_rsi_filter(df, base, lower, upper, exit_thr)
    # attach EMAs for plotting convenience
    df["EMA_fast"] = EMAIndicator(close=df["Close"], window=fast).ema_indicator()
    df["EMA_slow"] = EMAIndicator(close=df["Close"], window=slow).ema_indicator()
    return df


# ---------- walk-forward optimizer for hybrids ----------

def walkforward_optimize_hybrid(
    df: pd.DataFrame,
    mode: str,                      # "MACD" or "EMA"
    train_days: int,
    test_days: int,
    base_lower: int = 50,
    base_upper: int = 65,
    base_exit: int = 70,
) -> tuple[pd.DataFrame, pd.DataFrame, tuple | None]:
    """
    Rolling walk-forward optimization for RSI bands on top of MACD/EMA hybrid.
    Returns:
        df_out (with Hybrid_signal_type and helper cols),
        segments_df (start, end, params),
        latest_params (tuple or None)
    """
    df = df.copy()
    _ensure_rsi(df)

    n = len(df)
    if n < train_days + test_days + 5:
        # Not enough data: build a plain hybrid and return defaults
        if mode.upper() == "MACD":
            out = compute_hybrid_macd_rsi(df, base_lower, base_upper, base_exit)
        else:
            out = compute_hybrid_ema_rsi(df, base_lower, base_upper, base_exit)
        return out, pd.DataFrame(), (base_lower, base_upper, base_exit)

    # coarse-but-fast grid
    lowers = range(40, 56, 5)     # 40,45,50,55
    uppers = range(60, 76, 5)     # 60..75
    exits  = range(65, 86, 5)     # 65..85

    df_out = df.copy()
    seg_rows = []
    latest_params = None

    start_idx = 0
    while start_idx + train_days + 1 <= n:
        tr_start = start_idx
        tr_end   = min(n, tr_start + train_days)
        te_end   = min(n, tr_end + test_days)

        tr_slice = df.iloc[tr_start:tr_end].copy()
        te_slice = df.iloc[tr_end:te_end].copy()
        if len(te_slice) < 1:
            break

        # grid search on train slice
        best_gain = -1e18
        best_params = (base_lower, base_upper, base_exit)

        for lo in lowers:
            for up in uppers:
                if up <= lo:
                    continue
                for ex in exits:
                    if ex < up:
                        continue

                    if mode.upper() == "MACD":
                        tr_df = compute_hybrid_macd_rsi(tr_slice.copy(), lo, up, ex)
                    else:
                        tr_df = compute_hybrid_ema_rsi(tr_slice.copy(), lo, up, ex)

                    if backtest_signals is None:
                        # fallback: simple score
                        score = ((tr_df["Hybrid_signal_type"] == "Buy").sum()
                                 - (tr_df["Hybrid_signal_type"] == "Sell").sum())
                    else:
                        _, eqdf, summ = backtest_signals(
                            tr_df, signal_column="Hybrid_signal_type",
                            sl_pct=0.0, tp_pct=0.0, position_pct=100.0,
                            fee_pct=0.0, slippage_pct=0.0
                        )
                        score = summ["Final Capital"] - summ["Initial Capital"]

                    if score > best_gain:
                        best_gain = score
                        best_params = (lo, up, ex)

        # apply best params to test window and stitch signals
        lo, up, ex = best_params
        latest_params = best_params

        if mode.upper() == "MACD":
            te_built = compute_hybrid_macd_rsi(te_slice.copy(), lo, up, ex)
        else:
            te_built = compute_hybrid_ema_rsi(te_slice.copy(), lo, up, ex)

        df_out.loc[te_built.index, "Hybrid_signal_type"] = te_built["Hybrid_signal_type"]

        # carry helpful cols for plotting (if present)
        for col in ("EMA_fast", "EMA_slow", "MACD", "MACD_signal", "RSI"):
            if col in te_built.columns:
                df_out.loc[te_built.index, col] = te_built[col]

        seg_rows.append({
            "start": df.index[tr_start],
            "end":   df.index[te_end - 1],
            "params": f"{lo},{up},{ex}",
        })

        start_idx = te_end
        if start_idx >= n:
            break

    segments_df = pd.DataFrame(seg_rows)
    return df_out, segments_df, latest_params
