# alpaca_bridge.py — paper trade stocks OR crypto from a JSON signal
# Usage:
#   python alpaca_bridge.py latest_signal.json
#
# Example JSONs:
#   # Crypto buys/sells work 24/7 (recommended: use notional dollars)
#   {"symbol":"BTC-USD","signal":"Buy","notional":25}
#   {"symbol":"BTC-USD","signal":"Sell","notional":25}
#
#   # Stock during RTH only (use extended_hours:true to allow after-hours)
#   {"symbol":"AAPL","signal":"Buy","position_pct":25,"extended_hours":true}
#
#   # Limit orders (both asset classes)
#   {"symbol":"BTC-USD","signal":"Buy","order_type":"limit","limit_price":63000,"notional":50}
#   {"symbol":"AAPL","signal":"Sell","order_type":"limit","limit_price":231.2,"position_pct":50}
#
# JSON fields supported:
#   symbol           e.g. "AAPL", "BTC-USD", "BTC/USD", "BTCUSD"
#   signal           "Buy" | "Sell"
#   position_pct     % of available cash (for buys) or % of position (for sells)
#   notional         dollar amount to trade (crypto-friendly; min $10); overrides position_pct where relevant
#   order_type       "market" (default) | "limit"
#   limit_price      required if order_type == "limit"
#   extended_hours   (equities only) true/false; default false
#   fallback_price   used only if live quote not available

import os, sys, json, math
from dotenv import load_dotenv
load_dotenv()

from alpaca.trading.client import TradingClient
from alpaca.trading.enums import OrderSide, TimeInForce
from alpaca.trading.requests import MarketOrderRequest, LimitOrderRequest

# STOCK data
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockLatestTradeRequest, StockLatestQuoteRequest

# CRYPTO data
from alpaca.data.historical import CryptoHistoricalDataClient
from alpaca.data.requests import CryptoLatestTradeRequest, CryptoLatestQuoteRequest


def is_probably_crypto(sym: str) -> bool:
    s = sym.upper()
    return ('/' in s) or ('-' in s) or s.endswith(('USD', 'USDT', 'USDC'))


def normalize_crypto_symbols(sym: str):
    """
    Return (order_symbol, data_symbol)
    order_symbol: BTCUSD   (for orders)
    data_symbol:  BTC/USD  (for data endpoints)
    """
    s = sym.upper().replace(' ', '')
    if '/' in s:
        base, quote = s.split('/')
    elif '-' in s:
        base, quote = s.split('-')
    elif s.endswith('USDT'):
        base, quote = s[:-4], 'USDT'
    elif s.endswith('USDC'):
        base, quote = s[:-4], 'USDC'
    elif s.endswith('USD'):
        base, quote = s[:-3], 'USD'
    else:
        base, quote = s, 'USD'
    return f"{base}{quote}", f"{base}/{quote}"


def latest_price_stock(dc, sym):
    try:
        t = dc.get_stock_latest_trade(StockLatestTradeRequest(symbol_or_symbols=sym))[sym]
        return float(t.price)
    except Exception:
        try:
            q = dc.get_stock_latest_quote(StockLatestQuoteRequest(symbol_or_symbols=sym))[sym]
            return float(q.ask_price or q.bid_price)
        except Exception:
            return None


def latest_price_crypto(dc, sym_with_slash):
    try:
        t = dc.get_crypto_latest_trade(CryptoLatestTradeRequest(symbol_or_symbols=sym_with_slash))[sym_with_slash]
        return float(t.price)
    except Exception:
        try:
            q = dc.get_crypto_latest_quote(CryptoLatestQuoteRequest(symbol_or_symbols=sym_with_slash))[sym_with_slash]
            return float(q.ask_price or q.bid_price)
        except Exception:
            return None


def get_pos_qty(trading, order_symbol):
    # Returns float; crypto positions can be fractional
    try:
        p = trading.get_open_position(order_symbol)
        return float(p.qty)
    except Exception:
        return 0.0


def main():
    if len(sys.argv) < 2:
        print("Usage: python alpaca_bridge.py latest_signal.json")
        sys.exit(2)
    sig_path = sys.argv[1]
    if not os.path.exists(sig_path):
        raise SystemExit(f"Signal file not found: {sig_path}")

    KEY, SEC = os.getenv("ALPACA_API_KEY"), os.getenv("ALPACA_SECRET_KEY")
    if not (KEY and SEC):
        raise SystemExit("Missing ALPACA_API_KEY / ALPACA_SECRET_KEY in .env")

    trading = TradingClient(KEY, SEC, paper=True)

    with open(sig_path, "r", encoding="utf-8") as f:
        sig = json.load(f)

    raw_symbol = str(sig["symbol"]).upper().strip()
    side = str(sig["signal"]).strip().lower()                 # "buy" | "sell"
    pct = float(sig.get("position_pct", 100.0))
    notional_override = sig.get("notional", None)             # dollars to trade
    order_type = str(sig.get("order_type", "market")).lower()
    limit_price = sig.get("limit_price", None)
    ext_hours = bool(sig.get("extended_hours", False))
    fallback_price = float(sig.get("fallback_price") or 0.0)

    # Pick asset class + data client
    is_crypto = is_probably_crypto(raw_symbol)
    if is_crypto:
        order_symbol, data_symbol = normalize_crypto_symbols(raw_symbol)  # e.g. BTCUSD, BTC/USD
        data_client = CryptoHistoricalDataClient(KEY, SEC)
        price = latest_price_crypto(data_client, data_symbol)
        tif = TimeInForce.GTC  # crypto supports GTC/IOC
    else:
        order_symbol = data_symbol = raw_symbol
        data_client = StockHistoricalDataClient(KEY, SEC)
        price = latest_price_stock(data_client, data_symbol)
        tif = TimeInForce.DAY  # equities default

    # Market-hours check (equities only)
    clock = trading.get_clock()
    if (not is_crypto) and (not clock.is_open) and (not ext_hours):
        print("Equity market is closed; set 'extended_hours': true in the JSON or run during market hours.")
        return

    # Fallback price if no quote
    if price is None:
        if limit_price is not None:
            price = float(limit_price)
        elif fallback_price > 0:
            price = fallback_price
        else:
            raise SystemExit("No quote; add 'fallback_price' or provide 'limit_price' in the JSON.")

    # Read account + position
    pos = get_pos_qty(trading, order_symbol)
    acct = trading.get_account()
    cash = float(acct.cash)

    # ----- BUY -----
    if side == "buy":
        if (pos > 0.0) and (not is_crypto):
            print(f"Already long {pos} {order_symbol}; nothing to do.")
            return

        if is_crypto and order_type == "market":
            # Prefer notional dollars for crypto market buys (fractional)
            notional = (float(notional_override) if notional_override is not None
                        else cash * (pct / 100.0))
            notional = max(10.0, float(notional))  # Alpaca crypto minimum $10
            order = MarketOrderRequest(
                symbol=order_symbol, notional=notional,
                side=OrderSide.BUY, time_in_force=tif
            )
        else:
            # Qty-based path (equities, or crypto limit using qty)
            if order_type == "limit":
                if limit_price is None:
                    raise SystemExit("limit_price is required for order_type='limit'.")
                # Allow fractional qty for crypto, whole shares for equities
                desired_notional = float(notional_override) if notional_override is not None else (cash * (pct/100.0))
                qty_raw = desired_notional / float(limit_price) if desired_notional > 0 else (cash * (pct/100.0) / float(price))
            else:  # market qty path
                desired_notional = float(notional_override) if notional_override is not None else (cash * (pct/100.0))
                qty_raw = desired_notional / float(price)

            qty = float(max(0.00000001, qty_raw))
            if not is_crypto:
                qty = max(1, int(math.floor(qty)))  # equities require whole shares

            if order_type == "limit":
                order = LimitOrderRequest(
                    symbol=order_symbol, qty=qty, side=OrderSide.BUY,
                    time_in_force=tif, limit_price=float(limit_price),
                    extended_hours=ext_hours
                )
            else:
                order = MarketOrderRequest(
                    symbol=order_symbol, qty=qty, side=OrderSide.BUY,
                    time_in_force=tif, extended_hours=ext_hours
                )

        trade = trading.submit_order(order)
        print(f"BUY submitted: {order_symbol} ({order_type.upper()}) | id={trade.id}")
        return

    # ----- SELL -----
    if side == "sell":
        if pos <= 0.0:
            print(f"No position in {order_symbol} to sell; nothing to do.")
            return

        if is_crypto and (order_type == "market") and (notional_override is not None):
            # Dollar-based sell for crypto market orders
            qty_raw = float(notional_override) / float(price)
        else:
            # Percent-of-position sell
            qty_raw = pos if pct >= 100.0 else max(0.00000001, pos * (pct / 100.0))

        qty = float(max(0.00000001, qty_raw))
        if not is_crypto:
            qty = max(1, int(math.floor(qty)))  # equities need integer shares

        if order_type == "limit":
            if limit_price is None:
                raise SystemExit("limit_price is required for order_type='limit'.")
            order = LimitOrderRequest(
                symbol=order_symbol, qty=qty, side=OrderSide.SELL,
                time_in_force=tif, limit_price=float(limit_price),
                extended_hours=ext_hours
            )
        else:
            order = MarketOrderRequest(
                symbol=order_symbol, qty=qty, side=OrderSide.SELL,
                time_in_force=tif, extended_hours=ext_hours
            )

        trade = trading.submit_order(order)
        print(f"SELL submitted: {qty} {order_symbol} ({order_type.upper()}) | id={trade.id}")
        return

    raise SystemExit("signal must be 'Buy' or 'Sell'")


if __name__ == "__main__":
    main()
