# alpaca_order_once.py  — place a tiny paper order (e.g., 1 share AAPL)
# pip install alpaca-py python-dotenv
import os
from dotenv import load_dotenv
load_dotenv()

from alpaca.trading.client import TradingClient
from alpaca.trading.enums import OrderSide, TimeInForce
from alpaca.trading.requests import MarketOrderRequest

KEY = os.getenv("ALPACA_API_KEY"); SEC = os.getenv("ALPACA_SECRET_KEY")
if not (KEY and SEC): raise SystemExit("Missing ALPACA_API_KEY / ALPACA_SECRET_KEY in .env")

client = TradingClient(KEY, SEC, paper=True)

# BUY 1 share
order = MarketOrderRequest(symbol="AAPL", qty=1, side=OrderSide.BUY, time_in_force=TimeInForce.DAY)
trade = client.submit_order(order)
print("Submitted:", trade.id, trade.symbol, trade.qty, trade.side)

# To SELL later, run again with side=SELL (or change symbol/qty).
