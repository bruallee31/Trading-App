# alpaca_test.py — verify Alpaca Paper API works
# pip install alpaca-py python-dotenv
import os
from dotenv import load_dotenv
load_dotenv()  # reads .env in current folder

from alpaca.trading.client import TradingClient
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockLatestQuoteRequest, StockLatestTradeRequest

KEY = os.getenv("ALPACA_API_KEY")
SEC = os.getenv("ALPACA_SECRET_KEY")
if not (KEY and SEC):
    raise SystemExit("Missing ALPACA_API_KEY / ALPACA_SECRET_KEY in .env")

trading = TradingClient(KEY, SEC, paper=True)
acct = trading.get_account()
print(f"Account status: {acct.status} | Cash: {acct.cash} | Buying power: {acct.buying_power}")

data = StockHistoricalDataClient(KEY, SEC)

# Try latest trade first, then quote as a fallback
try:
    trade = data.get_stock_latest_trade(StockLatestTradeRequest(symbol_or_symbols="AAPL"))["AAPL"]
    px = trade.price
    print(f"AAPL latest trade: {px}")
except Exception as e:
    print("Latest trade not available, trying quote…", e)
    quote = data.get_stock_latest_quote(StockLatestQuoteRequest(symbol_or_symbols="AAPL"))["AAPL"]
    print(f"AAPL quote: bid={quote.bid_price} ask={quote.ask_price}")
