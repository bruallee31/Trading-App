# alpaca_admin.py — quick admin utilities for Alpaca Paper
# Usage:
#   python alpaca_admin.py --clock
#   python alpaca_admin.py --positions
#   python alpaca_admin.py --list-open
#   python alpaca_admin.py --cancel-open
#   python alpaca_admin.py --close-all   (CAUTION)
import os, argparse
from dotenv import load_dotenv; load_dotenv()
from alpaca.trading.client import TradingClient
from alpaca.trading.requests import GetOrdersRequest
from alpaca.trading.enums import OrderStatus

def get_client():
    return TradingClient(os.getenv("ALPACA_API_KEY"), os.getenv("ALPACA_SECRET_KEY"), paper=True)

def cmd_clock(tc):
    clock = tc.get_clock()
    print("is_open:", clock.is_open, "| next_open:", clock.next_open, "| next_close:", clock.next_close)

def cmd_positions(tc):
    poss = tc.get_all_positions()
    if not poss:
        print("Positions: (none)")
        return
    print("Positions:")
    for p in poss:
        print(p.symbol, p.qty, p.market_value, "| avg_entry:", p.avg_entry_price)

def cmd_list_open(tc):
    req = GetOrdersRequest(status=OrderStatus.OPEN)
    orders = tc.get_orders(filter=req)
    if not orders:
        print("No open orders.")
        return
    for o in orders:
        print(o.id, o.symbol, o.side, o.qty, o.type, o.time_in_force, "| status:", o.status)

def cmd_cancel_open(tc):
    req = GetOrdersRequest(status=OrderStatus.OPEN)
    orders = tc.get_orders(filter=req)
    if not orders:
        print("No open orders to cancel.")
        return
    for o in orders:
        print("Canceling", o.id, o.symbol, o.qty, o.side, o.status)
        tc.cancel_order_by_id(o.id)

def cmd_close_all(tc):
    print("Closing ALL positions and canceling open orders…")
    tc.close_all_positions(cancel_orders=True)
    print("Done.")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--clock", action="store_true", help="Show market clock")
    p.add_argument("--positions", action="store_true", help="List open positions")
    p.add_argument("--list-open", action="store_true", help="List open orders")
    p.add_argument("--cancel-open", action="store_true", help="Cancel all open orders")
    p.add_argument("--close-all", action="store_true", help="Close all positions (CAUTION)")
    args = p.parse_args()

    tc = get_client()
    if args.clock: cmd_clock(tc)
    if args.positions: cmd_positions(tc)
    if args.list_open: cmd_list_open(tc)
    if args.cancel_open: cmd_cancel_open(tc)
    if args.close_all: cmd_close_all(tc)

    if not any(vars(args).values()):
        p.print_help()
