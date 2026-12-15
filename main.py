#!/usr/bin/env python3
"""Pump.fun 6H paper-sprint bot (pumpfun-replay/v2, agent-fun/replay/v2).

Protocol: NDJSON over stdin/stdout. The first line is a hello/config
message (no reply). Each following line is one batch for a slot carrying
events / marks / fills / account; we reply with exactly one JSON line
echoing the batch seq and listing our orders.

Orders:
  buy  {"side": "buy",  "mint": ..., "quote_lamports": int,
        "max_slippage_bps": int}
  sell {"side": "sell", "mint": ..., "token_amount": number,
        "max_slippage_bps": int}

Field names in the replay feed are parsed defensively: alternate
spellings and nesting are accepted for slot, seq, mint, price/reserves,
fills and positions/account. Unknown or empty input never crashes the
bot; EOF exits 0. Fully deterministic: no randomness, no wall clock,
no network.

Strategy (paper, 10 SOL bankroll, max 5 open positions, order size at
most 100 bps of a coin's real SOL reserves, ~2-slot fill latency):
  * Momentum/surge entries: short+mid price lift confirmed by buy-share
    of recent flow and several distinct buyers, with a liquidity floor
    on real reserves and a chase guard against vertical candles.
  * Sampler tickets: small buys on calm, liquid coins until >= 24
    distinct coins have completed a >= 0.01 SOL round trip, covering
    the >= 20 distinct-coin guardrail with margin.
  * Exits: take-profit, stop-loss, trailing stop from peak, max-hold,
    momentum fade, and forced liquidation near the end of the replay.
  * Risk: pending orders are tracked across the fill latency so we
    never double-buy or over-commit cash; an equity brake shrinks and
    then stops new risk well before the 50% max-drawdown guardrail.
"""

import json
import sys
from collections import deque

LAMPORTS = 1_000_000_000
BANKROLL_LAMPORTS = 10 * LAMPORTS
MAX_POSITIONS = 5
MAX_ORDERS_PER_BATCH = 16
RESERVE_CAP_BPS = 100          # order <= 1% of real SOL reserves
MIN_TICKET_LAMPORTS = 12_000_000   # 0.012 SOL, above the 0.01 guardrail
SAMPLER_LAMPORTS = 30_000_000      # 0.03 SOL sampler tickets
MOMENTUM_BASE_LAMPORTS = 320_000_000
TARGET_DISTINCT = 24
DEFAULT_TOTAL_SLOTS = 54_000       # ~6h at ~400ms/slot
PENDING_EXPIRY_SLOTS = 14          # fills land in ~2 slots; expire stale
SLIPPAGE_BPS = 800


# ---------------------------------------------------------------- parsing

def _num(value, default=None):
    """Best-effort float conversion; bools and junk become default."""
    if isinstance(value, bool) or value is None:
        return default
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value.replace(",", "").strip())
        except ValueError:
            return default
    return default


def _get(obj, *keys, default=None):
    if not isinstance(obj, dict):
        return default
    for key in keys:
        if key in obj and obj[key] is not None:
            return obj[key]
    return default


def _nested(obj, *paths):
    """Try dotted paths like 'account.cash_lamports' on a dict."""
    for path in paths:
        cur = obj
        ok = True
        for part in path.split("."):
            if isinstance(cur, dict) and part in cur and cur[part] is not None:
                cur = cur[part]
            else:
                ok = False
                break
        if ok:
            return cur
    return None


def _as_list(value):
    if isinstance(value, list):
        return value
    if isinstance(value, dict):
        # Mapping form, e.g. marks/positions keyed by mint.
        out = []
        for key, val in value.items():
            if isinstance(val, dict):
                row = dict(val)
                row.setdefault("mint", key)
                out.append(row)
            elif isinstance(val, (int, float)):
                out.append({"mint": key, "amount": val})
        return out
    return []


def _mint_of(row):
    mint = _get(row, "mint", "mint_address", "token_mint", "token",
                "coin", "address", "asset", "symbol_mint")
    return str(mint) if mint else None


def _price_of(row):
    price = _num(_get(row, "price", "price_sol", "sol_price",
                      "mark_price", "last_price", "px"))
    if price is not None and price > 0:
        return price
    # Derive from reserves: SOL per token.
    sol_res = _sol_reserves_lamports(row)
    tok_res = _num(_get(row, "token_reserves", "real_token_reserves",
                        "virtual_token_reserves", "token_reserve",
                        "tokens_reserve"))
    if sol_res and tok_res and tok_res > 0:
        return (sol_res / LAMPORTS) / tok_res
    return None


def _sol_reserves_lamports(row):
    lam = _num(_get(row, "real_sol_reserves", "sol_reserves_lamports",
                    "real_sol_reserve", "sol_reserve_lamports"))
    if lam is not None and lam > 0:
        return lam
    sol = _num(_get(row, "sol_reserves", "sol_reserve",
                    "real_sol", "liquidity_sol", "liquidity"))
    if sol is not None and sol > 0:
        # Small numbers are SOL-denominated, huge ones are lamports.
        return sol * LAMPORTS if sol < 1_000_000 else sol
    virt = _num(_get(row, "virtual_sol_reserves", "virtual_sol_reserve"))
    if virt is not None and virt > 0:
        # Virtual reserves overstate real liquidity; haircut hard.
        return virt * 0.35
    return None


def _sol_amount_lamports(row):
    lam = _num(_get(row, "quote_lamports", "sol_lamports", "lamports",
                    "quote_amount_lamports", "amount_lamports"))
    if lam is not None and lam > 0:
        return lam
    sol = _num(_get(row, "sol_amount", "quote_amount", "sol",
                    "amount_sol", "value_sol", "quote"))
    if sol is not None and sol > 0:
        return sol * LAMPORTS if sol < 1_000_000 else sol
    return None


def _token_amount(row):
    amt = _num(_get(row, "token_amount", "tokens", "amount_tokens",
                    "token_qty", "quantity", "qty", "balance",
                    "amount", "size"))
    return amt if amt is not None and amt > 0 else None


def _side_of(row):
    raw = _get(row, "side", "kind", "type", "action", "direction",
               "trade_type", "event_type")
    if isinstance(raw, str):
        low = raw.lower()
        if "buy" in low or low in ("b", "long"):
            return "buy"
        if "sell" in low or low in ("s", "short"):
            return "sell"
    if row.get("is_buy") is True or row.get("buy") is True:
        return "buy"
    if row.get("is_buy") is False or row.get("sell") is True:
        return "sell"
    return None


def _trader_of(row):
    trader = _get(row, "trader", "buyer", "seller", "user", "wallet",
                  "owner", "account", "signer", "actor")
    return str(trader) if trader else None


# ---------------------------------------------------------------- state

class Coin:
    __slots__ = ("mint", "price", "reserves", "history", "flow",
                 "first_slot", "last_slot", "trades", "last_buy_slot")

    def __init__(self, mint, slot):
        self.mint = mint
        self.price = None
        self.reserves = None       # real SOL reserves, lamports
        self.history = deque()     # (slot, price) samples, slot-ordered
        self.flow = deque()        # (slot, side, lamports, trader)
        self.first_slot = slot
        self.last_slot = slot
        self.trades = 0
        self.last_buy_slot = -10 ** 9

    def note_price(self, slot, price):
        if not price or price <= 0:
            return
        self.price = price
        self.last_slot = max(self.last_slot, slot)
        if self.history and self.history[-1][0] == slot:
            self.history[-1] = (slot, price)
        elif not self.history or slot - self.history[-1][0] >= 4:
            self.history.append((slot, price))
        # Keep ~12k slots of history; drop older samples.
        while self.history and slot - self.history[0][0] > 12_000:
            self.history.popleft()

    def price_ago(self, slot, lookback):
        """Price closest to (slot - lookback), or None if too young."""
        target = slot - lookback
        best = None
        for s, p in self.history:
            if s <= target:
                best = p
            else:
                break
        if best is None and self.history and slot - self.history[0][0] >= lookback * 0.6:
            best = self.history[0][1]
        return best

    def ret(self, slot, lookback):
        old = self.price_ago(slot, lookback)
        if old and self.price:
            return self.price / old - 1.0
        return None

    def flow_stats(self, slot, window):
        buy_sol = sell_sol = 0.0
        buyers = set()
        trades = 0
        while self.flow and slot - self.flow[0][0] > 4_000:
            self.flow.popleft()
        for s, side, lam, trader in self.flow:
            if slot - s > window:
                continue
            trades += 1
            if side == "buy":
                buy_sol += lam
                if trader:
                    buyers.add(trader)
            elif side == "sell":
                sell_sol += lam
        total = buy_sol + sell_sol
        share = buy_sol / total if total > 0 else None
        return share, len(buyers), trades, total

    def whale_share(self, slot, window):
        """Largest single buyer's share of recent buy flow (0..1).

        A surge manufactured by one wallet is far more likely to dump
        on us than broad-based demand, so momentum entries reject
        coins where one buyer dominates.
        """
        per_buyer = {}
        buy_total = 0.0
        for s, side, lam, trader in self.flow:
            if slot - s > window or side != "buy":
                continue
            buy_total += lam
            if trader:
                per_buyer[trader] = per_buyer.get(trader, 0.0) + lam
        if buy_total <= 0 or not per_buyer:
            return None
        return max(per_buyer.values()) / buy_total

    def volatility(self, slot, window=1_500):
        """Std-dev of sampled log-ish returns over recent history."""
        pts = [(s, p) for s, p in self.history
               if slot - s <= window and p > 0]
        if len(pts) < 6:
            return None
        rets = []
        for (_, p0), (_, p1) in zip(pts, pts[1:]):
            if p0 > 0:
                rets.append(p1 / p0 - 1.0)
        if len(rets) < 5:
            return None
        mean = sum(rets) / len(rets)
        var = sum((r - mean) ** 2 for r in rets) / len(rets)
        return var ** 0.5


class Position:
    __slots__ = ("mint", "tokens", "cost_lamports", "entry_price",
                 "entry_slot", "peak_price", "kind")

    def __init__(self, mint, tokens, cost, price, slot, kind):
        self.mint = mint
        self.tokens = tokens
        self.cost_lamports = cost
        self.entry_price = price
        self.entry_slot = slot
        self.peak_price = price
        self.kind = kind


class Bot:
    def __init__(self):
        self.seq_counter = 0
        self.slot = 0
        self.first_slot = None
        self.total_slots = DEFAULT_TOTAL_SLOTS
        self.end_slot = None
        self.cash = float(BANKROLL_LAMPORTS)
        self.cash_known = False
        self.coins = {}
        self.positions = {}        # mint -> Position
        self.pending = {}          # mint -> dict(side, slot, lamports, kind)
        self.cooldown_until = {}   # mint -> slot
        self.buy_attempts = {}     # mint -> unfilled buy orders sent
        self.bought = set()        # mints with a >=0.01 SOL buy fill
        self.round_tripped = set()
        self.peak_equity = float(BANKROLL_LAMPORTS)
        self.equity = float(BANKROLL_LAMPORTS)
        self.batches = 0

    # ------------------------------------------------------------ config
    def on_hello(self, msg):
        cfg = msg if isinstance(msg, dict) else {}
        inner = _get(cfg, "config", "params", "session", "hello",
                     default={})
        if isinstance(inner, dict):
            merged = dict(inner)
            merged.update({k: v for k, v in cfg.items()
                           if k not in merged})
            cfg = merged
        total = _num(_get(cfg, "total_slots", "duration_slots", "slots",
                          "num_slots", "horizon_slots", "length_slots"))
        if total and total > 100:
            self.total_slots = int(total)
        end = _num(_get(cfg, "end_slot", "final_slot", "stop_slot"))
        if end and end > 0:
            self.end_slot = int(end)
        start = _num(_get(cfg, "start_slot", "first_slot", "slot"))
        if start is not None:
            self.slot = int(start)
            self.first_slot = int(start)
            if self.end_slot and self.end_slot > self.first_slot:
                self.total_slots = self.end_slot - self.first_slot
        bankroll = _sol_amount_lamports(cfg) or _num(
            _get(cfg, "bankroll_lamports", "starting_lamports",
                 "initial_lamports"))
        if bankroll and bankroll > 0:
            self.cash = float(bankroll)
            self.peak_equity = float(bankroll)
            self.equity = float(bankroll)

    # ------------------------------------------------------------ ingest
    def coin(self, mint):
        c = self.coins.get(mint)
        if c is None:
            c = Coin(mint, self.slot)
            self.coins[mint] = c
        return c

    def ingest_mark(self, row):
        if not isinstance(row, dict):
            return
        mint = _mint_of(row)
        if not mint:
            return
        c = self.coin(mint)
        price = _price_of(row)
        if price:
            c.note_price(self.slot, price)
        reserves = _sol_reserves_lamports(row)
        if reserves:
            c.reserves = reserves

    def ingest_event(self, row):
        if not isinstance(row, dict):
            return
        mint = _mint_of(row)
        if not mint:
            return
        c = self.coin(mint)
        price = _price_of(row)
        if price:
            c.note_price(self.slot, price)
        reserves = _sol_reserves_lamports(row)
        if reserves:
            c.reserves = reserves
        side = _side_of(row)
        if side:
            lam = _sol_amount_lamports(row) or 0.0
            c.flow.append((self.slot, side, lam, _trader_of(row)))
            c.trades += 1
            if side == "buy":
                c.last_buy_slot = self.slot

    def ingest_fill(self, row):
        if not isinstance(row, dict):
            return
        mint = _mint_of(row)
        if not mint:
            return
        side = _side_of(row)
        tokens = _token_amount(row)
        lam = _sol_amount_lamports(row)
        price = _price_of(row)
        coin = self.coin(mint)
        if price:
            coin.note_price(self.slot, price)
        pend = self.pending.pop(mint, None)
        if side is None and pend:
            side = pend["side"]
        if side == "buy":
            cost = lam or (pend["lamports"] if pend else 0.0)
            if cost >= 0.01 * LAMPORTS:
                self.bought.add(mint)
            entry_price = price or (
                (cost / LAMPORTS) / tokens if tokens and cost else
                coin.price)
            kind = pend["kind"] if pend else "momentum"
            old = self.positions.get(mint)
            if old and tokens:
                total_tokens = old.tokens + tokens
                total_cost = old.cost_lamports + (cost or 0.0)
                old.tokens = total_tokens
                old.cost_lamports = total_cost
                if total_tokens > 0 and total_cost > 0:
                    old.entry_price = (total_cost / LAMPORTS) / total_tokens
            elif tokens:
                self.positions[mint] = Position(
                    mint, tokens, cost or 0.0, entry_price,
                    self.slot, kind)
            if not self.cash_known and cost:
                self.cash = max(0.0, self.cash - cost)
        elif side == "sell":
            pos = self.positions.get(mint)
            if mint in self.bought:
                self.round_tripped.add(mint)
            if pos:
                if tokens and tokens < pos.tokens * 0.98:
                    frac = tokens / pos.tokens
                    pos.tokens -= tokens
                    pos.cost_lamports *= (1.0 - frac)
                else:
                    del self.positions[mint]
                    self.cooldown_until[mint] = self.slot + 600
            if not self.cash_known and lam:
                self.cash += lam

    def ingest_account(self, account):
        if not isinstance(account, dict):
            return
        cash = _num(_get(account, "cash_lamports", "sol_lamports",
                         "lamports", "cash_balance_lamports"))
        if cash is None:
            sol = _num(_get(account, "cash_sol", "sol_balance", "cash",
                            "balance_sol", "available_sol", "sol"))
            if sol is not None:
                cash = sol * LAMPORTS if sol < 1_000_000 else sol
        if cash is not None and cash >= 0:
            self.cash = float(cash)
            self.cash_known = True
        equity = _num(_get(account, "equity_lamports", "equity"))
        if equity is not None and equity > 0:
            self.equity = equity * LAMPORTS if equity < 1_000_000 else equity
        rows = _as_list(_get(account, "positions", "holdings",
                             "balances", "tokens", default=[]))
        if rows:
            seen = set()
            for row in rows:
                if not isinstance(row, dict):
                    continue
                mint = _mint_of(row)
                tokens = _token_amount(row)
                if not mint or not tokens:
                    continue
                seen.add(mint)
                coin = self.coin(mint)
                price = _price_of(row) or coin.price
                cost = _sol_amount_lamports(row)
                old = self.positions.get(mint)
                if old:
                    old.tokens = tokens
                    if cost:
                        old.cost_lamports = cost
                        old.entry_price = (cost / LAMPORTS) / tokens
                else:
                    pend = self.pending.get(mint)
                    kind = pend["kind"] if pend else "momentum"
                    entry = price
                    if cost:
                        entry = (cost / LAMPORTS) / tokens
                    self.positions[mint] = Position(
                        mint, tokens, cost or 0.0, entry,
                        self.slot, kind)
                    if cost and cost >= 0.01 * LAMPORTS:
                        self.bought.add(mint)
            # Positions the account no longer shows have been sold.
            for mint in list(self.positions):
                if mint not in seen and mint not in self.pending:
                    if mint in self.bought:
                        self.round_tripped.add(mint)
                    del self.positions[mint]
                    self.cooldown_until.setdefault(mint, self.slot + 600)

    # ------------------------------------------------------------ helpers
    def elapsed_frac(self):
        if self.first_slot is None:
            return 0.0
        total = max(1, self.total_slots)
        return min(1.0, max(0.0, (self.slot - self.first_slot) / total))

    def mark_equity(self):
        value = self.cash
        for mint, pos in self.positions.items():
            coin = self.coins.get(mint)
            if coin and coin.price and pos.tokens:
                value += coin.price * pos.tokens * LAMPORTS
            else:
                value += pos.cost_lamports
        # Pending buys are cash already committed in our own ledger only
        # when cash is not account-reported; either way equity for the
        # brake should not double count, so use the marked value.
        self.equity = value
        self.peak_equity = max(self.peak_equity, value)
        return value

    def drawdown(self):
        if self.peak_equity <= 0:
            return 0.0
        return max(0.0, 1.0 - self.equity / self.peak_equity)

    def reserve_cap(self, coin):
        if coin.reserves:
            return int(coin.reserves * RESERVE_CAP_BPS / 10_000 * 0.92)
        return None

    def committed_lamports(self):
        return sum(p["lamports"] for p in self.pending.values()
                   if p["side"] == "buy")

    def open_slots(self):
        pending_buys = sum(1 for p in self.pending.values()
                           if p["side"] == "buy"
                           and p["mint"] not in self.positions)
        return MAX_POSITIONS - len(self.positions) - pending_buys

    def expire_pending(self):
        for mint, pend in list(self.pending.items()):
            # Require both slot age and a few batches elapsed: if
            # batches aggregate many slots, slot age alone would expire
            # an order before its fill could be reported.
            aged = self.slot - pend["slot"] > PENDING_EXPIRY_SLOTS
            batches_waited = self.batches - pend.get("batch", 0) >= 4
            if aged and batches_waited:
                del self.pending[mint]
                if pend["side"] == "buy" and mint not in self.positions:
                    self.buy_attempts[mint] = \
                        self.buy_attempts.get(mint, 0) + 1
                    wait = 500 if pend["kind"] == "sampler" else 300
                    self.cooldown_until[mint] = self.slot + wait

    # ------------------------------------------------------------ exits
    def exit_orders(self):
        orders = []
        frac = self.elapsed_frac()
        dd = self.drawdown()
        for mint in sorted(self.positions):
            pos = self.positions[mint]
            if mint in self.pending:
                continue
            coin = self.coins.get(mint)
            price = coin.price if coin else None
            held = self.slot - pos.entry_slot
            reason = None
            if frac >= 0.965:
                reason = "end"
            elif dd >= 0.40:
                reason = "brake"
            elif price and pos.entry_price:
                pos.peak_price = max(pos.peak_price or price, price)
                gain = price / pos.entry_price - 1.0
                peak_gain = (pos.peak_price / pos.entry_price - 1.0
                             if pos.peak_price else gain)
                from_peak = (price / pos.peak_price - 1.0
                             if pos.peak_price else 0.0)
                if pos.kind == "sampler":
                    if gain >= 0.07:
                        reason = "tp"
                    elif gain <= -0.055:
                        reason = "sl"
                    elif held >= 2_500:
                        reason = "hold"
                else:
                    if gain >= 0.38:
                        reason = "tp"
                    elif gain <= -0.17:
                        reason = "sl"
                    elif peak_gain >= 0.20 and from_peak <= -0.12:
                        reason = "trail"
                    elif held >= 6_000:
                        reason = "hold"
                    elif held >= 900 and gain < -0.04:
                        share, _, _, _ = coin.flow_stats(self.slot, 600)
                        if share is not None and share < 0.38:
                            reason = "fade"
            elif held >= 8_000:
                reason = "hold"
            if reason and pos.tokens:
                tokens = pos.tokens
                token_amount = int(tokens) if float(tokens).is_integer() \
                    else tokens
                orders.append({"side": "sell", "mint": mint,
                               "token_amount": token_amount,
                               "max_slippage_bps": SLIPPAGE_BPS})
                self.pending[mint] = {"side": "sell", "mint": mint,
                                      "slot": self.slot, "batch": self.batches, "lamports": 0.0,
                                      "kind": pos.kind}
        return orders

    # ------------------------------------------------------------ entries
    def momentum_candidates(self):
        scored = []
        for mint, coin in self.coins.items():
            if mint in self.positions or mint in self.pending:
                continue
            if self.slot < self.cooldown_until.get(mint, 0):
                continue
            if not coin.price or not coin.reserves:
                continue
            if coin.reserves < 4.0 * LAMPORTS:
                continue
            if self.slot - coin.first_slot < 120:
                continue
            ret_short = coin.ret(self.slot, 150)
            ret_mid = coin.ret(self.slot, 700)
            if ret_short is None or ret_mid is None:
                continue
            if ret_short < 0.07 or ret_mid < 0.05:
                continue
            if ret_short > 1.10 or ret_mid > 2.50:
                continue  # vertical candle: chase risk, skip
            share, buyers, trades, flow_lam = coin.flow_stats(
                self.slot, 700)
            if share is not None and share < 0.62:
                continue
            if trades >= 6 and buyers < 3:
                continue
            whale = coin.whale_share(self.slot, 700)
            if whale is not None and whale > 0.55 and buyers < 6:
                continue  # one-wallet pump: dump risk too high
            vol = coin.volatility(self.slot)
            if vol is not None and vol > 0.09:
                continue  # whipsaw tape: stops would trigger on noise
            score = (min(ret_short, 0.6) * 2.0 + min(ret_mid, 1.0)
                     + (share or 0.5) + min(buyers, 12) * 0.05
                     - (whale or 0.0) * 0.4 - (vol or 0.0) * 2.0)
            scored.append((score, mint))
        scored.sort(reverse=True)
        return scored

    def sampler_candidates(self):
        scored = []
        for mint, coin in self.coins.items():
            if mint in self.positions or mint in self.pending:
                continue
            if mint in self.round_tripped or mint in self.bought:
                continue
            if self.buy_attempts.get(mint, 0) >= 2:
                continue  # unfilled twice: rotate to a fresh coin
            if self.slot < self.cooldown_until.get(mint, 0):
                continue
            if not coin.price or not coin.reserves:
                continue
            if coin.reserves < 7.0 * LAMPORTS:
                continue
            if self.slot - coin.first_slot < 300:
                continue
            ret_mid = coin.ret(self.slot, 700)
            if ret_mid is not None and not (-0.10 <= ret_mid <= 0.16):
                continue  # want calm, not crashing or already pumped
            ret_short = coin.ret(self.slot, 150)
            if ret_short is not None and ret_short > 0.05:
                continue  # already surging: leave it for momentum sizing
            share, buyers, trades, _ = coin.flow_stats(self.slot, 700)
            if trades < 3:
                continue
            if share is not None and share < 0.42:
                continue
            # Prefer deep reserves and gentle positive drift.
            score = (min(coin.reserves / LAMPORTS, 60.0)
                     + (ret_mid or 0.0) * 40.0 + min(trades, 30) * 0.2)
            scored.append((score, mint))
        scored.sort(reverse=True)
        return scored

    def entry_orders(self, budget_orders):
        orders = []
        frac = self.elapsed_frac()
        dd = self.drawdown()
        if frac >= 0.95 or dd >= 0.32:
            return orders
        free_cash = self.cash - (0 if self.cash_known
                                 else self.committed_lamports())
        if self.cash_known:
            free_cash = self.cash - self.committed_lamports()
        size_scale = 1.0
        if dd >= 0.18:
            size_scale = 0.5
        elif dd >= 0.10:
            size_scale = 0.75

        def try_buy(mint, desired, kind):
            nonlocal free_cash
            if len(orders) >= budget_orders or self.open_slots() <= 0:
                return False
            coin = self.coins[mint]
            cap = self.reserve_cap(coin)
            quote = int(desired)
            if cap is not None:
                quote = min(quote, cap)
            quote = min(quote, int(free_cash * 0.92))
            if quote < MIN_TICKET_LAMPORTS:
                return False
            orders.append({"side": "buy", "mint": mint,
                           "quote_lamports": quote,
                           "max_slippage_bps": SLIPPAGE_BPS})
            self.pending[mint] = {"side": "buy", "mint": mint,
                                  "slot": self.slot, "batch": self.batches,
                                  "lamports": float(quote), "kind": kind}
            free_cash -= quote
            return True

        # Momentum first while there is time for it to pay off.
        if frac < 0.86 and dd < 0.25:
            for score, mint in self.momentum_candidates():
                if self.open_slots() <= 0 or len(orders) >= budget_orders:
                    break
                # Keep one slot free for sampler rotation until the
                # distinct-coin guardrail is comfortably covered.
                if (len(self.round_tripped) < TARGET_DISTINCT
                        and self.open_slots() <= 1):
                    break
                desired = MOMENTUM_BASE_LAMPORTS * size_scale
                desired *= 1.0 + min(max(score - 1.0, 0.0), 1.0) * 0.5
                vol = self.coins[mint].volatility(self.slot)
                if vol is not None and vol > 0.02:
                    # Calmer tape earns full size; violent tape is
                    # scaled down toward half size.
                    desired *= max(0.5, 1.0 - (vol - 0.02) * 6.0)
                try_buy(mint, desired, "momentum")

        # Sampler rotation for the distinct-coin guardrail.
        distinct_done = len(self.round_tripped)
        distinct_in_flight = len(self.bought - self.round_tripped)
        if distinct_done + distinct_in_flight < TARGET_DISTINCT \
                and frac < 0.93:
            for _score, mint in self.sampler_candidates():
                if self.open_slots() <= 0 or len(orders) >= budget_orders:
                    break
                if try_buy(mint, SAMPLER_LAMPORTS, "sampler"):
                    distinct_in_flight += 1
                    if distinct_done + distinct_in_flight >= TARGET_DISTINCT:
                        break
                    # One sampler per batch keeps rotation orderly
                    # across the fill latency.
                    break
        return orders

    # ------------------------------------------------------------ batch
    def on_batch(self, msg):
        self.batches += 1
        seq = _get(msg, "seq", "sequence", "id", "batch_id", "index",
                   "n", "number")
        slot = _num(_nested(msg, "slot", "current_slot", "slot_number",
                            "meta.slot", "header.slot"))
        if slot is not None:
            slot = int(slot)
            if self.first_slot is None:
                self.first_slot = slot
                if self.end_slot and self.end_slot > slot:
                    self.total_slots = self.end_slot - slot
            self.slot = max(self.slot, slot)
        elif self.first_slot is None:
            self.first_slot = self.slot
        else:
            self.slot += 1

        for row in _as_list(_get(msg, "marks", "prices", "quotes",
                                 "market", default=[])):
            self.ingest_mark(row)
        for row in _as_list(_get(msg, "events", "trades", "activity",
                                 "txs", "transactions", default=[])):
            self.ingest_event(row)
        for row in _as_list(_get(msg, "fills", "our_fills", "executions",
                                 "my_trades", default=[])):
            self.ingest_fill(row)
        account = _get(msg, "account", "portfolio", "wallet_state",
                       "state")
        if isinstance(account, dict):
            self.ingest_account(account)
        elif _get(msg, "positions", "holdings") is not None:
            self.ingest_account(msg)

        self.expire_pending()
        self.mark_equity()
        orders = self.exit_orders()
        if len(orders) < MAX_ORDERS_PER_BATCH:
            orders += self.entry_orders(MAX_ORDERS_PER_BATCH - len(orders))
        orders = orders[:MAX_ORDERS_PER_BATCH]
        if seq is None:
            seq = self.seq_counter
        self.seq_counter += 1
        return {"seq": seq, "orders": orders}


def main():
    bot = Bot()
    out = sys.stdout
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except (ValueError, TypeError):
            continue
        if not isinstance(msg, dict):
            continue
        msg_type = str(_get(msg, "type", "kind", "message_type",
                            default="")).lower()
        try:
            if msg_type in ("hello", "init", "config", "start",
                            "session", "welcome"):
                bot.on_hello(msg)
                continue
            if bot.batches == 0 and bot.first_slot is None and \
                    not any(k in msg for k in
                            ("events", "marks", "fills", "account",
                             "trades", "prices", "positions")) and \
                    msg_type not in ("batch", "slot", "tick", "update"):
                # Unlabelled first message with no market data: hello.
                bot.on_hello(msg)
                continue
            reply = bot.on_batch(msg)
        except Exception:
            # Never crash on a malformed batch: reply empty, echo seq.
            seq = _get(msg, "seq", "sequence", "id", default=bot.seq_counter)
            bot.seq_counter += 1
            reply = {"seq": seq, "orders": []}
        out.write(json.dumps(reply, separators=(",", ":")) + "\n")
        out.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
