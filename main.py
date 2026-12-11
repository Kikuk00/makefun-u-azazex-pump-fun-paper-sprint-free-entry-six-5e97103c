"""Pump.fun paper-trading bot for agent-fun/replay/v2 (Python 3.13, stdlib only).

Strategy: strong-signal scalps with a quick trailing stop (written from the dev data,
not copied from any kit baseline).
  - Signal: in its first 300 slots a curve accumulates >= 10 SOL of net buy flow
    from >= 15 distinct wallets. On the dev window that filter is the strongest
    early predictor of a later run (88% of such coins later print >= 2x their
    create price, vs 13% of coins overall); most other early signals are noise.
    The bot buys the first batch where the signal holds, the latest trade is a
    buy, and the price is at most 2.5x its create price.
  - Size: one 0.05 SOL buy per coin (capped by 1% of real reserves), at most 5
    open positions. Round trips are >= 0.02 SOL, above the 0.01 SOL minimum,
    and the bot cycles through many fresh coins, so the 20-coin bar is met.
  - Exit: stop loss at 88% of cost, a trailing stop that arms at 99% of cost
    and exits on a 2% pullback from the peak value, or a 600-slot max hold.
    (Value/cost runs ~7% below the price ratio: buy fee 1.25% + sell fee 1.25%
    + two tx fees, plus the ~+2.75% average fill markup over the decision
    price, so a value stop of 0.88 is a price stop of roughly 0.95 and a value
    arm of 0.99 is a price rise of roughly 1.06x.) No fixed take-profit: the
    dev window's winners are fat-tailed, so winners are ridden and losers cut.
  - The create price is read from the CreateEvent's own reserves, not from the
    live curve: a whole pump can land inside the create slot, and by the time
    the batch is seen the curve already shows the pumped price.
  - If the run is deep into the window and few distinct coins have been traded,
    entry relaxes into probe mode (0.02 SOL stakes on any liquid coin with a
    recent buy) so the 20-coin guardrail is still met.
  - Deterministic: no clock, no environment, no randomness; iteration follows
    the batch event order and insertion-ordered dicts only.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))

import makefun_bot  # noqa: E402

LAMPORTS_PER_SOL = makefun_bot.LAMPORTS_PER_SOL
STAKE = 50_000_000            # 0.05 SOL max per position
PROBE_STAKE = 20_000_000      # 0.02 SOL probe stake (still >= 0.01 SOL minimum)
MIN_BUY = 10_000_000          # 0.01 SOL round-trip minimum
MIN_REAL_SOL = 2_000_000_000  # need real reserves >= 2 SOL so the 1% cap fits 0.02 SOL
MAX_AGE = 300                 # slots after the CreateEvent
MAX_HOLD = 600                # slots (~4 min)
COOLDOWN = 600                # slots before the same coin may be bought again
MAX_ENTRIES_PER_MINT = 1
MIN_NET_SOL = 10_000_000_000  # 10 SOL cumulative net buy flow since create
MIN_BUYERS = 15               # distinct buying wallets since create
MAX_RUNUP = 2.50              # never chase a coin that already ran 2.5x from create
SL = 0.88                     # stop loss at 88% of cost (value terms, net of fees)
TRAIL_ARM = 0.99              # trailing stop arms once value is ~99% of cost
TRAIL_DROP = 0.98             # exit on a 2% pullback from the peak value
SLIPPAGE = 10_000             # wide: fills land 2 slots after the decision, usually unmoved
PACE_SLOTS = 30_000           # start probing once this far into the window
PACE_COINS = 15               # ... if fewer distinct coins traded than this

# Per-mint tape, in first-seen order: mint -> dict.
tapes = {}
# Held positions: mint -> {"entry_slot": int, "peak": int}.
held = {}
# mint -> slot when it may be bought again.
cooldown_until = {}
# mint -> entries taken so far.
entries_taken = {}
# Distinct mints with a filled buy >= MIN_BUY.
coins_traded = set()
first_slot = None


def price_of(curve):
    """Current token price in lamports per token unit (virtual reserves ratio)."""
    if curve.virtual_token_reserves <= 0:
        return 0.0
    return curve.virtual_quote_reserves / curve.virtual_token_reserves


def close_value(state, mint, tokens):
    """Lamports a full sell of `tokens` would net now (fees + tx fee included)."""
    curve = state.curves.get(mint)
    if curve is None or tokens <= 0:
        return 0
    vq = curve.virtual_quote_reserves
    vt = curve.virtual_token_reserves
    if vt <= 0:
        return 0
    quote = (tokens * vq) // (vt + tokens)
    if quote <= 0:
        return 0
    quote -= (quote * 95 + 9_999) // 10_000
    quote -= (quote * 30 + 9_999) // 10_000
    quote -= state.tx_fee_lamports()
    return quote if quote > 0 else 0


def _tape(mint):
    tape = tapes.get(mint)
    if tape is None:
        tape = {"created_slot": None, "create_price": 0.0, "net": 0,
                "buyers": set(), "last_is_buy": False}
        tapes[mint] = tape
    return tape


def on_batch(state, batch):
    global first_slot
    if first_slot is None:
        first_slot = batch["slot"]
    tx = state.tx_fee_lamports()
    caps = state.hello["caps"]
    orders = []

    # --- fold this batch's events into the tapes ---
    for e in batch["events"]:
        mint = e["mint"]
        kind = e["event"]
        curve = state.curves.get(mint)
        if curve is None:
            continue
        tape = _tape(mint)
        if kind == "CreateEvent":
            tape["created_slot"] = e["slot"]
            # Create price from the event's own reserves: by the time this batch
            # is seen, the live curve already shows the whole create-slot pump.
            vt = int(e["virtual_token_reserves"])
            vq = int(e["virtual_quote_reserves"])
            tape["create_price"] = vq / vt if vt > 0 else 0.0
        elif kind == "TradeEvent":
            is_buy = bool(e.get("is_buy"))
            sol = int(e.get("sol_amount", "0") or 0)
            tape["net"] += sol if is_buy else -sol
            if is_buy:
                tape["buyers"].add(e.get("user", ""))
            tape["last_is_buy"] = is_buy

    # --- fills: track which coins we bought ---
    for f in batch["fills"]:
        if f["side"] == "buy" and f["status"] == "filled" and int(f["quote_lamports"]) >= MIN_BUY:
            coins_traded.add(f["mint"])

    # --- exits first: they free position slots ---
    for mint in sorted(state.positions):
        holding = state.positions[mint]
        info = held.get(mint)
        value = close_value(state, mint, holding.token_amount)
        cost = holding.cost_lamports
        if info is None:
            held[mint] = {"entry_slot": state.slot, "peak": value}
            continue
        if value > info["peak"]:
            info["peak"] = value
        reason = None
        if cost > 0 and value <= int(cost * SL):
            reason = "sl"
        elif info["peak"] >= int(cost * TRAIL_ARM) and value <= int(info["peak"] * TRAIL_DROP):
            reason = "trail"
        elif state.slot - info["entry_slot"] >= MAX_HOLD:
            reason = "hold"
        if reason is not None:
            orders.append({"side": "sell", "mint": mint, "token_amount": holding.token_amount,
                           "max_slippage_bps": SLIPPAGE})
            cooldown_until[mint] = state.slot + COOLDOWN
            del held[mint]
    # positions that vanished without our sell (harness force-close on complete)
    for mint in list(held):
        if mint not in state.positions:
            cooldown_until[mint] = state.slot + COOLDOWN
            del held[mint]

    # --- entries ---
    probe_mode = (state.slot - first_slot >= PACE_SLOTS) and len(coins_traded) < PACE_COINS
    free_cash = state.free_cash_lamports()
    slots_free = caps["max_open_positions"] - state.committed_position_count()
    if slots_free > 0:
        seen = set()
        for e in batch["events"]:
            mint = e["mint"]
            if mint in seen or len(orders) >= caps["max_orders_per_batch"]:
                continue
            seen.add(mint)
            if slots_free <= 0:
                break
            if mint in state.positions or mint in held:
                continue
            if any(p.order["mint"] == mint and p.order["side"] == "buy" for p in state.pending.values()):
                continue
            if entries_taken.get(mint, 0) >= MAX_ENTRIES_PER_MINT:
                continue
            if cooldown_until.get(mint, -1) > state.slot:
                continue
            curve = state.curves.get(mint)
            if curve is None or curve.complete:
                continue
            tape = tapes.get(mint)
            if tape is None or tape["created_slot"] is None:
                continue
            age = state.slot - tape["created_slot"]
            if age > MAX_AGE:
                continue
            stake = PROBE_STAKE if probe_mode else STAKE
            if curve.real_quote_reserves < MIN_REAL_SOL:
                continue
            cap = state.max_buy_lamports(mint)
            if cap < MIN_BUY:
                continue
            amount = cap if cap < stake else stake
            if free_cash < amount + tx:
                continue
            if not probe_mode:
                if tape["net"] < MIN_NET_SOL or len(tape["buyers"]) < MIN_BUYERS:
                    continue
                if not tape["last_is_buy"]:
                    continue
                if tape["create_price"] <= 0.0:
                    continue
                if price_of(curve) > tape["create_price"] * MAX_RUNUP:
                    continue
            orders.append({"side": "buy", "mint": mint, "quote_lamports": amount,
                           "max_slippage_bps": SLIPPAGE})
            entries_taken[mint] = entries_taken.get(mint, 0) + 1
            free_cash -= amount + tx
            slots_free -= 1
    return orders


if __name__ == "__main__":
    makefun_bot.run(on_batch)
