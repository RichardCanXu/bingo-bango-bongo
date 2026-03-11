"""
BTC Momentum Backtest — Interactive Runner
============================================
Reads Bitstamp BTC/USD daily CSV data and runs a momentum
strategy over any date range you choose.

Usage:
  python btc_backtest_runner.py                          (interactive prompts)
  python btc_backtest_runner.py 2020-01-01 2024-12-31 10000   (CLI args)

The CSV should be the CryptoDataDownload Bitstamp format with columns:
  unix, date, symbol, open, high, low, close, Volume BTC, Volume USD
"""

import csv
import math
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path


# ──────────────────────────────────────────────
# 1. CSV LOADER
# ──────────────────────────────────────────────

@dataclass
class Bar:
    date: str            # YYYY-MM-DD
    open: float
    high: float
    low: float
    close: float
    volume: float


def load_csv(path: str) -> list[Bar]:
    """Load the Bitstamp CryptoDataDownload CSV into sorted Bar list."""
    bars: list[Bar] = []
    with open(path, newline="") as f:
        reader = csv.reader(f)
        for i, row in enumerate(reader):
            # Skip metadata header and column header
            if i < 2:
                continue
            if len(row) < 8:
                continue
            try:
                date_str = row[1].strip().split(" ")[0]  # "2024-01-15 00:00:00" → "2024-01-15"
                bars.append(Bar(
                    date=date_str,
                    open=float(row[3]),
                    high=float(row[4]),
                    low=float(row[5]),
                    close=float(row[6]),
                    volume=float(row[7]),
                ))
            except (ValueError, IndexError):
                continue
    bars.sort(key=lambda b: b.date)
    return bars


def filter_bars(bars: list[Bar], start: str, end: str) -> list[Bar]:
    """Return bars within [start, end] inclusive."""
    return [b for b in bars if start <= b.date <= end]


# ──────────────────────────────────────────────
# 2. INDICATORS
# ──────────────────────────────────────────────

def ema(prices: list[float], period: int) -> list[float | None]:
    out: list[float | None] = [None] * len(prices)
    if len(prices) < period:
        return out
    k = 2 / (period + 1)
    out[period - 1] = sum(prices[:period]) / period
    for i in range(period, len(prices)):
        out[i] = prices[i] * k + out[i - 1] * (1 - k)
    return out


def rsi(prices: list[float], period: int = 14) -> list[float | None]:
    out: list[float | None] = [None] * len(prices)
    if len(prices) < period + 1:
        return out
    gains, losses = [], []
    for i in range(1, period + 1):
        d = prices[i] - prices[i - 1]
        gains.append(max(d, 0)); losses.append(max(-d, 0))
    ag = sum(gains) / period
    al = sum(losses) / period
    out[period] = 100.0 if al == 0 else 100 - 100 / (1 + ag / al)
    for i in range(period + 1, len(prices)):
        d = prices[i] - prices[i - 1]
        ag = (ag * (period - 1) + max(d, 0)) / period
        al = (al * (period - 1) + max(-d, 0)) / period
        out[i] = 100.0 if al == 0 else 100 - 100 / (1 + ag / al)
    return out


def macd_histogram(prices: list[float], fast=12, slow=26, signal=9) -> list[float | None]:
    ef = ema(prices, fast)
    es = ema(prices, slow)
    n = len(prices)
    ml: list[float | None] = [None] * n
    for i in range(n):
        if ef[i] is not None and es[i] is not None:
            ml[i] = ef[i] - es[i]
    vals = [v for v in ml if v is not None]
    sig = ema(vals, signal) if len(vals) >= signal else [None] * len(vals)
    hist: list[float | None] = [None] * n
    j = 0
    for i in range(n):
        if ml[i] is not None:
            if j < len(sig) and sig[j] is not None:
                hist[i] = ml[i] - sig[j]
            j += 1
    return hist


# ──────────────────────────────────────────────
# 3. STRATEGY CONFIG
# ──────────────────────────────────────────────

@dataclass
class Config:
    fast_ema: int = 12
    slow_ema: int = 26
    rsi_period: int = 14
    rsi_ob: float = 70.0
    rsi_os: float = 30.0
    stop_loss_pct: float = 0.03
    take_profit_pct: float = 0.08
    position_size_pct: float = 0.95   # invest 95% of equity per trade
    fee_pct: float = 0.001            # 0.1% per side


# ──────────────────────────────────────────────
# 4. BACKTEST ENGINE
# ──────────────────────────────────────────────

@dataclass
class Trade:
    entry_date: str
    entry_price: float
    exit_date: str = ""
    exit_price: float = 0.0
    pnl_pct: float = 0.0
    pnl_usd: float = 0.0
    exit_reason: str = ""


@dataclass
class Result:
    start_date: str
    end_date: str
    initial_capital: float
    final_capital: float
    strategy_return_pct: float
    buy_hold_return_pct: float
    strategy_pnl_usd: float
    buy_hold_pnl_usd: float
    num_trades: int
    wins: int
    losses: int
    win_rate_pct: float
    avg_win_pct: float
    avg_loss_pct: float
    best_trade_pct: float
    worst_trade_pct: float
    max_drawdown_pct: float
    sharpe_ratio: float
    profit_factor: float
    trades: list[Trade] = field(default_factory=list)
    equity_curve: list[tuple[str, float]] = field(default_factory=list)


def run_backtest(bars: list[Bar], cfg: Config, capital: float) -> Result:
    dates = [b.date for b in bars]
    closes = [b.close for b in bars]

    # Compute indicators
    ema_f = ema(closes, cfg.fast_ema)
    ema_s = ema(closes, cfg.slow_ema)
    rsi_v = rsi(closes, cfg.rsi_period)
    macd_h = macd_histogram(closes)

    # Score each bar
    scores = []
    for i in range(len(closes)):
        s = 0
        if ema_f[i] is not None and ema_s[i] is not None:
            s += 1 if ema_f[i] > ema_s[i] else -1
        if rsi_v[i] is not None:
            if rsi_v[i] < cfg.rsi_os:
                s += 1
            elif rsi_v[i] > cfg.rsi_ob:
                s -= 1
        if macd_h[i] is not None:
            s += 1 if macd_h[i] > 0 else -1
        scores.append(s)

    # Simulate
    cash = capital
    position = 0.0
    entry_price = 0.0
    entry_date = ""
    high_water = 0.0
    trades: list[Trade] = []
    equity_curve: list[tuple[str, float]] = []
    daily_returns: list[float] = []

    for i in range(len(closes)):
        price = closes[i]
        equity = cash + position * price
        if equity_curve:
            daily_returns.append((equity - equity_curve[-1][1]) / equity_curve[-1][1])
        equity_curve.append((dates[i], equity))

        # --- If holding, check exits ---
        if position > 0:
            high_water = max(high_water, price)
            trail_stop = high_water * (1 - cfg.stop_loss_pct)
            tp_target = entry_price * (1 + cfg.take_profit_pct)

            reason = ""
            if price <= trail_stop:
                reason = "TRAILING_STOP"
            elif price >= tp_target:
                reason = "TAKE_PROFIT"
            elif scores[i] <= -2:
                reason = "SIGNAL_SELL"

            if reason:
                proceeds = position * price * (1 - cfg.fee_pct)
                pnl_pct = (price - entry_price) / entry_price
                invested = position * entry_price
                pnl_usd = proceeds - invested
                trades.append(Trade(entry_date, entry_price, dates[i],
                                    price, pnl_pct, round(pnl_usd, 2), reason))
                cash += proceeds
                position = 0.0

        # --- If flat, check entry ---
        elif scores[i] >= 2 and position == 0:
            invest = cash * cfg.position_size_pct
            position = (invest * (1 - cfg.fee_pct)) / price
            cash -= invest
            entry_price = price
            entry_date = dates[i]
            high_water = price

    # Close open position at end
    if position > 0:
        price = closes[-1]
        proceeds = position * price * (1 - cfg.fee_pct)
        pnl_pct = (price - entry_price) / entry_price
        invested = position * entry_price
        pnl_usd = proceeds - invested
        trades.append(Trade(entry_date, entry_price, dates[-1],
                            price, pnl_pct, round(pnl_usd, 2), "END_OF_PERIOD"))
        cash += proceeds
        position = 0.0

    final = cash
    strat_ret = (final - capital) / capital * 100
    strat_pnl = final - capital
    bh_ret = (closes[-1] - closes[0]) / closes[0] * 100
    bh_pnl = capital * (closes[-1] - closes[0]) / closes[0]

    wins = [t for t in trades if t.pnl_pct > 0]
    losses_list = [t for t in trades if t.pnl_pct <= 0]
    wr = len(wins) / len(trades) * 100 if trades else 0
    aw = sum(t.pnl_pct for t in wins) / len(wins) * 100 if wins else 0
    al = sum(t.pnl_pct for t in losses_list) / len(losses_list) * 100 if losses_list else 0
    best = max((t.pnl_pct for t in trades), default=0) * 100
    worst = min((t.pnl_pct for t in trades), default=0) * 100

    gp = sum(t.pnl_pct for t in wins)
    gl = abs(sum(t.pnl_pct for t in losses_list))
    pf = gp / gl if gl > 0 else float('inf')

    peak = equity_curve[0][1]
    max_dd = 0.0
    for _, eq in equity_curve:
        peak = max(peak, eq)
        max_dd = max(max_dd, (peak - eq) / peak)

    if len(daily_returns) > 1:
        mr = sum(daily_returns) / len(daily_returns)
        vr = sum((r - mr) ** 2 for r in daily_returns) / (len(daily_returns) - 1)
        sr = (mr / math.sqrt(vr)) * math.sqrt(365) if vr > 0 else 0
    else:
        sr = 0

    return Result(
        start_date=dates[0], end_date=dates[-1],
        initial_capital=capital, final_capital=round(final, 2),
        strategy_return_pct=round(strat_ret, 2),
        buy_hold_return_pct=round(bh_ret, 2),
        strategy_pnl_usd=round(strat_pnl, 2),
        buy_hold_pnl_usd=round(bh_pnl, 2),
        num_trades=len(trades), wins=len(wins), losses=len(losses_list),
        win_rate_pct=round(wr, 1),
        avg_win_pct=round(aw, 2), avg_loss_pct=round(al, 2),
        best_trade_pct=round(best, 2), worst_trade_pct=round(worst, 2),
        max_drawdown_pct=round(max_dd * 100, 2),
        sharpe_ratio=round(sr, 2), profit_factor=round(pf, 2),
        trades=trades, equity_curve=equity_curve,
    )


# ──────────────────────────────────────────────
# 5. REPORT PRINTER
# ──────────────────────────────────────────────

def print_report(r: Result):
    g = r.strategy_pnl_usd
    label = "GAINED" if g >= 0 else "LOST"
    color = "\033[92m" if g >= 0 else "\033[91m"
    reset = "\033[0m"

    print(f"""
{'='*60}
  BTC MOMENTUM STRATEGY — RESULTS
{'='*60}

  Period           : {r.start_date}  →  {r.end_date}
  Starting capital : ${r.initial_capital:>14,.2f}

  ┌─────────────────────────────────────────────────┐
  │                                                 │
  │  You {label}  {color}${abs(g):>12,.2f}{reset}  ({r.strategy_return_pct:+.2f}%)
  │                                                 │
  │  Final portfolio value: ${r.final_capital:>12,.2f}          │
  │                                                 │
  └─────────────────────────────────────────────────┘

  vs. Buy & Hold   : {r.buy_hold_return_pct:+.2f}%  (${r.buy_hold_pnl_usd:>+13,.2f})

  ── Trade Stats ──────────────────────────────────
  Total trades     : {r.num_trades}
  Wins / Losses    : {r.wins}W / {r.losses}L
  Win rate         : {r.win_rate_pct:.1f}%
  Avg winner       : {r.avg_win_pct:+.2f}%
  Avg loser        : {r.avg_loss_pct:+.2f}%
  Best trade       : {r.best_trade_pct:+.2f}%
  Worst trade      : {r.worst_trade_pct:+.2f}%

  ── Risk Metrics ─────────────────────────────────
  Max drawdown     : {r.max_drawdown_pct:.2f}%
  Sharpe ratio     : {r.sharpe_ratio:.2f}
  Profit factor    : {r.profit_factor:.2f}
{'='*60}""")

    if r.trades:
        print(f"\n  FULL TRADE LOG ({r.num_trades} trades)")
        print("  " + "─" * 86)
        print(f"  {'#':>3}  {'Entry Date':<12} {'Entry $':>10} {'Exit Date':<12} "
              f"{'Exit $':>10} {'P&L %':>8} {'P&L $':>10} {'Reason'}")
        print("  " + "─" * 86)
        for i, t in enumerate(r.trades, 1):
            c = "\033[92m" if t.pnl_pct >= 0 else "\033[91m"
            print(f"  {i:>3}  {t.entry_date:<12} {t.entry_price:>10,.2f} "
                  f"{t.exit_date:<12} {t.exit_price:>10,.2f} "
                  f"{c}{t.pnl_pct:>+7.2%}{reset} {c}{t.pnl_usd:>+10,.2f}{reset} "
                  f"{t.exit_reason}")
    print()


# ──────────────────────────────────────────────
# 6. INTERACTIVE ENTRY POINT
# ──────────────────────────────────────────────

CSV_PATH = "Bitstamp_BTCUSD_d.csv"


def get_input(bars: list[Bar]) -> tuple[str, str, float]:
    """Get parameters from CLI args or interactive prompts."""
    min_date = bars[0].date
    max_date = bars[-1].date

    if len(sys.argv) == 4:
        return sys.argv[1], sys.argv[2], float(sys.argv[3])

    print(f"\n  Available data range: {min_date} → {max_date}\n")

    while True:
        s = input(f"  Start date (YYYY-MM-DD) [{min_date}]: ").strip() or min_date
        if any(b.date >= s for b in bars):
            break
        print(f"  ⚠ No data on or after {s}. Try again.")

    while True:
        e = input(f"  End date   (YYYY-MM-DD) [{max_date}]: ").strip() or max_date
        if e > s and any(b.date <= e for b in bars):
            break
        print(f"  ⚠ End date must be after {s} and within data range.")

    while True:
        try:
            c = float(input("  Starting investment ($) [10000]: ").strip() or "10000")
            if c > 0:
                break
        except ValueError:
            pass
        print("  ⚠ Enter a positive number.")

    return s, e, c


def main():
    # Locate CSV
    path = Path(CSV_PATH)
    if not path.exists():
        # Try common upload locations
        for alt in [Path("/mnt/user-data/uploads/Bitstamp_BTCUSD_d.csv"),
                    Path("data/Bitstamp_BTCUSD_d.csv")]:
            if alt.exists():
                path = alt
                break
    if not path.exists():
        sys.exit(f"[ERROR] Cannot find {CSV_PATH}. Place it in the same directory.")

    print(f"\n  Loading data from {path} …")
    all_bars = load_csv(str(path))
    print(f"  Loaded {len(all_bars)} daily candles "
          f"({all_bars[0].date} → {all_bars[-1].date})")

    start, end, capital = get_input(all_bars)

    # We need ~30 bars of look-back before the start date for indicators to warm up.
    # So we load from 40 bars earlier, run the backtest, but only count trades
    # from the actual start date onward.
    warmup_idx = max(0, next((i for i, b in enumerate(all_bars) if b.date >= start), 0) - 40)
    subset = [b for b in all_bars[warmup_idx:] if b.date <= end]

    if len(subset) < 30:
        sys.exit(f"[ERROR] Not enough data between {start} and {end} (need ≥30 bars).")

    print(f"\n  Running momentum strategy: {start} → {end}, ${capital:,.2f} …")

    # Run with a small warmup window included
    cfg = Config()
    result = run_backtest(subset, cfg, capital)

    # Adjust reported dates to user's requested window
    result.start_date = start
    result.end_date = end

    print_report(result)

    # Also save equity curve to CSV
    eq_path = "equity_curve.csv"
    with open(eq_path, "w") as f:
        f.write("date,equity\n")
        for d, eq in result.equity_curve:
            f.write(f"{d},{eq:.2f}\n")
    print(f"  Equity curve saved → {eq_path}\n")


if __name__ == "__main__":
    main()
