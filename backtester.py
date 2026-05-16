from typing import Dict, List, Optional, Tuple

import pandas as pd

INITIAL_CAPITAL = 10_000.0
LEVERAGE = 2.5
COOLDOWN_HOURS = 48
MIN_CONFS = 7
BULL_LABEL = "Bull Run"
BEAR_LABEL = "Bear/Crash"


def run_backtest(
    df: pd.DataFrame,
    initial_capital: float = INITIAL_CAPITAL,
    leverage: float = LEVERAGE,
    cooldown_hours: int = COOLDOWN_HOURS,
    min_confs: int = MIN_CONFS,
) -> Tuple[List[Dict], pd.Series]:
    capital = initial_capital
    in_trade = False
    entry_price = 0.0
    entry_time: Optional[pd.Timestamp] = None
    last_exit: Optional[pd.Timestamp] = None

    trades: List[Dict] = []
    equity: List[float] = []

    for ts, row in df.iterrows():
        # Mark-to-market equity at bar close
        if in_trade:
            mtm_pct = (row["Close"] - entry_price) / entry_price * leverage
            equity.append(max(0.0, capital * (1 + mtm_pct)))
        else:
            equity.append(capital)

        # ── Exit: regime flips to Bear/Crash ─────────────────────────────────
        if in_trade and row["Regime_Label"] == BEAR_LABEL:
            pnl_pct = (row["Close"] - entry_price) / entry_price * leverage
            pnl_usd = capital * pnl_pct
            capital = max(0.0, capital + pnl_usd)
            trades.append(
                {
                    "Entry Time":  entry_time,
                    "Exit Time":   ts,
                    "Entry Price": round(entry_price, 2),
                    "Exit Price":  round(float(row["Close"]), 2),
                    "PnL ($)":     round(pnl_usd, 2),
                    "PnL (%)":     round(pnl_pct * 100, 2),
                    "Win":         pnl_usd > 0,
                    "Exit Reason": "Regime → Bear/Crash",
                }
            )
            in_trade = False
            last_exit = ts

        # ── Entry: Bull Run + ≥7/8 confirmations + cooldown clear ────────────
        elif not in_trade and capital > 0:
            cooldown_ok = last_exit is None or (
                ts - last_exit
            ).total_seconds() / 3600 >= cooldown_hours
            if (
                cooldown_ok
                and row["Regime_Label"] == BULL_LABEL
                and int(row["Confirmations"]) >= min_confs
            ):
                in_trade = True
                entry_price = float(row["Close"])
                entry_time = ts

    # Force-close any open position at end of data
    if in_trade:
        last_price = float(df["Close"].iloc[-1])
        pnl_pct = (last_price - entry_price) / entry_price * leverage
        pnl_usd = capital * pnl_pct
        capital = max(0.0, capital + pnl_usd)
        trades.append(
            {
                "Entry Time":  entry_time,
                "Exit Time":   df.index[-1],
                "Entry Price": round(entry_price, 2),
                "Exit Price":  round(last_price, 2),
                "PnL ($)":     round(pnl_usd, 2),
                "PnL (%)":     round(pnl_pct * 100, 2),
                "Win":         pnl_usd > 0,
                "Exit Reason": "End of Data",
            }
        )

    return trades, pd.Series(equity, index=df.index, name="Equity")


def compute_metrics(
    trades: List[Dict],
    equity: pd.Series,
    df: pd.DataFrame,
    initial_capital: float = INITIAL_CAPITAL,
) -> Dict:
    final_equity = float(equity.iloc[-1])
    total_return = (final_equity - initial_capital) / initial_capital * 100
    bh_return = (
        (df["Close"].iloc[-1] - df["Close"].iloc[0]) / df["Close"].iloc[0] * 100
    )
    alpha = total_return - bh_return

    win_rate = (
        sum(1 for t in trades if t["Win"]) / len(trades) * 100 if trades else 0.0
    )

    rolling_max = equity.cummax()
    max_dd = float(((equity - rolling_max) / (rolling_max + 1e-9) * 100).min())

    return {
        "Total Return (%)":      round(total_return, 2),
        "Buy & Hold Return (%)": round(bh_return, 2),
        "Alpha (%)":             round(alpha, 2),
        "Win Rate (%)":          round(win_rate, 1),
        "Max Drawdown (%)":      round(max_dd, 2),
        "Total Trades":          len(trades),
    }
