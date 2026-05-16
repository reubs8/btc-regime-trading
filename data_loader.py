import datetime

import numpy as np
import pandas as pd
import yfinance as yf


def load_btc_data(days: int = 730, interval: str = "1h") -> pd.DataFrame:
    end = datetime.datetime.now()
    start = end - datetime.timedelta(days=days)
    df = yf.Ticker("BTC-USD").history(start=start, end=end, interval=interval)
    df.index = pd.to_datetime(df.index)
    if df.index.tz is not None:
        df.index = df.index.tz_localize(None)
    df = df[["Open", "High", "Low", "Close", "Volume"]].copy()
    df.dropna(inplace=True)
    return df


def _ema(s: pd.Series, span: int) -> pd.Series:
    return s.ewm(span=span, adjust=False).mean()


def calculate_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    c, h, l, v = df["Close"], df["High"], df["Low"], df["Volume"]

    # ── HMM features ─────────────────────────────────────────────────────────
    df["Returns"] = c.pct_change()
    df["Range"] = (h - l) / c
    # Zero-volume bars produce inf in pct_change; replace with NaN before rolling
    v_clean = v.replace(0, np.nan).ffill().bfill()
    vol_pct = v_clean.pct_change().replace([np.inf, -np.inf], np.nan)
    df["Volume_Volatility"] = vol_pct.rolling(24, min_periods=12).std()

    # ── RSI-14 ────────────────────────────────────────────────────────────────
    delta = c.diff()
    avg_gain = delta.clip(lower=0).ewm(com=13, adjust=False).mean()
    avg_loss = (-delta.clip(upper=0)).ewm(com=13, adjust=False).mean()
    df["RSI"] = 100 - 100 / (1 + avg_gain / (avg_loss + 1e-9))

    # ── Momentum: 10-bar return % ─────────────────────────────────────────────
    df["Momentum"] = c.pct_change(10) * 100

    # ── Volatility: 24-bar rolling, annualised % ──────────────────────────────
    df["Volatility"] = c.pct_change().rolling(24).std() * np.sqrt(8760) * 100

    # ── Volume SMA-20 ─────────────────────────────────────────────────────────
    df["Volume_SMA20"] = v.rolling(20).mean()

    # ── ADX-14 ────────────────────────────────────────────────────────────────
    tr = pd.concat(
        [h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1
    ).max(axis=1)
    pdm_raw = h.diff().clip(lower=0)
    ndm_raw = (-l.diff()).clip(lower=0)
    pdm = pdm_raw.where(pdm_raw >= ndm_raw, 0.0)
    ndm = ndm_raw.where(ndm_raw > pdm_raw, 0.0)
    atr = tr.ewm(com=13, adjust=False).mean()
    pdi = 100 * pdm.ewm(com=13, adjust=False).mean() / (atr + 1e-9)
    ndi = 100 * ndm.ewm(com=13, adjust=False).mean() / (atr + 1e-9)
    dx = 100 * (pdi - ndi).abs() / (pdi + ndi + 1e-9)
    df["ADX"] = dx.ewm(com=13, adjust=False).mean()

    # ── EMA-200 ───────────────────────────────────────────────────────────────
    df["EMA_200"] = _ema(c, 200)

    # ── MACD 12/26/9 ─────────────────────────────────────────────────────────
    df["MACD"] = _ema(c, 12) - _ema(c, 26)
    df["MACD_Signal"] = _ema(df["MACD"], 9)

    # ── Stochastic %K-14 ─────────────────────────────────────────────────────
    df["Stoch_K"] = 100 * (c - l.rolling(14).min()) / (
        h.rolling(14).max() - l.rolling(14).min() + 1e-9
    )

    df.dropna(inplace=True)
    return df


def get_confirmations(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    conds = {
        "c1_rsi":      df["RSI"] < 90,
        "c2_momentum": df["Momentum"] > 1.0,
        "c3_vol":      df["Volatility"] < 6.0,
        "c4_volume":   df["Volume"] > df["Volume_SMA20"],
        "c5_adx":      df["ADX"] > 25,
        "c6_ema200":   df["Close"] > df["EMA_200"],
        "c7_macd":     df["MACD"] > df["MACD_Signal"],
        "c8_stoch":    df["Stoch_K"] < 80,
    }
    df["Confirmations"] = pd.DataFrame(conds).sum(axis=1).astype(int)
    return df
