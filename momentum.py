"""Momentum tab: an S&P 500 trend rule and a winners ranking."""
import pandas as pd
import streamlit as st
import yfinance as yf
import ui

STOCKS = "AAPL, MSFT, NVDA, AMZN, JPM, XOM, JNJ, PG, KO, WMT, CAT, DIS, NKE, PFE, INTC"
COST = 0.0015  # per switch in or out

def month_ends(prices, today=None):
    """Completed months only."""
    today = today or pd.Timestamp.today().normalize()
    m = prices.resample("ME").last()
    return m[m.index < today]

def trend_backtest(m):
    """Hold next month if the last 12 months were up, otherwise cash at 0%."""
    signal = (m.pct_change(12) > 0).astype(float)
    held = signal.shift(1).iloc[13:]
    trades = held.diff().abs().fillna(held)
    ret = m.pct_change().iloc[13:]
    return pd.DataFrame({"Trend rule": (1 + held * ret - trades * COST).cumprod(),
                         "Buy and hold": (1 + ret).cumprod()})

def ranking(m):
    """Return over 12 months, skipping the latest month."""
    return (m.iloc[-2] / m.iloc[-13] - 1).dropna().sort_values(ascending=False)

@st.cache_data(ttl=3600, show_spinner="Downloading prices...")
def closes(tickers, period):
    return yf.download(list(tickers), period=period, auto_adjust=True, progress=False)["Close"]

def show():
    m = month_ends(closes(("SPY",), "20y").squeeze("columns").dropna())
    if len(m) < 30:
        st.warning("S&P 500 data couldn't be downloaded. Press Refresh prices later.")
    else:
        up = m.iloc[-1] > m.iloc[-13]
        ui.lead("Trend rule: hold the S&P 500" if up else "Trend rule: stay in cash")
        ui.note(f"{m.iloc[-1] / m.iloc[-13] - 1:+.1%} over the 12 months to {m.index[-1]:%d %B %Y}. "
                "Check once a month.")
        curves = trend_backtest(m)
        ui.lines(curves, "Growth of 1 dollar")
        fall = (curves / curves.cummax().clip(lower=1) - 1).min()
        for col, name in zip(st.columns(2), curves):
            col.metric(name, f"{curves[name].iloc[-1] - 1:.0%}")
            col.caption(f"Worst month-end fall {fall[name]:.0%}")
        ui.note("In US dollars using the SPY fund. Ignores tax and interest on cash.")

    ui.lead("Recent winners")
    with st.expander("Edit the share list"):
        text = st.text_area("US tickers, separated by commas", STOCKS)
    names = tuple(sorted({t.strip().upper() for t in text.split(",") if t.strip()}))
    if len(names) < 2:
        ui.note("Enter at least two tickers.")
        return
    m = month_ends(closes(names, "2y").dropna(axis=1, how="all"))
    if len(m) < 13:
        st.warning("Not enough price data for this list.")
        return
    top = ranking(m).head(5)
    ui.rows([(n, "", "", f"{v:+.1%}", ui.GREEN if v > 0 else ui.RED) for n, v in top.items()])
    ui.note("12-month return, skipping the latest month. Not backtested or a buy recommendation.")
