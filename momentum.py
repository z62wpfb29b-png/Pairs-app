"""Momentum tab: an S&P 500 trend rule and a winners ranking."""
import pandas as pd
import streamlit as st
import yfinance as yf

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
    st.subheader("S&P 500 trend rule")
    spy = closes(("SPY",), "20y")
    m = month_ends(spy.squeeze("columns").dropna())
    if len(m) < 30:
        st.warning("Couldn't download enough data. Try again later.")
    else:
        up = m.iloc[-1] > m.iloc[-13]
        st.metric("Current signal", "HOLD S&P 500" if up else "CASH",
                  f"{m.iloc[-1] / m.iloc[-13] - 1:.1%} over 12 months")
        st.caption(f"Based on month end {m.index[-1].date()}. Check once a month.")
        curves = trend_backtest(m)
        st.line_chart(curves)
        dd = (curves / curves.cummax().clip(lower=1) - 1).min()
        st.table(pd.DataFrame({"Total return": (curves.iloc[-1] - 1).map("{:.0%}".format),
                               "Worst fall (month ends)": dd.map("{:.0%}".format)}))
        st.caption("In US dollars, using the SPY fund. Ignores tax and interest on cash.")

    st.subheader("Winners ranking")
    text = st.text_area("US tickers, separated by commas", STOCKS)
    names = tuple(sorted({t.strip().upper() for t in text.split(",") if t.strip()}))
    if len(names) < 2:
        st.write("Enter at least two tickers.")
        return
    m = month_ends(closes(names, "2y").dropna(axis=1, how="all"))
    if len(m) < 13:
        st.warning("Not enough data.")
        return
    r = ranking(m)
    st.table(r.head(5).map("{:.1%}".format).rename("12-month return, skipping last month"))
    st.caption("A ranking of your list, not a buy recommendation. It has not been backtested.")
