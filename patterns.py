"""Patterns tab: match the last 5 days of SPY against the previous 10 years."""
import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf
import ui

DAYS, K, LOOKBACK, COST = 5, 30, 2520, 0.001   # cost = 0.1% per round trip

@st.cache_data(ttl=900, show_spinner="Reading S&P 500 history")
def history():
    start = (pd.Timestamp.today() - pd.DateOffset(years=15)).strftime("%Y-%m-%d")
    d = yf.download("SPY", start=start, auto_adjust=True, progress=False)
    if isinstance(d.columns, pd.MultiIndex):
        d.columns = d.columns.get_level_values(0)
    d = d[["Open", "High", "Low", "Close"]].dropna()
    now = pd.Timestamp.now(tz="America/New_York")
    if len(d) and d.index[-1].date() == now.date() and now.hour < 17:
        d = d.iloc[:-1]                       # never use an unfinished day
    return d

def prepare(d):
    """Shape of the 5 days ending on each date, plus market mood."""
    v = d.to_numpy(float)
    shapes = np.full((len(d), DAYS * 4), np.nan)
    for t in range(DAYS, len(d)):
        s = v[t - DAYS + 1:t + 1] / v[t - DAYS, 3] - 1
        shapes[t] = s.ravel() / max(s.std(), 1e-6)
    c = d["Close"]
    vol = c.pct_change().rolling(20).std()
    mood = pd.DataFrame({"up": c > c.rolling(200).mean(),
                         "wild": vol > vol.rolling(252).median()})
    return shapes, mood.to_numpy()

def match(d, shapes, mood, t, same_mood):
    """Closest earlier weeks to the one ending on day t. Uses nothing after t."""
    ends = np.arange(max(252, t - LOOKBACK), t)
    base = d["Close"].to_numpy()[ends + 1] / d["Open"].to_numpy()[ends + 1] - 1
    if same_mood:
        ends = ends[(mood[ends] == mood[t]).all(axis=1)]
    dist = np.linalg.norm(shapes[ends] - shapes[t], axis=1)
    picked = []
    for i in np.argsort(dist):
        if all(abs(ends[i] - p) >= DAYS for p in picked):
            picked.append(ends[i])
            if len(picked) == K:
                break
    return np.array(picked), base

def verdict(d, picked, base):
    if len(picked) < K:
        return "NO SIGNAL", np.array([])
    o, c = d["Open"].to_numpy()[picked + 1], d["Close"].to_numpy()[picked + 1]
    r = c / o - 1
    edge = r.mean() - base.mean()
    margin = 1.64 * r.std() / np.sqrt(K)
    if edge > margin and r.mean() > COST and (r > 0).mean() >= 0.6:
        return "BUY", r
    if -edge > margin and -r.mean() > COST and (r < 0).mean() >= 0.6:
        return "SHORT", r
    return "NO SIGNAL", r

@st.cache_data(show_spinner="Testing the method on past days")
def track_record(d, same_mood):
    shapes, mood = prepare(d)
    rows = []
    for t in range(max(504, len(d) - 756), len(d) - 1):
        call, _ = verdict(d, *match(d, shapes, mood, t, same_mood))
        side = {"BUY": 1, "SHORT": -1}.get(call, 0)
        move = d["Close"].iat[t + 1] / d["Open"].iat[t + 1] - 1
        rows.append((d.index[t + 1], side, side * move - abs(side) * COST,
                     d["Close"].iat[t + 1] / d["Close"].iat[t] - 1))
    return pd.DataFrame(rows, columns=["date", "side", "pnl", "hold"]).set_index("date")

def show():
    d = history()
    if len(d) < 800:
        st.warning("S&P 500 history couldn't be downloaded. Press Refresh prices later.")
        return
    same_mood = st.toggle("Only compare with similar market conditions", value=False)
    shapes, mood = prepare(d)
    t = len(d) - 1
    picked, base = match(d, shapes, mood, t, same_mood)
    call, r = verdict(d, picked, base)

    ui.lead(f"{call} at the next US open")
    ui.note(f"Uses completed days up to {d.index[-1]:%A %d %B %Y}. Close any position the same day.")
    ui.note(f"Market: {'above' if mood[t][0] else 'below'} its 200-day average, "
            f"volatility {'high' if mood[t][1] else 'low'}.")
    if not len(r):
        ui.note("Not enough similar weeks to judge.")
        return
    c1, c2, c3 = st.columns(3)
    c1.metric("Matches that rose", f"{(r > 0).sum()} of {K}")
    c2.metric("Average open to close", f"{r.mean():+.2%}")
    c3.metric("Any ordinary day", f"{base.mean():+.2%}")
    o = d["Open"].to_numpy()[picked + 1]
    up = (d["High"].to_numpy()[picked + 1] / o - 1).max()
    down = (d["Low"].to_numpy()[picked + 1] / o - 1).min()
    ui.note(f"Furthest moves from the open among matches: up {up:.2%}, down {down:.2%}. "
            "A short loses when the price rises.")

    price = st.number_input("Pre-market SPY price (optional)", min_value=0.0, value=0.0)
    if price:
        gap = price / d["Close"].iat[-1] - 1
        ui.note(f"Opening gap about {gap:+.2%}.")
        if abs(gap) > d["Close"].pct_change().tail(60).std():
            st.warning("Unusually large gap: the matches may not describe today.")

    def path(i):
        return (d["Close"].iloc[i - DAYS + 1:i + 2].to_numpy() / d["Close"].iat[i - DAYS] - 1) * 100
    now = (d["Close"].iloc[-DAYS:].to_numpy() / d["Close"].iat[t - DAYS] - 1) * 100
    avg = np.mean([path(i) for i in picked], axis=0)
    chart = pd.DataFrame({"This week": np.append(now, np.nan), "Average match": avg},
                         index=pd.bdate_range(end=d.index[-1] + pd.offsets.BDay(1), periods=DAYS + 1))
    ui.lead("This week against its closest matches")
    ui.lines(chart, "% change")

    ui.lead("Track record, about the last 3 years")
    rec = track_record(d, same_mood)
    trades = rec[rec["side"] != 0]
    a, b, c = st.columns(3)
    a.metric("Trades", len(trades))
    b.metric("Method, after costs", f"{(1 + rec['pnl']).prod() - 1:+.1%}")
    c.metric("Buy and hold", f"{(1 + rec['hold']).prod() - 1:+.1%}")
    if len(trades):
        ui.note(f"{(trades['pnl'] > 0).mean():.0%} of trades made money.")
    ui.lines(pd.DataFrame({"Method": (1 + rec["pnl"]).cumprod(),
                           "Buy and hold": (1 + rec["hold"]).cumprod()}), "Growth of 1 dollar")
    ui.note("Costs assumed at 0.1% per trade. Ignores exchange rates. Past results may not repeat.")
