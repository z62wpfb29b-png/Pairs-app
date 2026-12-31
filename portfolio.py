"""Portfolio tab: monthly momentum, buy only, with shorts tracked for information."""
import pandas as pd
import streamlit as st
import ui
from momentum import closes, month_ends

SECTORS = {
 "Technology": "AAPL MSFT NVDA ORCL CSCO INTC IBM TXN QCOM AMD",
 "Communication": "GOOGL NFLX DIS CMCSA VZ T",
 "Consumer": "AMZN HD MCD NKE SBUX LOW TGT",
 "Staples": "PG KO PEP WMT COST MDLZ CL",
 "Health": "JNJ PFE MRK UNH ABT LLY BMY AMGN",
 "Financial": "JPM BAC WFC GS MS AXP BLK C",
 "Industrial": "CAT BA HON UPS DE GE MMM LMT",
 "Energy, materials, utilities": "XOM CVX COP SLB LIN FCX NEE DUK SO"}
SECTOR = {t: s for s, names in SECTORS.items() for t in names.split()}
TOP, KEEP, PER_SECTOR, COST = 10, 20, 3, 0.0015

def choose(rank, held):
    """Keep holdings still in the top 20, then fill up to 10, max 3 per sector."""
    order = list(rank.index)
    picks = []
    for t in [h for h in order[:KEEP] if h in held] + order:
        if t not in picks and sum(SECTOR[p] == SECTOR[t] for p in picks) < PER_SECTOR:
            picks.append(t)
        if len(picks) == TOP:
            break
    return picks

def backtest(m, spy, protect):
    """Decide at each month end using only earlier prices, earn the following month."""
    held, weights, rows, history = [], pd.Series(dtype=float), [], []
    for i in range(12, len(m)):
        rank = (m.iloc[i-1] / m.iloc[i-12] - 1)[m.iloc[i].notna()].dropna()
        rank = rank.sort_values(ascending=False)
        cash = protect and spy.iloc[i] <= spy.iloc[i-12]
        previous, held = held, [] if cash else choose(rank, held)
        history.append((m.index[i], previous, held, rank))
        if i == len(m) - 1:
            break
        new = pd.Series(1 / TOP, index=held, dtype=float)
        traded = new.sub(weights, fill_value=0).abs().sum()
        ret = (m.iloc[i+1] / m.iloc[i] - 1).fillna(0)
        gain = (new * ret[new.index]).sum()
        rows.append((m.index[i+1], gain - traded * COST, spy.iloc[i+1] / spy.iloc[i] - 1,
                     ret[rank.index].mean(), ret[rank.index[-TOP:]].mean()))
        weights = new * (1 + ret[new.index]) / (1 + gain)
    cols = ["date", "Method", "S&P 500", "All shares equally", "Bottom 10 (short watch)"]
    return pd.DataFrame(rows, columns=cols).set_index("date"), history

def summary(r):
    curve = (1 + r).cumprod()
    fall = (curve / curve.cummax().clip(lower=1) - 1).min()
    return pd.DataFrame({"Per year": (curve.iloc[-1] ** (12 / len(r)) - 1).map("{:.1%}".format),
                         "Worst fall": fall.map("{:.0%}".format)})

def show():
    prices = closes(tuple(sorted(SECTOR)) + ("SPY",), "15y").dropna(how="all")
    m = month_ends(prices)
    if "SPY" not in m or len(m) < 72:
        st.warning("Not enough price data. Press Refresh prices later.")
        return
    spy = m.pop("SPY")
    m = m.dropna(axis=1, how="all")
    protect = st.toggle("Move to cash when the S&P 500 is down over 12 months", value=True)
    r, history = backtest(m, spy, protect)
    date, previous, held, rank = history[-1]

    ui.lead(f"Monthly list, from the {date:%d %B %Y} month end")
    if not held:
        ui.rows([("Cash", "Trend is down", "", "Sell holdings", ui.RED)])
    items = [(t, SECTOR[t], "", "Hold" if t in previous else "Buy",
              ui.BLUE if t in previous else ui.GREEN) for t in held]
    items += [(t, SECTOR[t], "", "Sell", ui.RED) for t in previous if t not in held]
    if items:
        ui.rows(items)
    ui.note("10% of the pot in each. Buy and Sell are changes from last month's list.")
    with st.expander("Short watch list: paper only"):
        ui.note("Weakest 10 by momentum: " + ", ".join(rank.index[-TOP:]))

    ui.lead("Test against doing something simpler")
    main = r.drop(columns="Bottom 10 (short watch)")
    ui.lines_many((1 + main).cumprod())
    st.caption("Whole period")
    st.table(summary(r))
    st.caption("Last 3 years only")
    st.table(summary(r.tail(36)))
    ui.note("The share list is made of companies that are large today, which flatters results. "
            "Compare Method with All shares equally. A falling Bottom 10 would have helped a short. "
            "Includes 0.15% trading costs for Method, not borrowing, tax or exchange rates.")
