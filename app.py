"""Pairwise: pairs and momentum dashboard."""
import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf
import pairs_scanner as ps
import momentum
import patterns
import portfolio
import ui

st.set_page_config(page_title="Pairwise", layout="centered")
ui.style()
COLS = ["date","a","b","side","size","price_a","price_b","beta","window","max_days",
        "status","exit_date","profit"]

@st.cache_data(ttl=3600, show_spinner="Updating prices")
def get_prices(tickers):
    return yf.download(list(tickers), period="5y", auto_adjust=True, progress=False)["Close"]

def scan(pairs):
    prices = get_prices(tuple(sorted({t for p in pairs for t in p})))
    res, skipped = [], []
    for a, b in pairs:
        try:
            x = ps.analyse(prices, a, b)
        except Exception:
            x = None
        if x:
            res.append(x)
        else:
            skipped.append(f"{a}/{b}")
    if res:
        for x, q in zip(res, ps.fdr([x["p"] for x in res])):
            x["q"] = q
            x["risk"] = ps.risk_score(x)
            x["advice"] = ps.advice(x)
            x["size"] = ps.size(x) if x["advice"].startswith("PAPER") else 0
    return prices, res, skipped

def is_signal(x):
    return x["advice"].startswith("PAPER")

def label(x):
    if is_signal(x):
        return x["advice"].replace("PAPER: ", "").capitalize(), ui.GREEN
    if x["advice"] == "WAIT":
        return "Watching", ui.BLUE
    return "Not eligible", ui.GREY

if "log" not in st.session_state:
    st.session_state.log = pd.DataFrame(columns=COLS)
    st.session_state.extra = ""

head, button = st.columns([4, 1])
head.markdown("<div class='brand'>Pairwise</div>", unsafe_allow_html=True)
if button.button("Refresh prices", use_container_width=True):
    st.cache_data.clear()

pairs = list(ps.PAIRS)
for item in st.session_state.extra.upper().split():
    parts = tuple(item.split("/"))
    if len(parts) == 2 and all(parts) and parts not in pairs:
        pairs.append(parts)

prices, res, skipped = scan(pairs)
if res:
    head.markdown(f"<div class='sub'>Closing prices to {prices.index[-1]:%d %B %Y}</div>",
                  unsafe_allow_html=True)
log = st.session_state.log
t_sig, t_pos, t_hist, t_mom, t_pat, t_port, t_set = st.tabs(
    ["Signals", "Positions", "History", "Momentum", "Patterns", "Portfolio", "Settings"])

with t_sig:
    if not res:
        st.error("Prices couldn't be downloaded. Press Refresh prices in a few minutes.")
    else:
        n = sum(map(is_signal, res))
        ui.lead(f"{n} pair{'s' * (n != 1)} with a signal" if n else "No signals today")
        order = sorted(res, key=lambda x: (not is_signal(x), x["risk"]))
        ui.rows([(x["pair"], f"Risk {x['risk']} of 100", ui.gauge(x["z_now"]), *label(x))
                 for x in order])
        ui.note("Dot: how stretched the price gap is. Blue ends: entry zones.")
        pick = st.selectbox("Look closer at a pair", [x["pair"] for x in order])
        x = next(x for x in order if x["pair"] == pick)
        ui.lines(pd.DataFrame({"z-score": x["z"]}).tail(250), "z-score", (-ps.ENTRY, 0, ps.ENTRY))
        c1, c2, c3 = st.columns(3)
        c1.metric("z-score", f"{x['z_now']:.2f}")
        c2.metric("Cointegration q", f"{x['q']:.2f}", help="Below 0.10 passes")
        half = f"{x['half_life']:.0f} days" if np.isfinite(x["half_life"]) else "None"
        c3.metric("Half-life", half, help="Under 40 days passes")
        if is_signal(x):
            with st.form("open"):
                st.write(f"Track this position, size £{x['size']}")
                day = st.date_input("Price date")
                a, b = x["a"], x["b"]
                pa = st.number_input(f"{a} price", value=float(prices[a].dropna().iloc[-1]))
                pb = st.number_input(f"{b} price", value=float(prices[b].dropna().iloc[-1]))
                if st.form_submit_button("Add position", type="primary"):
                    hl = x["half_life"]
                    log.loc[len(log)] = [str(day), a, b, 1 if x["z_now"] < 0 else -1, x["size"],
                        pa, pb, x["beta"], int(np.clip(3*hl, 20, 120)),
                        int(np.clip(3*hl, 5, 60)), "open", "", 0.0]
                    st.success("Position added. Download your history to keep it.")
    if skipped:
        ui.note("Not analysed: " + ", ".join(skipped))

with t_pos:
    opened = log[log["status"] == "open"]
    if opened.empty:
        ui.lead("No open positions")
        ui.note("When a pair has a signal, you can add it from the Signals tab.")
    for i, t in opened.iterrows():
        a, b, side = t["a"], t["b"], int(t["side"])
        ui.lead(f"Long {a if side == 1 else b}, short {b if side == 1 else a}")
        if a not in prices or b not in prices:
            st.warning(f"Add {a}/{b} in Settings to check this position.")
            continue
        d = prices[[a, b]].dropna()
        spread = np.log(d[a]) - float(t["beta"]) * np.log(d[b])
        roll = spread.rolling(int(t["window"])) if len(d) else None
        z = ((spread - roll.mean()) / roll.std()).iloc[-1] if len(d) else np.nan
        if pd.isna(z):
            st.warning("Not enough price data to check this position.")
            continue
        days = max(0, int(np.busday_count(pd.to_datetime(t["date"]).date(), d.index[-1].date())))
        reason = ("stop level passed" if abs(z) > ps.STOP else
                  "gap has closed" if z * side > -ps.EXIT else
                  "time limit reached" if days >= int(t["max_days"]) else "")
        ui.rows([(f"{a}/{b}", f"About {days} trading days", ui.gauge(z),
                  f"Close: {reason}" if reason else "Hold", ui.RED if reason else ui.GREEN)])
        with st.expander("Close this position"):
            with st.form(f"close{i}"):
                xa = st.number_input(f"{a} closing price", value=float(d[a].iloc[-1]))
                xb = st.number_input(f"{b} closing price", value=float(d[b].iloc[-1]))
                if st.form_submit_button("Close position", type="primary"):
                    beta = float(t["beta"])
                    wa, wb = 1 / (1 + beta), beta / (1 + beta)
                    gross = side * (wa * (xa / float(t["price_a"]) - 1)
                                    - wb * (xb / float(t["price_b"]) - 1))
                    cost = 2 * ps.COST + (wb if side == 1 else wa) * ps.BORROW * days / 252
                    log.loc[i, ["status", "exit_date", "profit"]] = [
                        "closed", str(d.index[-1].date()),
                        round(float(t["size"]) * (gross - cost), 2)]
                    st.rerun()

with t_hist:
    closed = log[log["status"] == "closed"]
    c1, c2 = st.columns(2)
    c1.metric("Simulated profit after costs", f"£{closed['profit'].astype(float).sum():.2f}")
    c2.metric("Closed positions", len(closed))
    if len(log):
        st.dataframe(log[["date","a","b","size","status","exit_date","profit"]],
                     hide_index=True, use_container_width=True)
        st.download_button("Download history", log.to_csv(index=False), "trade_log.csv")
    upload = st.file_uploader("Restore a saved history", type="csv")
    if upload and st.button("Restore"):
        try:
            st.session_state.log = pd.read_csv(upload)[COLS].astype(object)
            st.rerun()
        except (KeyError, ValueError):
            st.error("That file isn't a history downloaded from this app.")

with t_mom:
    momentum.show()

with t_pat:
    patterns.show()

with t_port:
    portfolio.show()

with t_set:
    st.text_area("Extra pairs, one per line, such as KO/PEP", key="extra")
    ui.note("Click outside the box to apply. More pairs means more chance of a lucky result.")

st.divider()
ui.note("Simulation only: no orders are placed. Data from Yahoo Finance. Not financial advice.")
