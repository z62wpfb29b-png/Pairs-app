"""Paper-trading web app. Needs pairs_scanner.py in the same place."""
import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf
import pairs_scanner as ps
import momentum

COLS = ["date","a","b","side","size","price_a","price_b","beta","window","max_days",
        "status","exit_date","profit"]

@st.cache_data(ttl=3600, show_spinner="Downloading prices...")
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
        res.append(x) if x else skipped.append(f"{a}/{b}")
    if res:
        for x, q in zip(res, ps.fdr([x["p"] for x in res])):
            x["q"] = q
            x["risk"] = ps.risk_score(x)
            x["advice"] = ps.advice(x)
            x["size"] = ps.size(x) if x["advice"].startswith("PAPER") else 0
    return prices, res, skipped

st.title("Pairs paper trader")
st.caption("Pretend money only. Daily closing prices from Yahoo Finance. Places no orders.")

extra = st.sidebar.text_area("Extra pairs, one per line, like KO/PEP")
pairs = list(ps.PAIRS)
for line in extra.upper().split():
    parts = line.split("/")
    if len(parts) == 2 and all(parts) and tuple(parts) not in pairs:
        pairs.append(tuple(parts))

if "log" not in st.session_state:
    st.session_state.log = pd.DataFrame(columns=COLS)
upload = st.sidebar.file_uploader("Restore a saved trade log", type="csv")
if upload and st.sidebar.button("Load log"):
    st.session_state.log = pd.read_csv(upload)[COLS].astype(object)
if st.sidebar.button("Scan now"):
    get_prices.clear()
    st.session_state.scanned = True
if not st.session_state.get("scanned"):
    st.info("Press Scan now in the sidebar (top-left arrow on a phone).")
    st.stop()

prices, res, skipped = scan(pairs)
if not res:
    st.error("No usable data. Check the tickers, or try again later.")
    st.stop()
log = st.session_state.log
tab1, tab2, tab3, tab4 = st.tabs(["Signals", "Open trades", "Trade log", "Momentum"])

with tab1:
    st.write(f"Prices up to {prices.index[-1].date()}")
    cols = ["pair","advice","risk","z_now","q","beta","half_life","size"]
    st.dataframe(pd.DataFrame(res)[cols].sort_values("risk"), hide_index=True)
    if skipped:
        st.warning("Skipped (missing data or unsuitable hedge): " + ", ".join(skipped))
    pick = st.selectbox("Chart", [x["pair"] for x in res])
    x = next(x for x in res if x["pair"] == pick)
    st.caption("z-score, with entry levels")
    st.line_chart(pd.DataFrame({"z": x["z"], "+2": ps.ENTRY, "-2": -ps.ENTRY}).tail(250))

    st.subheader("Record a paper trade")
    signals = {x["pair"]: x for x in res if x["advice"].startswith("PAPER")}
    if not signals:
        st.write("No signals today, so there is nothing to record.")
    else:
        name = st.selectbox("Signal", list(signals))
        s = signals[name]
        st.write(s["advice"])
        day = st.date_input("Date of the prices below")
        pa = st.number_input(f"{s['a']} price", value=float(prices[s["a"]].dropna().iloc[-1]))
        pb = st.number_input(f"{s['b']} price", value=float(prices[s["b"]].dropna().iloc[-1]))
        if st.button("Save trade"):
            hl = s["half_life"]
            log.loc[len(log)] = [str(day), s["a"], s["b"], 1 if s["z_now"] < 0 else -1,
                s["size"], pa, pb, s["beta"], int(np.clip(3*hl, 20, 120)),
                int(np.clip(3*hl, 5, 60)), "open", "", 0.0]
            st.success("Saved. Download your log from the Trade log tab.")

with tab2:
    opened = log[log["status"] == "open"]
    if opened.empty:
        st.write("No open trades.")
    for i, t in opened.iterrows():
        a, b, side = t["a"], t["b"], int(t["side"])
        st.subheader(f"Buy {a if side == 1 else b}, short {b if side == 1 else a}")
        if a not in prices or b not in prices:
            st.warning("Add this pair in the sidebar to check it.")
            continue
        d = prices[[a, b]].dropna()
        spread = np.log(d[a]) - float(t["beta"]) * np.log(d[b])
        roll = spread.rolling(int(t["window"]))
        z = ((spread - roll.mean()) / roll.std()).iloc[-1]
        days = int(np.busday_count(pd.to_datetime(t["date"]).date(), d.index[-1].date()))
        if np.isnan(z):
            st.warning("Not enough data to judge this trade.")
            continue
        reason = ("stop level passed" if abs(z) > ps.STOP else
                  "gap has closed" if z * side > -ps.EXIT else
                  "time limit reached" if days >= int(t["max_days"]) else None)
        if reason:
            st.error(f"CLOSE: {reason}")
        else:
            st.success("HOLD")
        st.write(f"z-score {z:.2f}, open about {max(days, 0)} trading days")
        xa = st.number_input(f"{a} closing price", value=float(d[a].iloc[-1]), key=f"a{i}")
        xb = st.number_input(f"{b} closing price", value=float(d[b].iloc[-1]), key=f"b{i}")
        if st.button("Close this paper trade", key=f"c{i}"):
            beta = float(t["beta"])
            wa, wb = 1 / (1 + beta), beta / (1 + beta)
            gross = side * (wa * (xa / float(t["price_a"]) - 1) - wb * (xb / float(t["price_b"]) - 1))
            cost = 2 * ps.COST + (wb if side == 1 else wa) * ps.BORROW * max(days, 0) / 252
            log.loc[i, ["status", "exit_date", "profit"]] = [
                "closed", str(d.index[-1].date()), round(float(t["size"]) * (gross - cost), 2)]
            st.rerun()

with tab3:
    closed = log[log["status"] == "closed"]
    st.metric("Paper profit after costs", f"£{closed['profit'].astype(float).sum():.2f}")
    st.write(f"{len(closed)} closed trades. Ignores exchange rate moves.")
    st.dataframe(log, hide_index=True)
    st.download_button("Download log", log.to_csv(index=False), "trade_log.csv")

with tab4:
    momentum.show()
