"""US pairs scanner and backtester. PAPER TRADING ONLY: it places no orders.

Setup:  pip install numpy pandas statsmodels matplotlib yfinance
Run:    python pairs_scanner.py          (real prices)
        python pairs_scanner.py --demo   (made-up prices, to check it works)
"""
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import coint

# Similar businesses only. Edit freely, but more pairs means more lucky results.
PAIRS = [("KO","PEP"), ("V","MA"), ("XOM","CVX"), ("HD","LOW"), ("GS","MS"),
         ("JPM","BAC"), ("UPS","FDX"), ("MCD","YUM"), ("DUK","SO"), ("VZ","T"),
         ("COP","EOG"), ("AMAT","LRCX")]

ENTRY, EXIT, STOP = 2.0, 0.5, 3.5
TRAIN = 0.7            # first 70% picks pairs, last 30% tests them
COST = 0.0015          # per unit traded: spread, slippage, FX
BORROW = 0.03          # yearly fee on the shorted value
PAPER_POT = 1000       # pretend money, in pounds
RISK_PER_TRADE = 0.01  # aim to lose no more than 1% of the pot

def download():
    import yfinance as yf
    tickers = sorted({t for p in PAIRS for t in p})
    return yf.download(tickers, period="5y", auto_adjust=True, progress=False)["Close"]

def demo_data():
    rng = np.random.default_rng(1)
    idx = pd.bdate_range("2022-01-03", periods=1250)
    data = {}
    for n, (a, b) in enumerate(PAIRS):
        base = np.cumsum(rng.normal(0, 0.012, len(idx)))
        gap = np.zeros(len(idx))
        for i in range(1, len(idx)):
            gap[i] = 0.93 * gap[i-1] + rng.normal(0, 0.007)
        if n % 2:  # every second pair drifts apart for good
            gap = np.cumsum(rng.normal(0, 0.008, len(idx)))
        data[a] = 100 * np.exp(base + gap)
        data[b] = 80 * np.exp(base)
    return pd.DataFrame(data, index=idx)

def hedge(y, x):
    beta, alpha = np.polyfit(x, y, 1)
    return beta, alpha

def half_life(s):
    lag = s.shift(1).dropna()
    slope = np.polyfit(lag, s.diff().dropna(), 1)[0]
    phi = 1 + slope
    return -np.log(2) / np.log(phi) if 0 < phi < 1 else np.inf

def positions(z, max_days):
    """+1 = long A / short B, -1 = the reverse, 0 = no trade."""
    pos, held, locked, out = 0, 0, False, []
    for v in z:
        if np.isnan(v):
            out.append(0); continue
        if locked and abs(v) < EXIT:
            locked = False
        if pos:
            held += 1
            reverted = v * pos > -EXIT
            if abs(v) > STOP or held >= max_days:
                pos, locked = 0, True
            elif reverted:
                pos = 0
        elif not locked and ENTRY < abs(v) < STOP:
            pos, held = (-1 if v > 0 else 1), 0
        out.append(pos)
    return pd.Series(out, index=z.index)

def analyse(prices, a, b):
    d = np.log(prices[[a, b]].dropna())
    if len(d) < 750:
        return None
    cut = int(len(d) * TRAIN)
    train = d.iloc[:cut]
    beta, alpha = hedge(train[a], train[b])
    if beta <= 0:
        return None
    spread = d[a] - beta * d[b] - alpha
    hl = half_life(spread.iloc[:cut])
    window = int(np.clip(3 * hl, 20, 120)) if np.isfinite(hl) else 60
    z = (spread - spread.rolling(window).mean()) / spread.rolling(window).std()
    pos = positions(z, max_days=int(np.clip(3 * hl, 5, 60)) if np.isfinite(hl) else 20)

    # Backtest: act on the day AFTER a signal. Weights set the hedge.
    wa, wb = 1 / (1 + beta), beta / (1 + beta)
    r = prices[[a, b]].reindex(d.index).pct_change()
    held = pos.shift(1).fillna(0)
    short_weight = np.where(held > 0, wb, np.where(held < 0, wa, 0))
    pnl = (held * (wa * r[a] - wb * r[b])
           - held.diff().abs().fillna(0) * COST
           - short_weight * BORROW / 252).fillna(0)
    test = pnl.iloc[cut:]
    curve = (1 + test).cumprod()
    drawdown = (curve / curve.cummax() - 1).min()

    recent_beta = hedge(d[a].iloc[-252:], d[b].iloc[-252:])[0]
    drift = abs(recent_beta - beta) / beta
    return dict(
        pair=f"{a}/{b}", a=a, b=b, beta=beta, z=z, curve=curve,
        z_now=z.iloc[-1], sigma=spread.rolling(window).std().iloc[-1], half_life=hl, wa=wa,
        corr=train.diff().corr().iloc[0, 1],
        p=coint(train[a], train[b])[1],
        p_recent=coint(d[a].iloc[-252:], d[b].iloc[-252:])[1],
        drift=drift, test_return=curve.iloc[-1] - 1, drawdown=drawdown,
        trades=int(((held.iloc[cut:] != 0) & (held.shift(1).iloc[cut:] == 0)).sum()))

def fdr(pvals):
    """Benjamini-Hochberg: corrects for testing many pairs."""
    p = np.array(pvals); order = np.argsort(p); m = len(p)
    q = np.minimum.accumulate((p[order] * m / np.arange(1, m + 1))[::-1])[::-1]
    out = np.empty(m); out[order] = np.minimum(q, 1)
    return out

def risk_score(x):
    """0 (lower) to 100 (higher). A rough ranking, not a probability of loss."""
    s = 25 * min(x["q"] / 0.10, 1)              # weak cointegration
    s += 20 * min(x["p_recent"] / 0.20, 1)      # relationship fading
    s += 20 * min(x["drift"] / 0.50, 1)         # hedge ratio moving
    s += 15 * min(-x["drawdown"] / 0.15, 1)     # past losses
    s += 10 * (x["half_life"] > 30)             # slow to revert
    s += 10 * (x["test_return"] <= 0)           # lost after costs
    return round(s)

def advice(x):
    z, a, b = x["z_now"], x["a"], x["b"]
    ok = (x["q"] < 0.10 and x["corr"] > 0.5 and 1 < x["half_life"] < 40
          and x["test_return"] > 0 and x["trades"] >= 5 and x["risk"] <= 60)
    if not ok:
        return "AVOID: fails checks"
    if abs(z) >= STOP:
        return "AVOID: gap too wide, possible breakdown"
    if abs(z) < ENTRY:
        return "WAIT"
    return f"PAPER: buy {b}, short {a}" if z > 0 else f"PAPER: buy {a}, short {b}"

def size(x):
    # Loss if the gap widens from here to the stop (price jumps can be worse).
    move = max(x["wa"] * (STOP - abs(x["z_now"])) * x["sigma"] + 2 * COST, 0.04)
    return round(min(PAPER_POT * RISK_PER_TRADE / move, PAPER_POT * 0.25))

def main():
    demo = "--demo" in sys.argv
    prices = demo_data() if demo else download()
    res = [x for a, b in PAIRS if (x := analyse(prices, a, b))]
    if not res:
        sys.exit("No usable data. Check your connection and tickers.")
    for x, q in zip(res, fdr([x["p"] for x in res])):
        x["q"] = q
        x["risk"] = risk_score(x)
        x["advice"] = advice(x)
        x["paper_size_gbp"] = size(x) if x["advice"].startswith("PAPER") else 0
    cols = ["pair","advice","risk","z_now","beta","corr","q","p_recent",
            "half_life","trades","test_return","drawdown","paper_size_gbp"]
    table = pd.DataFrame(res)[cols].sort_values("risk")
    print("DEMO DATA (made up)" if demo else f"Prices up to {prices.index[-1].date()}")
    print(table.round(3).to_string(index=False))
    table.to_csv("signals.csv", index=False)

    top = sorted(res, key=lambda x: x["risk"])[:3]
    fig, ax = plt.subplots(len(top), 2, figsize=(12, 3 * len(top)), squeeze=False)
    for row, x in zip(ax, top):
        row[0].plot(x["z"]); row[0].set_title(f"{x['pair']} z-score")
        for level in (-STOP, -ENTRY, 0, ENTRY, STOP):
            row[0].axhline(level, lw=0.7, color="grey")
        row[1].plot(x["curve"]); row[1].set_title("Unseen data, after costs")
    fig.autofmt_xdate(); fig.tight_layout(); fig.savefig("charts.png", dpi=110)

if __name__ == "__main__":
    main()
