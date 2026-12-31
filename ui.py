"""Look and layout helpers."""
from html import escape
import altair as alt
import pandas as pd
import streamlit as st

INK, BLUE, GREEN, RED, GREY = "#0F1F33", "#2447D6", "#0F7B55", "#B3362C", "#66758A"

CSS = """<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&display=swap');
.stApp, .stApp p, .stApp label, .stApp button, .stApp input, .stApp h1, .stApp h2, .stApp h3
 {font-family:'IBM Plex Sans',sans-serif}
.stApp p, .stApp label, .stApp h1, .stApp h2, .stApp h3 {color:#0F1F33}
.stApp {background:#F4F6F9}
.block-container {max-width:880px;padding-top:3.5rem}
.brand {font-size:2.1rem;font-weight:600;letter-spacing:-.02em;color:#0F1F33}
.sub, .note {color:#66758A;font-size:.85rem}
.lead {font-size:1.35rem;font-weight:500;color:#0F1F33;margin:1.2rem 0 .8rem}
.list {background:#fff;border:1px solid #E1E6EE;border-radius:10px;overflow:hidden}
.row {display:grid;grid-template-columns:130px 1fr 190px;gap:18px;align-items:center;
 padding:14px 18px;border-top:1px solid #EDF0F5;color:#0F1F33}
.row:first-child {border-top:0}
.name {font-weight:600}
.right {text-align:right;font-weight:500}
.track {position:relative;height:8px;border-radius:4px;
 background:linear-gradient(90deg,#C9D4F8 21.4%,#E8ECF3 21.4% 78.6%,#C9D4F8 78.6%)}
.track i {position:absolute;left:50%;top:-3px;width:1px;height:14px;background:#9AA6B8}
.track b {position:absolute;top:-4px;width:16px;height:16px;margin-left:-8px;border-radius:50%;
 background:#0F1F33;border:3px solid #fff;box-shadow:0 0 0 1px #0F1F33}
@media (max-width:640px){.row{grid-template-columns:1fr auto}.row .gauge{grid-column:1/-1;order:3}}
</style>"""

def style():
    st.markdown(CSS, unsafe_allow_html=True)

def lead(text):
    st.markdown(f"<div class='lead'>{escape(text)}</div>", unsafe_allow_html=True)

def note(text):
    st.markdown(f"<div class='note'>{escape(text)}</div>", unsafe_allow_html=True)

def rows(items):
    """items: (name, small text, middle html, right text, colour)."""
    body = "".join(
        f"<div class='row'><div><div class='name'>{escape(n)}</div><div class='sub'>{escape(s)}</div></div>"
        f"<div class='gauge'>{m}</div><div class='right' style='color:{c}'>{escape(r)}</div></div>"
        for n, s, m, r, c in items)
    st.markdown(f"<div class='list'>{body}</div>", unsafe_allow_html=True)

def gauge(z):
    """Where the gap sits on a -3.5 to +3.5 scale. Blue ends are entry zones."""
    if pd.isna(z):
        return ""
    left = (max(-3.5, min(3.5, z)) + 3.5) / 7 * 100
    return f"<div class='track' title='z-score {z:.2f}'><i></i><b style='left:{left:.1f}%'></b></div>"

def lines(df, y_title, levels=()):
    data = df.rename_axis("Date").reset_index().melt("Date", var_name="Series", value_name="v")
    chart = alt.Chart(data).mark_line(strokeWidth=2).encode(
        x=alt.X("Date:T", title=None),
        y=alt.Y("v:Q", title=y_title, scale=alt.Scale(zero=False)),
        color=alt.Color("Series:N", scale=alt.Scale(range=[BLUE, "#9AA6B8"]),
                        legend=alt.Legend(orient="top", title=None) if df.shape[1] > 1 else None))
    if levels:
        rule = alt.Chart(pd.DataFrame({"v": list(levels)})).mark_rule(
            strokeDash=[5, 4], color=GREY).encode(y="v:Q")
        chart = chart + rule
    st.altair_chart(chart.properties(height=280), use_container_width=True)

def lines_many(df):
    data = df.rename_axis("Date").reset_index().melt("Date", var_name="Series", value_name="v")
    chart = alt.Chart(data).mark_line(strokeWidth=2).encode(
        x=alt.X("Date:T", title=None), y=alt.Y("v:Q", title="Growth of 1 dollar"),
        color=alt.Color("Series:N", scale=alt.Scale(range=[BLUE, GREEN, "#9AA6B8"]),
                        legend=alt.Legend(orient="top", title=None)))
    st.altair_chart(chart.properties(height=300), use_container_width=True)
