"""UPI Fraud Shield app. Run: streamlit run app.py"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from fraudshield.features import FEATURES
from fraudshield.look import ARROW, CSS, GATE, GRID, INK, SHIELD, SOFT, drawing
from fraudshield.model import REVIEW_COST, evaluate, explain
from fraudshield.reasons import describe
from fraudshield.simulate import CITIES, UPI_LIMIT
from train import main as train_model

ART = Path(__file__).parent / "artifacts"
TYPES = {"account_takeover": "Account takeover", "collect_scam": "Collect request scam",
         "impersonation": "Impersonation scam", "low_and_slow": "Small repeated theft", "": "Not fraud"}

st.set_page_config(page_title="UPI Fraud Shield", page_icon="🛡️", layout="wide")


@st.cache_resource(show_spinner="Getting the model ready. The first launch trains it, which takes about a minute.")
def load():
    if not (ART / "bundle.joblib").exists():
        train_model()
    return joblib.load(ART / "bundle.joblib"), json.loads((ART / "report.json").read_text(encoding="utf-8"))


@st.cache_data
def cost_curve(cutoff):
    """Test results at a range of cutoffs. Cached because it is slow and never changes."""
    held = load()[0]["held"]
    y, s, amt = held["is_fraud"].to_numpy(), held["score"].to_numpy(), held["amount"].to_numpy()
    grid = np.unique(np.append(np.quantile(s, np.linspace(0.9, 0.9995, 120)), cutoff))
    return grid, [evaluate(y, s, amt, g) for g in grid]


def rupees(x):
    """Indian digit grouping: 1,23,456."""
    s = str(int(round(x)))
    if len(s) <= 3:
        return f"₹{s}"
    head, tail = s[:-3], s[-3:]
    while len(head) > 2:
        head, tail = head[:-2], f"{head[-2:]},{tail}"
    return f"₹{head},{tail}"


def style(fig, height, x_title=None, y_title=None):
    fig.update_layout(height=height, margin=dict(l=8, r=8, t=8, b=8), showlegend=False,
                      plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                      font=dict(color=INK, size=13, family="Source Code Pro, monospace"), bargap=0.35)
    fig.update_xaxes(title=x_title, gridcolor=GRID, zeroline=False, automargin=True)
    fig.update_yaxes(title=y_title, gridcolor=GRID, zeroline=False, automargin=True)
    return fig


def row(title, text):
    """A setting: its name and meaning on the left, its control on the right."""
    words, control = st.columns([1, 1], vertical_alignment="center")
    words.markdown(f"**{title}**  \n{text}")
    return control


def choice(title, text, options, start, key):
    with row(title, text):
        return st.radio(title, options, start, horizontal=True, key=key, label_visibility="collapsed", width="stretch")


def show_reasons(x):
    effect = explain(bundle["model"], x, bundle["normal"])
    raised = effect[effect > 0.5].head(4)  # ignore nudges too small to matter
    lowered = effect[effect < -0.5].tail(2)[::-1]
    if len(raised):
        st.markdown("**What raised the risk**")
        for name in raised.index:
            st.markdown(f"- {describe(name, float(x[name].iloc[0]))}")
    if len(lowered):
        st.markdown("**What lowered it**")
        for name in lowered.index:
            st.markdown(f"- {describe(name, float(x[name].iloc[0]))}")
    if not len(raised) and not len(lowered):
        st.write("Nothing about this payment stands out.")
    with st.expander("See the size of each effect"):
        top = effect[effect.abs() > 0.02]
        top = top.reindex(top.abs().sort_values(ascending=False).index).head(8)[::-1]
        fig = go.Figure(go.Bar(x=top.values, y=[FEATURES[n] for n in top.index], orientation="h",
                               marker=dict(color=[INK if v > 0 else SOFT for v in top.values], cornerradius=4),
                               hovertemplate="%{y}<br>%{x:+.2f}<extra></extra>"))
        st.plotly_chart(style(fig, 300, "Change in risk score (log-odds)"),
                        theme=None, width="stretch")
        st.caption("Dark bars raise the risk and pale bars lower it. Each bar shows how the score changes when that one factor is set to a normal value. "
                   "Factors overlap, so the bars do not add up to the total.")


bundle, report = load()
held, held_X = bundle["held"], bundle["held_features"]
cutoff = report["cutoff"]

st.html(CSS)
st.html(f'<div class="hero">{drawing(SHIELD, 96)}<h1>UPI Fraud Shield</h1><p>Scores each UPI payment for fraud before it '
        'goes through, and says why. All customers and payments are simulated.</p></div>')
alerts_tab, check_tab, results_tab = st.tabs(["Alerts", "Check a payment", "How well it works"])

with alerts_tab:
    queue = held[held["score"] >= cutoff].sort_values("score", ascending=False)
    a, b, c = st.columns(3)
    a.metric("Payments checked", f"{len(held):,}")
    b.metric("Held for review", f"{len(queue):,}")
    c.metric("Value held", rupees(queue["amount"].sum()))
    left, right = st.columns([3, 2], gap="large")
    with left:
        st.subheader("Review queue")
        st.caption("Highest risk first. Select a row to see the reasons.")
        table = pd.DataFrame({"Time": queue["ts"], "Customer": queue["sender"], "Payee": queue["payee"],
                              "Amount": queue["amount"].map(rupees), "Risk": queue["score"]})
        picked = st.dataframe(table, hide_index=True, width="stretch", height=460, on_select="rerun",
                              selection_mode="single-row", column_config={
                                  "Time": st.column_config.DatetimeColumn(format="D MMM, HH:mm"),
                                  "Risk": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f")})
    with right:
        rows = picked.selection.rows
        case = queue.iloc[rows[0] if rows else 0]
        st.subheader(f"{rupees(case['amount'])} from {case['sender']} to {case['payee']}")
        st.write(f"{case['ts']:%d %b, %H:%M} · {case['city']} · risk {case['score']:.2f}")
        show_reasons(held_X.loc[[case.name]])
        with st.expander("Reveal the true answer"):
            st.write(TYPES[case["fraud_type"]])

with check_tab:
    examples = {
        "Everyday payment": dict(amount=250, hour=18, payee=0, device=0, city=0, collect=False),
        "New phone, large transfer at night": dict(amount=18000, hour=2, payee=1, device=1, city=1, collect=False),
        "Collect request from a stranger": dict(amount=5000, hour=14, payee=1, device=0, city=0, collect=True),
        "Large payment to a new person": dict(amount=25000, hour=12, payee=1, device=0, city=0, collect=False),
    }
    left, right = st.columns([3, 2], gap="large")
    with left:
        ex = examples[st.selectbox("Start from an example", list(examples))]
        key = "-".join(map(str, ex.values()))  # new example, fresh widgets
        people = sorted(k for k, s in bundle["store"].senders.items() if s["n"] >= 40)
        with row("Customer", "Everyone has their own habits"):
            sender = st.selectbox("Customer", people, label_visibility="collapsed")
        history = bundle["store"].senders[sender]
        with row("Amount", f"Usually sends about {rupees(np.exp(history['log_sum'] / history['n']))}"):
            amount = st.number_input("Amount (₹)", 1, UPI_LIMIT, ex["amount"], key=f"a{key}", label_visibility="collapsed")
        with row("Hour", "On a 24-hour clock"):
            hour = st.slider("Hour of day", 0, 23, ex["hour"], key=f"h{key}", label_visibility="collapsed")
        payee = choice("Payee", "Paid them before?", ["Known", "New"], ex["payee"], f"p{key}")
        device = choice("Phone", "Which phone is it sent from?", ["Usual", "New"], ex["device"], f"d{key}")
        city = choice("City", "Where is the customer?", ["Usual", "New"], ex["city"], f"c{key}")
        collect = choice("Collect request", "Did the payee ask for the money?", ["No", "Yes"], int(ex["collect"]), f"q{key}")
    known_payee = sorted(history["payees"])[0]
    payment = {
        "day": np.floor(bundle["end_day"]) + 1 + (hour + 0.01) / 24,  # avoid rounding to the hour before
        "sender": sender, "amount": float(amount),
        "payee": known_payee if payee == "Known" else "BRAND-NEW",
        "payee_is_merchant": int(payee == "Known" and known_payee.startswith("M")),
        "is_collect": int(collect == "Yes"),
        "device": list(history["devices"])[-1] if device == "Usual" else "NEW-PHONE",
        "city": sorted(history["cities"])[0] if city == "Usual"
        else next((c for c in CITIES if c not in history["cities"]), "Elsewhere"),
    }
    x = pd.DataFrame([bundle["store"].compute(payment)], columns=list(FEATURES))
    risk = float(bundle["model"].predict_proba(x)[0, 1])
    with right:
        held_now = risk >= cutoff
        with st.container(key="held" if held_now else "passed"):
            st.html(drawing(GATE if held_now else ARROW, 64, "#ffffff" if held_now else INK))
            st.subheader("Hold for review" if held_now else "Let it through")
            st.markdown(f"Risk {risk:.3f}. Payments are held from {cutoff:.3f}.")
        show_reasons(x)

with results_tab:
    chosen = report["results"][report["chosen"]]["test"]
    ci = report["intervals"]
    st.write(f"Tested on the last 25 days, which the model never saw: {report['test_payments']:,} payments, "
             f"{report['test_frauds']} of them fraud, affecting {report['test_fraud_customers']} customers.")
    cols = st.columns(4)
    for col, (label, k) in zip(cols, [("Fraud payments caught", "recall"), ("Fraud value caught", "value_recall"),
                                      ("Alerts that are fraud", "precision")]):
        col.metric(label, f"{chosen[k]:.0%}")
        col.caption(f"95% range {ci[k][0]:.0%} to {ci[k][1]:.0%}")
    cols[3].metric("Genuine payments held", f"{chosen['false_alarm_rate']:.2%}")

    st.subheader("Choose how strict to be")
    grid, curve = cost_curve(cutoff)
    share = [m["alerts"] / len(held) for m in curve]
    start = int(np.abs(grid - cutoff).argmin())
    left, right = st.columns([2, 3], gap="large")
    with left:
        i = st.select_slider("Share of payments held for review", options=list(range(len(grid)))[::-1], value=start,
                             format_func=lambda j: f"{share[j]:.2%}")
        m = curve[i]
        st.write(f"Holds **{m['alerts']}** payments, catches **{m['recall']:.0%}** of fraud payments, "
                 f"and **{m['precision']:.0%}** of alerts are real fraud.")
        st.write(f"Total cost: **{rupees(m['cost'])}** in missed fraud and review work.")
        st.caption(f"Assumes each alert costs {rupees(REVIEW_COST)} to handle. The slider starts at the cutoff "
                   "chosen on earlier data. This view uses test data, so use it to explore, not to pick a cutoff.")
    with right:
        fig = go.Figure(go.Scatter(x=share, y=[c["cost"] for c in curve], mode="lines",
                                   line=dict(color=INK, width=2), customdata=[rupees(c["cost"]) for c in curve],
                                   hovertemplate="%{x:.2%} held<br>%{customdata} total cost<extra></extra>"))
        fig.add_trace(go.Scatter(x=[share[i]], y=[m["cost"]], mode="markers", hoverinfo="skip",
                                 marker=dict(size=12, color=INK, line=dict(color="#dedede", width=2))))
        fig = style(fig, 300, "Share of payments held", "Total cost (₹)")
        fig.update_xaxes(tickformat=".0%")
        fig.update_yaxes(rangemode="tozero")
        st.plotly_chart(fig, theme=None, width="stretch")

    with st.container():
        st.subheader("Caught, by type of fraud")
        by = pd.DataFrame(report["recall_by_type"]).T.sort_values("recall")
        fig = go.Figure(go.Bar(x=by["recall"], y=[f"{TYPES[t]} ({int(n)})" for t, n in by["payments"].items()],
                               orientation="h", marker=dict(color=INK, cornerradius=4),
                               text=[f"{v:.0%}" for v in by["recall"]], textposition="outside", cliponaxis=False,
                               hovertemplate="%{y}<br>%{x:.0%} caught<extra></extra>"))
        fig = style(fig, 260)
        fig.update_yaxes(showgrid=False)
        fig.update_xaxes(range=[0, 1.12], visible=False)
        st.plotly_chart(fig, theme=None, width="stretch")
        st.caption("Number of test payments in brackets.")
    with st.container():
        st.subheader("Compared with simpler methods")
        st.dataframe(pd.DataFrame([{
            "Method": name, "PR-AUC": f"{r['test']['pr_auc']:.2f}", "Caught": f"{r['test']['recall']:.0%}",
            "Real alerts": f"{r['test']['precision']:.0%}", "Total cost": rupees(r["test"]["cost"]),
        } for name, r in report["results"].items()]), hide_index=True, width="stretch")
        st.caption(f"The app uses {report['chosen'].lower()}, picked on validation data. PR-AUC measures how well fraud "
                   "is ranked above genuine payments; 1.0 is perfect. Real alerts is the share of alerts that are fraud.")
    with st.container(key="note"):
        st.markdown("These numbers come from simulated payments. They show the method works, not how it would perform at a real bank.")
