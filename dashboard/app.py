"""AdLift dashboard: the project's results on one screen.

    streamlit run dashboard/app.py

Reads only the small CSVs in dashboard/data (made by dashboard/export.py),
so it runs without the 14M-row dataset.
"""

from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

DATA = Path(__file__).parent / "data"

# Colours: validated categorical slots (blue, orange) + neutral grey for the baseline.
UPLIFT, RESPONSE, BASE = "#257de0", "#f47230", "#8c8c8c"
POLICY_COLORS = {"Uplift model": UPLIFT, "Response model": RESPONSE, "Random": BASE}
STATUS = {"ok": ("#0aac23", "✅ ok"), "watch": ("#fbb315", "👀 watch"),
          "retrain": ("#f18a59", "🔁 retrain"), "fix data": ("#dc3c3d", "🛠 fix data")}
POLICY_SHARE = 0.42  # chosen on the validation set in Phase 5

st.set_page_config(page_title="AdLift", page_icon="📈", layout="wide")


@alt.theme.register("adlift", enable=True)
def theme():
    return {"config": {
        "font": "system-ui, -apple-system, Segoe UI, sans-serif",
        "view": {"stroke": None},
        "axis": {"labelColor": "#666666", "titleColor": "#666666", "gridColor": "#e7e7e7",
                 "domainColor": "#c2c2c2", "tickColor": "#c2c2c2", "labelFontSize": 12,
                 "titleFontSize": 12, "titleFontWeight": "normal"},
        "legend": {"labelColor": "#666666", "titleColor": "#666666", "orient": "top"},
        "title": {"color": "#191919", "fontSize": 14, "anchor": "start"},
    }}



@st.cache_data
def load():
    return {name: pd.read_csv(DATA / f"{name}.csv")
            for name in ["ab_test", "segments", "deciles", "curves", "monitoring"]}


d = load()
ab = d["ab_test"].set_index("outcome")
curves = d["curves"]


def profit_table(value: float, cost: float, population: int) -> pd.DataFrame:
    """Profit for targeting the top X% under each policy, from measured uplift."""
    c = curves.copy()
    c["targeted"] = c["frac"] * population
    c["extra"] = c["uplift_rate"] * c["targeted"]
    c["spend"] = cost * c["targeted"]
    c["profit"] = value * c["extra"] - c["spend"]
    c["pct"] = c["frac"] * 100
    return c


def at(c: pd.DataFrame, policy: str, frac: float) -> pd.Series:
    g = c[c["policy"] == policy]
    return g.iloc[(g["frac"] - frac).abs().argmin()]


def policy_lines(data: pd.DataFrame, y: str, title: str, y_title: str, y_format: str,
                 tooltip: list) -> alt.LayerChart:
    """Uplift + response as solid lines, random as a dashed grey baseline, one shared legend."""
    base = alt.Chart(data, title=title).encode(
        x=alt.X("pct:Q", title="% of users targeted (best first)"),
        y=alt.Y(f"{y}:Q", title=y_title, axis=alt.Axis(format=y_format)),
        color=alt.Color("policy:N", title=None, sort=list(POLICY_COLORS), scale=alt.Scale(
            domain=list(POLICY_COLORS), range=list(POLICY_COLORS.values()))),
        tooltip=tooltip)
    models = base.transform_filter("datum.policy != 'Random'").mark_line(strokeWidth=2)
    rand = base.transform_filter("datum.policy == 'Random'").mark_line(strokeWidth=2,
                                                                         strokeDash=[4, 4])
    return alt.layer(rand, models)


def money(x: float) -> str:
    sign = "−" if x < 0 else ""
    x = abs(x)
    return f"{sign}${x / 1e3:,.0f}k" if x < 1e6 else f"{sign}${x / 1e6:,.2f}M"


# ---------------------------------------------------------------------------- header
st.title("AdLift")
st.markdown("**Who should we show the ad to?** Not the people likely to buy anyway. "
            "The people who buy *because* of the ad.")

tabs = st.tabs(["Overview", "Do ads work?", "Who to target", "Profit simulator",
                "Model health"])

# ---------------------------------------------------------------------------- overview
with tabs[0]:
    base = profit_table(50, 0.02, 10_000_000)
    pol = at(base, "Uplift model", POLICY_SHARE)
    everyone = at(base, "Uplift model", 1.0)

    k = st.columns(4)
    k[0].metric("Ads raise buying by", f"+{ab.loc['conversion', 'rel_lift']:.0%}",
                help="Purchase rate with ads vs without, across all 14M users.")
    k[1].metric("Best audience", f"Top {POLICY_SHARE:.0%}",
                help="Chosen on validation data in Phase 5.")
    k[2].metric("Profit vs targeting everyone", f"+{pol['profit'] / everyone['profit'] - 1:.0%}",
                f"{money(pol['profit'])} vs {money(everyone['profit'])}")
    k[3].metric("Ad spend saved", f"{1 - pol['spend'] / everyone['spend']:.0%}",
                f"keeps {pol['extra'] / everyone['extra']:.0%} of extra purchases",
                delta_color="off")

    st.markdown("")
    left, right = st.columns([1, 1])
    with left:
        st.markdown(f"""
#### The story in four lines

1. Criteo ran a real experiment: **{ab.loc['conversion', 'users'] / 1e6:.0f} million users**,
   randomly split into *ads* and *no ads*.
2. Ads work. Buying went from **{ab.loc['conversion', 'rate_control']:.3%}** to
   **{ab.loc['conversion', 'rate_treatment']:.3%}**.
3. But not on everyone. A model found that the top 10% respond about **7× more** than average,
   and most people barely react at all.
4. So we only advertise to the **top {POLICY_SHARE:.0%}**. We get almost the same extra sales for
   less than half the money.

*Money figures assume $50 per purchase and $0.02 per user targeted, on a 10M-user campaign.
Try your own numbers in the **Profit simulator** tab.*
""")
    with right:
        dec = d["deciles"].query("policy == 'Uplift model'").assign(
            uplift_pts=lambda x: x["uplift"] * 100)
        ch = alt.Chart(dec, title="Extra buying from ads, per 10% slice of users").mark_bar(
            color=UPLIFT, cornerRadiusEnd=4, size=26).encode(
            x=alt.X("decile:O", title="users ranked by the model (1 = most persuadable)",
                    axis=alt.Axis(labelAngle=0)),
            y=alt.Y("uplift_pts:Q", title="uplift (percentage points)"),
            tooltip=[alt.Tooltip("decile:O", title="slice"),
                     alt.Tooltip("uplift_pts:Q", title="uplift (pts)", format=".3f")])
        st.altair_chart(ch, width="stretch")
        st.caption("Nearly all the effect sits in the first slice or two.")

# ---------------------------------------------------------------------------- experiment
with tabs[1]:
    st.markdown("### Do ads actually work?")
    st.markdown("Because users were split **at random**, the *no ads* group shows what would have "
                "happened anyway. Any difference is caused by the ads.")

    c1, c2 = st.columns(2)
    for col, outcome, label in [(c1, "conversion", "Purchase rate"), (c2, "visit", "Visit rate")]:
        r = ab.loc[outcome]
        bars = pd.DataFrame({"group": ["No ads", "Ads"],
                             "rate": [r["rate_control"] * 100, r["rate_treatment"] * 100]})
        ch = alt.Chart(bars, title=label).mark_bar(cornerRadiusEnd=4, size=60).encode(
            x=alt.X("group:N", title=None, sort=["No ads", "Ads"], axis=alt.Axis(labelAngle=0)),
            y=alt.Y("rate:Q", title="% of users"),
            color=alt.Color("group:N", scale=alt.Scale(domain=["No ads", "Ads"],
                                                       range=[BASE, UPLIFT]), legend=None),
            tooltip=[alt.Tooltip("group:N"), alt.Tooltip("rate:Q", title="%", format=".3f")])
        text = ch.mark_text(dy=-8, color="#191919").encode(
            text=alt.Text("rate:Q", format=".3f" if outcome == "conversion" else ".2f"),
                                                           color=alt.value("#191919"))
        col.altair_chart(ch + text, width="stretch")
        col.markdown(f"**+{r['abs_lift'] * 100:.3f} pts** (+{r['rel_lift']:.0%}), "
                     f"95% CI +{r['abs_ci_low'] * 100:.3f} to +{r['abs_ci_high'] * 100:.3f} pts")

    conv = ab.loc["conversion"]
    st.info(f"**Here's a twist.** Only **{conv['exposed_share_of_treated']:.1%}** of the *ads* group "
            f"actually saw an ad. For the people who did, buying jumped from about "
            f"**{conv['complier_baseline']:.1%}** to **{conv['complier_baseline'] + conv['cace']:.1%}**. "
            "So the small average lift hides a big effect on a few people.")

    st.markdown("### Where do ads work more?")
    st.markdown("Each feature is split into its most common value and low/high groups. "
                "All 34 groups show a real lift, but the size varies a lot.")
    seg = d["segments"]
    feat = st.selectbox("Feature", sorted(seg["feature"].unique(), key=lambda f: int(f[1:])),
                        index=3)
    s = seg[seg["feature"] == feat].melt(
        id_vars=["bucket", "n", "abs_lift"], value_vars=["rate_control", "rate_treatment"],
        var_name="group", value_name="rate")
    s["group"] = s["group"].map({"rate_control": "No ads", "rate_treatment": "Ads"})
    s["rate"] *= 100
    s["lift_pts"] = s["abs_lift"] * 100
    ch = alt.Chart(s, title=f"Purchase rate by {feat} group").mark_bar(
        cornerRadiusEnd=4, size=28).encode(
        x=alt.X("bucket:N", title=None, sort=["default", "low", "high"],
                axis=alt.Axis(labelAngle=0)),
        xOffset=alt.XOffset("group:N", sort=["No ads", "Ads"]),
        y=alt.Y("rate:Q", title="purchase rate (%)"),
        color=alt.Color("group:N", title=None, sort=["No ads", "Ads"],
                        scale=alt.Scale(domain=["No ads", "Ads"], range=[BASE, UPLIFT])),
        tooltip=["bucket:N", "group:N", alt.Tooltip("rate:Q", title="rate %", format=".3f"),
                 alt.Tooltip("lift_pts:Q", title="lift (pts)", format=".3f"),
                 alt.Tooltip("n:Q", title="users", format=",")])
    st.altair_chart(ch, width="stretch")
    with st.expander("All 34 groups as a table"):
        st.dataframe(seg[["feature", "bucket", "n", "rate_control", "rate_treatment", "abs_lift",
                          "p_adjusted"]].style.format(
            {"n": "{:,}", "rate_control": "{:.3%}", "rate_treatment": "{:.3%}",
             "abs_lift": "{:.3%}", "p_adjusted": "{:.1e}"}), width="stretch")

# ---------------------------------------------------------------------------- targeting
with tabs[2]:
    st.markdown("### Who should see the ad?")
    st.markdown("Each model ranks users from *most* to *least* worth advertising to. We then check, "
                "on 2.8 million users the models never saw, how much extra buying each slice really "
                "showed.")

    dec = d["deciles"].assign(uplift_pts=lambda x: x["uplift"] * 100,
                              lo=lambda x: x["ci_low"] * 100, hi=lambda x: x["ci_high"] * 100)
    pick = st.radio("Model", list(POLICY_COLORS), horizontal=True)
    dd = dec[dec["policy"] == pick]
    bars = alt.Chart(dd, title=f"{pick}: extra buying per 10% slice (with 95% CI)").mark_bar(
        color=POLICY_COLORS[pick], cornerRadiusEnd=4, size=30).encode(
        x=alt.X("decile:O", title="slice (1 = ranked highest)", axis=alt.Axis(labelAngle=0)),
        y=alt.Y("uplift_pts:Q", title="uplift (percentage points)"),
        tooltip=[alt.Tooltip("decile:O", title="slice"),
                 alt.Tooltip("uplift_pts:Q", title="uplift (pts)", format=".3f"),
                 alt.Tooltip("lo:Q", title="CI low", format=".3f"),
                 alt.Tooltip("hi:Q", title="CI high", format=".3f")])
    err = alt.Chart(dd).mark_rule(color="#666666").encode(x="decile:O", y="lo:Q", y2="hi:Q")
    st.altair_chart(bars + err, width="stretch")
    st.caption("Random targeting is flat: every slice gets the average. A good model piles the "
               "effect into the first slices.")

    st.markdown("### How fast does each model collect the extra purchases?")
    cap = curves.copy()
    cap["captured"] = cap["incremental"] / cap.groupby("policy")["incremental"].transform("last") * 100
    cap["pct"] = cap["frac"] * 100
    lines = policy_lines(cap, "captured", "Share of all ad-driven purchases captured",
                         "% of extra purchases captured", ".0f",
                         ["policy:N", alt.Tooltip("pct:Q", title="% targeted", format=".0f"),
                          alt.Tooltip("captured:Q", title="% captured", format=".0f")])
    st.altair_chart(lines, width="stretch")
    st.markdown("**How to read it:** the higher and faster a line rises, the better. Both models "
                "capture about **70% of the extra purchases from just the top 10%** of users. "
                "Random needs to target everyone to get them all.")
    st.warning("**Honest note:** the uplift model and the simpler *response* model (\"who will "
               "buy?\") perform about the same here. On this data, the people ads persuade are "
               "mostly the people likely to buy. The uplift model still edges ahead in most profit "
               "scenarios.")

# ---------------------------------------------------------------------------- profit
with tabs[3]:
    st.markdown("### Profit simulator")
    st.markdown("Your costs are probably different from ours. Move the sliders and the best "
                "audience size updates. All numbers come from **measured** extra purchases, "
                "not model guesses.")
    s1, s2, s3 = st.columns(3)
    value = s1.slider("Value of one purchase ($)", 10, 100, 50, 5)
    cost = s2.slider("Cost per user targeted ($)", 0.005, 0.10, 0.02, 0.005, format="%.3f")
    pop = s3.select_slider("Campaign size (users)", [1_000_000, 5_000_000, 10_000_000,
                                                    20_000_000, 50_000_000], 10_000_000,
                           format_func=lambda x: f"{x / 1e6:.0f}M")

    p = profit_table(value, cost, pop)
    up = p[p["policy"] == "Uplift model"]
    best = up.loc[up["profit"].idxmax()]
    all_ = up.iloc[-1]
    flat = up[up["profit"] >= best["profit"] * 0.98]

    m = st.columns(4)
    m[0].metric("Best audience", f"Top {best['pct']:.0f}%",
                help="The highest point on the uplift model's profit curve.")
    m[1].metric("Profit there", money(best["profit"]))
    m[2].metric("vs targeting everyone", money(best["profit"] - all_["profit"]),
                f"{best['profit'] / all_['profit'] - 1:+.0%}" if all_["profit"] > 0 else None)
    m[3].metric("Ad spend", money(best["spend"]), f"{best['spend'] / all_['spend'] - 1:+.0%}",
                delta_color="inverse")

    band = pd.DataFrame({"lo": [flat["pct"].min()], "hi": [flat["pct"].max()]})
    area = alt.Chart(band).mark_rect(color=UPLIFT, opacity=0.08).encode(x="lo:Q", x2="hi:Q")
    lines = policy_lines(p, "profit", "Profit by how many users you target", "profit ($)",
                         "$,.0f",
                         ["policy:N", alt.Tooltip("pct:Q", title="% targeted", format=".0f"),
                          alt.Tooltip("profit:Q", title="profit", format="$,.0f"),
                          alt.Tooltip("extra:Q", title="extra purchases", format=",.0f"),
                          alt.Tooltip("spend:Q", title="spend", format="$,.0f")])
    dot = alt.Chart(pd.DataFrame([best])).mark_point(
        filled=True, size=90, color=UPLIFT, stroke="white", strokeWidth=2).encode(
        x="pct:Q", y="profit:Q")
    zero = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color="#c2c2c2").encode(y="y:Q")
    st.altair_chart(area + zero + lines + dot, width="stretch")
    st.caption(f"Shaded: anywhere from **{flat['pct'].min():.0f}% to {flat['pct'].max():.0f}%** "
               "earns within 2% of the best. The top of the curve is flat, so don't treat the "
               "exact best point as precise.")
    pol42 = at(p, "Uplift model", POLICY_SHARE)
    if value == 50 and cost == 0.02:
        st.info(f"**Why does the Overview say 42% then?** Phase 5 picked the cut-off on *separate* "
                f"validation data, so the final check here stays honest. On this test data, 42% "
                f"earns **{money(pol42['profit'])}**, just {1 - pol42['profit'] / best['profit']:.0%} "
                f"below the peak. Both are fine choices; the exact point moves a little from one "
                f"sample of users to the next.")

    rows = []
    for share in [0.2, 0.4, 0.6, 1.0]:
        r = at(p, "Uplift model", share)
        rows.append({"Target": f"Top {share:.0%}", "Extra purchases": r["extra"],
                     "Kept": r["extra"] / all_["extra"], "Spend": r["spend"],
                     "Profit": r["profit"]})
    st.markdown("**The classic question: 20%, 40% or 60%?**")
    st.dataframe(pd.DataFrame(rows).style.format(
        {"Extra purchases": "{:,.0f}", "Kept": "{:.0%}", "Spend": "${:,.0f}",
         "Profit": "${:,.0f}"}), hide_index=True, width="stretch")
    if best["profit"] <= 0:
        st.error("With these numbers, ads lose money at every audience size. Don't run the campaign.")

# ---------------------------------------------------------------------------- monitoring
with tabs[4]:
    st.markdown("### Model health: would we notice if it broke?")
    st.markdown("We replayed 10 weeks of users and **broke 4 weeks on purpose**. The alarm should "
                "catch exactly those, and stay quiet on the rest.")
    mon = d["monitoring"].copy()
    mon["status"] = mon["action"].map(lambda a: STATUS[a][1])
    mon["share_pct"] = mon["share_targeted"] * 100
    mon["uplift_pts"] = mon["targeted_uplift"] * 100
    mon["lo"] = (mon["targeted_uplift"] - 1.96 * mon["targeted_uplift_se"]) * 100
    mon["hi"] = (mon["targeted_uplift"] + 1.96 * mon["targeted_uplift_se"]) * 100
    order = [v[1] for v in STATUS.values()]
    color = alt.Color("status:N", title=None, scale=alt.Scale(
        domain=order, range=[v[0] for v in STATUS.values()]))
    tip = ["week:O", "scenario:N", "status:N", "reasons:N"]

    caught = (mon["scenario"] != "Normal") == (mon["action"] != "ok")
    k = st.columns(3)
    k[0].metric("Weeks judged correctly", f"{caught.sum()} / {len(mon)}")
    k[1].metric("Problems caught", f"{((mon['scenario'] != 'Normal') & (mon['action'] != 'ok')).sum()} / "
                f"{(mon['scenario'] != 'Normal').sum()}")
    k[2].metric("False alarms", f"{((mon['scenario'] == 'Normal') & (mon['action'] != 'ok')).sum()}")

    c1, c2 = st.columns(2)
    share = alt.Chart(mon, title="Share of users the model wants to target").mark_bar(
        cornerRadiusEnd=4, size=24).encode(
        x=alt.X("week:O", axis=alt.Axis(labelAngle=0)),
        y=alt.Y("share_pct:Q", title="% of users", scale=alt.Scale(domain=[0, 100])),
        color=color, tooltip=tip + [alt.Tooltip("share_pct:Q", title="% targeted", format=".0f")])
    plan = alt.Chart(pd.DataFrame({"y": [mon["expected_share"].iloc[0] * 100]})).mark_rule(
        color="#191919", strokeDash=[4, 4]).encode(y="y:Q")
    c1.altair_chart(share + plan, width="stretch")
    c1.caption("Dashed line: the planned 42%. Week 4's bug would have nearly doubled the ad budget.")

    dots = alt.Chart(mon, title="Does the ad still work on targeted users? (5% holdout)").mark_point(
        filled=True, size=90, stroke="white", strokeWidth=2).encode(
        x=alt.X("week:O", axis=alt.Axis(labelAngle=0)),
        y=alt.Y("uplift_pts:Q", title="visit uplift (pts)"),
        color=color, tooltip=tip + [alt.Tooltip("uplift_pts:Q", title="uplift (pts)", format=".2f")])
    bars = alt.Chart(mon).mark_rule(color="#8c8c8c").encode(x="week:O", y="lo:Q", y2="hi:Q")
    normal = alt.Chart(pd.DataFrame({"y": [mon["expected_uplift"].iloc[0] * 100]})).mark_rule(
        color="#191919", strokeDash=[4, 4]).encode(y="y:Q")
    c2.altair_chart(bars + normal + dots, width="stretch")
    c2.caption("Dashed line: normal. Week 9 looked perfect on every input check. "
               "Only this holdout comparison caught it.")

    st.dataframe(mon[["week", "scenario", "status", "reasons"]].fillna(""), hide_index=True,
                 width="stretch", column_config={
                     "week": st.column_config.NumberColumn(width="small"),
                     "reasons": st.column_config.TextColumn(width="large")})
    st.markdown("**What each action means:** *fix data*: a feed is broken, so repair it, don't "
                "retrain on it. *retrain*: users or behaviour really changed. *watch*: a small "
                "shift, or the ad budget is drifting. *ok*: nothing to do.")

st.divider()
st.caption("Data: Criteo Uplift v2.1 (CC BY-NC-SA 4.0), research use only. "
           "Money figures are illustrative assumptions.")
