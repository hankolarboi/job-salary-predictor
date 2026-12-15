"""
Japan IT Job Salary & Position Dashboard
============================================================
Shows aggregated statistics and model predictions only -- never raw
scraped job postings -- since Green's ToS restricts republishing
scraped content beyond personal use (see README).

Run:
    streamlit run app.py
"""

import json
from pathlib import Path

import joblib
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
AGGREGATES_PATH = ROOT / "data" / "processed" / "aggregates.json"
MODEL_DIR = ROOT / "model"

# Fixed categorical slot order -- never cycled, never re-ordered by filter.
CATEGORY_ORDER = [
    "data_analyst",
    "data_scientist",
    "machine_learning_engineer",
    "ai_engineer",
    "systems_engineer",
    "infra_engineer",
    "it_consultant",
]
CATEGORY_LABELS = {
    "data_analyst": "Data Analyst",
    "data_scientist": "Data Scientist",
    "machine_learning_engineer": "ML Engineer",
    "ai_engineer": "AI Engineer",
    "systems_engineer": "Systems Engineer",
    "infra_engineer": "Infra Engineer",
    "it_consultant": "IT Consultant",
}
# dataviz skill default categorical palette, light mode, fixed slot order.
CATEGORY_COLORS = {
    "data_analyst": "#2a78d6",              # slot 1 blue
    "data_scientist": "#eb6834",            # slot 2 orange
    "machine_learning_engineer": "#1baf7a", # slot 3 aqua
    "ai_engineer": "#eda100",               # slot 4 yellow
    "systems_engineer": "#e87ba4",          # slot 5 magenta
    "infra_engineer": "#008300",            # slot 6 green
    "it_consultant": "#4a3aa7",             # slot 7 violet
}
SEQUENTIAL_BLUE = ["#cde2fb", "#9ec5f4", "#5598e7", "#2a78d6", "#184f95"]

st.set_page_config(page_title="Japan IT Job Salary & Position Predictor", layout="wide")


@st.cache_data
def load_aggregates() -> dict:
    return json.loads(AGGREGATES_PATH.read_text())


@st.cache_resource
def load_models():
    category_model = joblib.load(MODEL_DIR / "category_model.pkl")
    salary_model = joblib.load(MODEL_DIR / "salary_model.pkl")
    return category_model, salary_model


agg = load_aggregates()
category_model, salary_model = load_models()

st.title("Japan IT Job Salary & Position Predictor")
st.caption(
    "Aggregated from Green job listings (personal-use scrape, not republished "
    "verbatim per Green's Terms of Service) + government wage benchmarks. "
    "Roles: data analyst, data scientist, ML engineer, AI engineer, systems "
    "engineer, infra engineer, IT consultant."
)

col1, col2, col3 = st.columns(3)
col1.metric("Postings analyzed", f"{agg['total_postings']:,}")
col2.metric("Median salary (mid-point)", f"¥{agg['overall_median_salary']:,.0f}")
col3.metric("Roles covered", len(CATEGORY_ORDER))

st.subheader("Salary distribution by role")
fig = go.Figure()
for cat in CATEGORY_ORDER:
    stats = agg["salary_by_category"].get(cat)
    if not stats or stats["count"] == 0:
        continue
    fig.add_trace(go.Box(
        x=[CATEGORY_LABELS[cat]],
        q1=[stats["q1"]], median=[stats["median"]], q3=[stats["q3"]],
        lowerfence=[stats["lower_fence"]], upperfence=[stats["upper_fence"]],
        mean=[stats["mean"]], boxmean=True,
        name=CATEGORY_LABELS[cat],
        marker_color=CATEGORY_COLORS[cat],
        showlegend=False,
    ))
fig.update_layout(
    template="plotly_white",
    yaxis_title="Annual salary (JPY, midpoint of posted range)",
    showlegend=False,
    height=450,
)
st.plotly_chart(fig, use_container_width=True)

with st.expander("View as table"):
    table_rows = []
    for cat in CATEGORY_ORDER:
        stats = agg["salary_by_category"].get(cat)
        if not stats:
            continue
        table_rows.append({
            "role": CATEGORY_LABELS[cat],
            "count": stats["count"],
            "median": round(stats["median"]),
            "q1": round(stats["q1"]),
            "q3": round(stats["q3"]),
        })
    st.dataframe(pd.DataFrame(table_rows).set_index("role"))

st.subheader("Top skills by role")
selected_cat = st.selectbox(
    "Role", CATEGORY_ORDER, format_func=lambda c: CATEGORY_LABELS[c]
)
top_skills = agg["top_skills_by_category"].get(selected_cat, [])

if top_skills:
    top = top_skills[::-1]
    names = [t[0] for t in top]
    counts = [t[1] for t in top]
    max_c = max(counts) if counts else 1
    colors = [SEQUENTIAL_BLUE[min(4, int(c / max_c * 4))] for c in counts]
    skill_fig = go.Figure(go.Bar(x=counts, y=names, orientation="h", marker_color=colors))
    skill_fig.update_layout(
        template="plotly_white",
        xaxis_title="Postings mentioning this skill",
        height=400,
    )
    st.plotly_chart(skill_fig, use_container_width=True)
else:
    st.info("No skill data for this role yet.")

st.subheader("Predict salary & likely role")
st.caption("Enter a free-text summary of skills/experience to get a predicted role and salary range.")

with st.form("predict_form"):
    text_input = st.text_area(
        "Skills / experience (Japanese or English, e.g. \"Python SQL Tableau 3年\")",
        height=80,
    )
    area_input = st.selectbox("Region", sorted(agg["areas"]))
    submitted = st.form_submit_button("Predict")

if submitted and text_input.strip():
    predicted_category = category_model.predict([text_input])[0]
    proba = category_model.predict_proba([text_input])[0]
    class_order = category_model.named_steps["clf"].classes_
    top_idx = proba.argsort()[::-1][:3]

    salary_features = pd.DataFrame([{
        "category": predicted_category,
        "area_simple": area_input,
        "text": text_input,
    }])
    predicted_salary = salary_model.predict(salary_features)[0]

    st.success(f"Predicted role: **{CATEGORY_LABELS.get(predicted_category, predicted_category)}**")
    st.write("Top matches:")
    for i in top_idx:
        st.write(f"- {CATEGORY_LABELS.get(class_order[i], class_order[i])}: {proba[i]*100:.0f}%")
    st.metric("Predicted annual salary", f"¥{predicted_salary:,.0f}")
elif submitted:
    st.warning("Enter some skills/experience text first.")
