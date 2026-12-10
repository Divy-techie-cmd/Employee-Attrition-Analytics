import pandas as pd
import plotly.express as px
import streamlit as st

from src.preprocess import load_data, add_bands
from src.eda import overview, attrition_by, numeric_gap
from src.model import train_and_evaluate, fit_final, drivers, score_employees, split_cols

st.set_page_config(page_title="Employee Attrition Analytics", page_icon="👥", layout="wide")
st.title("👥 Employee Attrition Analytics")

up = st.sidebar.file_uploader("Upload HR CSV (optional)", type="csv")
try:
    df = add_bands(load_data(up if up else "data/hr_data.csv"))
except FileNotFoundError:
    st.error("Run `python src/generate_data.py` first to create the sample data."); st.stop()
except ValueError as e:
    st.error(str(e)); st.stop()

cost_pct = st.sidebar.slider("Cost of replacing an employee (% of annual salary)", 20, 150, 50) / 100
if "department" in df:
    depts = st.sidebar.multiselect("Department", sorted(df.department.unique()),
                                   default=sorted(df.department.unique()))
    view = df[df.department.isin(depts)]
else:
    view = df


@st.cache_resource
def get_models(frame):
    res = train_and_evaluate(frame)
    return res, fit_final(frame, res["best"])


res, final = get_models(df)

ov = overview(view, cost_pct)
c = st.columns(4)
c[0].metric("Employees", f"{ov['Employees']:,}")
c[1].metric("Leavers", f"{ov['Leavers']:,}")
c[2].metric("Attrition Rate", f"{ov['Attrition Rate %']}%")
if "Est. Cost of Attrition" in ov:
    c[3].metric("Est. Cost of Attrition", f"₹{ov['Est. Cost of Attrition']:,.0f}")

t1, t2, t3, t4, t5 = st.tabs(["📊 Overview", "🔍 Drivers", "🤖 Model", "🚨 At-Risk Employees", "🧪 What-If"])

with t1:
    dims = [c for c in ["department", "job_role", "overtime", "business_travel", "marital_status",
                        "job_satisfaction", "work_life_balance", "tenure_band", "age_band",
                        "income_band", "job_level"] if c in view.columns]
    col = st.selectbox("Break attrition down by", dims)
    t = attrition_by(view, col)
    st.plotly_chart(px.bar(t, x=col, y="attrition_rate_%", text="attrition_rate_%",
                           hover_data=["headcount", "leavers"],
                           title=f"Attrition rate by {col.replace('_', ' ')}"), use_container_width=True)
    st.subheader("Leavers vs stayers (average of numeric fields)")
    st.dataframe(numeric_gap(view), use_container_width=True)

with t2:
    lr = drivers(res["pipelines"]["Logistic Regression"]).head(15)
    rf = drivers(res["pipelines"]["Random Forest"]).head(15)
    a, b = st.columns(2)
    a.plotly_chart(px.bar(lr.iloc[::-1], x="effect", y="feature", color="direction", orientation="h",
                          title="Logistic regression effects"), use_container_width=True)
    b.plotly_chart(px.bar(rf.iloc[::-1], x="effect", y="feature", orientation="h",
                          title="Random forest importance"), use_container_width=True)

with t3:
    st.dataframe(res["metrics"], use_container_width=True)
    st.caption(f"Best model by ROC-AUC: **{res['best']}**. Evaluated on a 25% stratified hold-out set.")
    roc = pd.concat([pd.DataFrame({"fpr": f, "tpr": t, "model": n}) for n, (f, t) in res["curves"].items()])
    st.plotly_chart(px.line(roc, x="fpr", y="tpr", color="model", title="ROC curves"),
                    use_container_width=True)

with t4:
    scored = score_employees(final, view[view.attrition == "No"]).sort_values("risk_score", ascending=False)
    band = st.multiselect("Risk band", ["High", "Medium", "Low"], default=["High"])
    show = scored[scored.risk_band.isin(band)]
    st.write(f"**{len(show)}** active employees in selected bands")
    st.dataframe(show.drop(columns=["tenure_band", "age_band", "income_band"], errors="ignore"),
                 use_container_width=True)
    st.download_button("Download list", show.to_csv(index=False), "at_risk_employees.csv", "text/csv")

with t5:
    st.write("Adjust an employee profile and see the predicted attrition risk.")
    X, num, cat = split_cols(df)
    base = {**{c: X[c].median() for c in num}, **{c: X[c].mode()[0] for c in cat}}
    a, b, c3 = st.columns(3)
    for col_, box in zip(cat[:6], [a, b, c3] * 2):
        base[col_] = box.selectbox(col_.replace("_", " ").title(), sorted(X[col_].unique()),
                                   index=sorted(X[col_].unique()).index(base[col_]))
    for col_, box in zip(num[:9], [a, b, c3] * 3):
        lo, hi = float(X[col_].min()), float(X[col_].max())
        base[col_] = box.slider(col_.replace("_", " ").title(), lo, hi, float(base[col_]))
    row = pd.DataFrame([base])[final.feature_names_in_]
    p = final.predict_proba(row)[0, 1]
    st.metric("Predicted attrition risk", f"{p:.0%}")
    st.progress(min(float(p), 1.0))
