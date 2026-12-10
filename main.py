"""Run the full attrition analysis -> charts, tables, model in outputs/ and models/"""
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.preprocess import load_data, add_bands
from src.eda import overview, attrition_by, numeric_gap
from src.model import train_and_evaluate, fit_final, drivers, score_employees

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

df = add_bands(load_data(ROOT / "data" / "hr_data.csv"))

# ---------- 1. Overview ----------
ov = overview(df)
print("OVERVIEW")
for k, v in ov.items():
    print(f"  {k}: {v:,.1f}" if isinstance(v, float) else f"  {k}: {v}")

# ---------- 2. Attrition by dimension ----------
dims = ["department", "overtime", "business_travel", "marital_status",
        "job_satisfaction", "work_life_balance", "tenure_band", "age_band", "income_band", "job_level"]
fig, axes = plt.subplots(2, 5, figsize=(22, 8))
base = ov["Attrition Rate %"]
for ax, col in zip(axes.ravel(), dims):
    t = attrition_by(df, col)
    t.to_csv(OUT / f"attrition_by_{col}.csv", index=False)
    ax.bar(t[col].astype(str), t["attrition_rate_%"], color="#d62728")
    ax.axhline(base, ls="--", c="grey", lw=1)
    ax.set_title(col.replace("_", " ").title()); ax.set_ylabel("Attrition %")
    ax.tick_params(axis="x", rotation=30, labelsize=8)
fig.suptitle(f"Attrition Rate by Dimension (company average {base}%)", fontsize=14)
fig.tight_layout(); fig.savefig(OUT / "attrition_by_dimension.png", dpi=130); plt.close(fig)

numeric_gap(df).to_csv(OUT / "leavers_vs_stayers.csv")
print("\nBIGGEST LEAVER-vs-STAYER GAPS\n", numeric_gap(df).head(6).to_string())

# ---------- 3. Models ----------
res = train_and_evaluate(df)
res["metrics"].to_csv(OUT / "model_metrics.csv", index=False)
print("\nMODEL COMPARISON (25% hold-out)\n", res["metrics"].to_string(index=False))
print(f"Best model: {res['best']}")

fig, ax = plt.subplots(figsize=(6, 5))
for name, (fpr, tpr) in res["curves"].items():
    ax.plot(fpr, tpr, label=name)
ax.plot([0, 1], [0, 1], "k--", lw=1); ax.legend()
ax.set(title="ROC Curves", xlabel="False Positive Rate", ylabel="True Positive Rate")
fig.tight_layout(); fig.savefig(OUT / "roc_curves.png", dpi=150); plt.close(fig)

# ---------- 4. Drivers ----------
lr = drivers(res["pipelines"]["Logistic Regression"]).head(12)
rf = drivers(res["pipelines"]["Random Forest"]).head(12)
lr.to_csv(OUT / "drivers_logistic.csv", index=False); rf.to_csv(OUT / "drivers_rf.csv", index=False)
fig, ax = plt.subplots(1, 2, figsize=(14, 5))
ax[0].barh(lr["feature"][::-1], lr["effect"][::-1],
           color=["#d62728" if v > 0 else "#2ca02c" for v in lr["effect"][::-1]])
ax[0].set_title("Logistic Regression: red = raises risk, green = lowers risk")
ax[1].barh(rf["feature"][::-1], rf["effect"][::-1], color="#1f77b4")
ax[1].set_title("Random Forest: feature importance")
fig.tight_layout(); fig.savefig(OUT / "attrition_drivers.png", dpi=140); plt.close(fig)
print("\nTOP DRIVERS (logistic regression)\n", lr.head(8)[["feature", "effect", "direction"]].round(2).to_string(index=False))

# ---------- 5. Risk scoring of CURRENT employees ----------
final = fit_final(df, res["best"])
joblib.dump(final, ROOT / "models" / "attrition_model.joblib")
active = df[df["attrition"] == "No"]
scored = score_employees(final, active).sort_values("risk_score", ascending=False)
cols = ["employee_id", "department", "job_role", "monthly_income", "overtime",
        "job_satisfaction", "years_since_last_promotion", "risk_score", "risk_band"]
scored[cols].to_csv(OUT / "at_risk_employees.csv", index=False)
print("\nTOP 10 AT-RISK ACTIVE EMPLOYEES\n", scored[cols].head(10).to_string(index=False))
print(f"\nSaved outputs to {OUT} and model to models/attrition_model.joblib")
