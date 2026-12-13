from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA = Path(__file__).parent / "loan_approval_data.csv"
NUM = ["Applicant_Income", "Coapplicant_Income", "Age", "Dependents", "Credit_Score",
       "Existing_Loans", "DTI_Ratio", "Savings", "Collateral_Value", "Loan_Amount", "Loan_Term"]
CAT = ["Employment_Status", "Marital_Status", "Loan_Purpose", "Property_Area",
       "Gender", "Employer_Category", "Education_Level"]
NUM_FE = [c for c in NUM if c not in ("DTI_Ratio", "Credit_Score")] + ["DTI_Ratio_sq", "Credit_Score_sq"]


def engineer(X):
    X = X.copy()
    X["DTI_Ratio_sq"] = X["DTI_Ratio"] ** 2
    X["Credit_Score_sq"] = X["Credit_Score"] ** 2
    return X.drop(columns=["DTI_Ratio", "Credit_Score"])


def make_pipe(model):
    prep = ColumnTransformer([
        ("num", SimpleImputer(strategy="mean"), NUM_FE),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("ohe", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False))]), CAT),
    ])
    return Pipeline([("prep", prep), ("scale", StandardScaler()), ("model", model)])


@st.cache_resource(show_spinner="Training models...")
def fit_all(df):
    df = df.drop(columns=["Applicant_ID"], errors="ignore").dropna(subset=["Loan_Approved"])
    y = (df["Loan_Approved"].astype(str).str.strip().str.lower() == "yes").astype(int)
    X = engineer(df[NUM + CAT])
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)
    models = {"Logistic Regression": LogisticRegression(max_iter=1000),
              "KNN (k=5)": KNeighborsClassifier(n_neighbors=5),
              "Naive Bayes": GaussianNB()}
    out, rows = {}, []
    for name, m in models.items():
        p = make_pipe(m).fit(Xtr, ytr)
        pred = p.predict(Xte)
        out[name] = (p, confusion_matrix(yte, pred))
        rows.append({"Model": name, "Accuracy": accuracy_score(yte, pred),
                     "Precision": precision_score(yte, pred), "Recall": recall_score(yte, pred),
                     "F1": f1_score(yte, pred)})
    return out, pd.DataFrame(rows).set_index("Model")


st.set_page_config(page_title="CreditWise Loan System", page_icon="💳", layout="wide")
st.title("CreditWise Loan System")
st.caption("Loan approval prediction with KNN, Logistic Regression and Naive Bayes")

if DATA.exists():
    df = pd.read_csv(DATA)
else:
    up = st.file_uploader("loan_approval_data.csv not found. Upload it to train the models.", type="csv")
    if up is None:
        st.stop()
    df = pd.read_csv(up)

models, metrics = fit_all(df)
opts = {c: sorted(df[c].dropna().unique()) for c in CAT}

tab_pred, tab_eval = st.tabs(["Predict", "Model comparison"])

with tab_pred:
    model_name = st.selectbox("Model", list(models), index=0)
    with st.form("applicant"):
        c1, c2, c3 = st.columns(3)
        with c1:
            st.subheader("Applicant")
            age = st.number_input("Age", 18, 80, 35)
            gender = st.selectbox("Gender", opts["Gender"])
            marital = st.selectbox("Marital status", opts["Marital_Status"])
            dependents = st.number_input("Dependents", 0, 10, 0)
            education = st.selectbox("Education", opts["Education_Level"])
            emp_status = st.selectbox("Employment status", opts["Employment_Status"])
            emp_cat = st.selectbox("Employer category", opts["Employer_Category"])
        with c2:
            st.subheader("Finances")
            income = st.number_input("Applicant income", 0, 1_000_000, 8000, step=500)
            co_income = st.number_input("Coapplicant income", 0, 1_000_000, 2000, step=500)
            credit = st.slider("Credit score", 300, 850, 650)
            dti = st.slider("DTI ratio", 0.0, 1.0, 0.30, 0.01)
            existing = st.number_input("Existing loans", 0, 20, 1)
            savings = st.number_input("Savings", 0, 10_000_000, 10000, step=500)
        with c3:
            st.subheader("Loan")
            amount = st.number_input("Loan amount", 0, 10_000_000, 25000, step=1000)
            term = st.selectbox("Loan term (months)", [12, 24, 36, 48, 60, 72, 84, 120, 180, 240, 360], index=4)
            purpose = st.selectbox("Loan purpose", opts["Loan_Purpose"])
            area = st.selectbox("Property area", opts["Property_Area"])
            collateral = st.number_input("Collateral value", 0, 10_000_000, 20000, step=1000)
        go = st.form_submit_button("Check approval", type="primary", width="stretch")

    if go:
        row = engineer(pd.DataFrame([{
            "Applicant_Income": income, "Coapplicant_Income": co_income, "Age": age,
            "Dependents": dependents, "Credit_Score": credit, "Existing_Loans": existing,
            "DTI_Ratio": dti, "Savings": savings, "Collateral_Value": collateral,
            "Loan_Amount": amount, "Loan_Term": term, "Employment_Status": emp_status,
            "Marital_Status": marital, "Loan_Purpose": purpose, "Property_Area": area,
            "Gender": gender, "Employer_Category": emp_cat, "Education_Level": education}]))
        proba = float(models[model_name][0].predict_proba(row)[0, 1])
        if proba >= 0.5:
            st.success(f"Likely APPROVED - confidence {proba:.1%}")
        else:
            st.error(f"Likely REJECTED - confidence {1 - proba:.1%}")
        st.progress(proba, text=f"Approval probability: {proba:.1%}")

with tab_eval:
    st.dataframe(metrics.style.format("{:.3f}"), width="stretch")
    st.bar_chart(metrics)
    pick = st.selectbox("Confusion matrix for", list(models), key="cm")
    st.dataframe(pd.DataFrame(models[pick][1], index=["Actual No", "Actual Yes"],
                              columns=["Pred No", "Pred Yes"]))