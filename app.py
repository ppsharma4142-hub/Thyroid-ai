import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

NUM = ["age", "TSH", "T3", "TT4", "T4U", "FTI"]
FLAGS = ["on_thyroxine", "query_on_thyroxine", "on_antithyroid_meds", "sick", "pregnant",
         "thyroid_surgery", "I131_treatment", "query_hypothyroid", "query_hyperthyroid",
         "lithium", "goitre", "tumor", "hypopituitary", "psych"]


def group(code):
    if code == "-":
        return "Negative"
    c = code.split("|")[-1][0]
    if c in "ABCD":
        return "Hyperthyroid"
    if c in "EFGH":
        return "Hypothyroid"
    return "Other"


def prepare(data):
    X = data[NUM].copy()
    X["sex_M"] = (data["sex"] == "M").astype(int)
    for f in FLAGS:
        X[f] = (data[f] == "t").astype(int)
    return X


@st.cache_resource
def train():
    df = pd.read_csv("thyroidDF.csv")
    df = df.drop_duplicates(subset=[c for c in df.columns if c != "patient_id"]).copy()
    df.loc[df["age"] > 120, "age"] = np.nan
    X, y = prepare(df), df["target"].apply(group)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)
    models = {
        "Logistic Regression": LogisticRegression(max_iter=3000, class_weight="balanced"),
        "Decision Tree": DecisionTreeClassifier(max_depth=10, class_weight="balanced", random_state=42),
        "Random Forest": RandomForestClassifier(
            n_estimators=100, min_samples_leaf=2, class_weight="balanced", random_state=42),
    }
    rows, fitted = [], {}
    for name, model in models.items():
        pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), model)
        fitted[name] = pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        rows.append({"Model": name, "Accuracy": accuracy_score(y_test, pred),
                     "Macro F1": f1_score(y_test, pred, average="macro")})
    results = pd.DataFrame(rows)
    best = results.loc[results["Macro F1"].idxmax(), "Model"]
    return df, results, best, fitted[best]


st.set_page_config(page_title="Thyroid Dashboard", layout="centered")
st.title("Thyroid Dashboard")
df, results, best, model = train()

tab1, tab2, tab3 = st.tabs(["Data", "Models", "Predict"])

with tab1:
    st.metric("Records", len(df))
    st.subheader("Patients by sex")
    st.bar_chart(df["sex"].value_counts())
    st.subheader("Age groups")
    ages = df.loc[df["age"] <= 100, "age"]
    st.bar_chart((ages // 10 * 10).value_counts().sort_index())

with tab2:
    st.write(f"Best model: **{best}**")
    st.dataframe(results, hide_index=True)
    st.bar_chart(results.set_index("Model")["Macro F1"])

with tab3:
    row = {"age": st.number_input("Age", 1, 100, 45),
           "sex": st.selectbox("Sex", ["F", "M"])}
    for col in NUM[1:]:
        row[col] = st.number_input(col, 0.0, 900.0, float(df[col].median()))
    yes = st.multiselect("Tick anything that applies", FLAGS)
    if st.button("Predict"):
        row.update({f: "t" if f in yes else "f" for f in FLAGS})
        st.success(f"Prediction: {model.predict(prepare(pd.DataFrame([row])))[0]}")
        st.caption("For learning only. This is not a medical diagnosis.")
