"""
Who's a LinkedIn User? Streamlit app (Final Project, Part 2)
AJ Nwosu · OPAN 6607

Run locally:   /opt/anaconda3/bin/python -m streamlit run app.py

Sections 1-3 and the education chart are my notebook code moved into the app.
AI use: Claude (Anthropic) helped write the inputs, prediction and model-reliability.
"""

# ---------- 1. Imports (from notebook cell 2) ----------
import streamlit as st
import pandas as pd
import numpy as np
import altair as alt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score

st.markdown("# Who's a LinkedIn User?")
st.write("A tool for the marketing team: it predicts whether a person uses LinkedIn, and how likely they are to, "
         "based on six traits from a Pew Research survey of U.S. adults.")
st.markdown("**How to use it:** pick the person's details under *Describe a person*. "
            "The prediction updates instantly. Tick the boxes at the bottom to explore the survey data.")
st.markdown("---")


# ---------- 2. Load + clean the data (from notebook cells 4, 7, 10) ----------
s = pd.read_csv("social_media_usage.csv")

def clean_sm(x):
     x = np.where(x == 1, 1, 0)
     return x

ss = pd.DataFrame({"sm_li": clean_sm(s['web1h']),
                    "income": np.where(s['income'] > 9, np.nan, s['income']),
                    "education": np.where(s['educ2'] > 8, np.nan, s['educ2']),
                    "parent": np.where(s['par'] == 1, 1, 0),
                    "married": np.where(s['marital'] == 1, 1, 0),
                    "female": np.where(s['gender'] == 2, 1, 0),
                    "age": np.where(s['age'] > 98, np.nan, s['age'])
})

ss = ss.dropna()


# ---------- 3. Train the model (from notebook cells 32, 34, 37) ----------
y = ss["sm_li"]
X = ss[["income", "education", "parent", "married", "female", "age"]]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,        # hold out 20% for testing
    random_state=66,     # fixed seed so the split is the same every run
    stratify=y,           # keep the same user/non-user ratio in train and test
)

lr = LogisticRegression(class_weight="balanced")
lr.fit(X_train, y_train)


# ---------- 4. Inputs for the 6 features ----------
st.markdown("## 1. Describe a person")

# Dictionaries map the labels people see to the codes the model needs (codebook: README.txt)
income_labels = {
    "Less than $10,000": 1, "$10,000 to under $20,000": 2, "$20,000 to under $30,000": 3,
    "$30,000 to under $40,000": 4, "$40,000 to under $50,000": 5, "$50,000 to under $75,000": 6,
    "$75,000 to under $100,000": 7, "$100,000 to under $150,000": 8, "$150,000 or more": 9,
}
educ_labels = {
    "Less than high school": 1, "High school incomplete": 2, "High school graduate": 3,
    "Some college, no degree": 4, "Two-year associate degree": 5, "Four-year college degree (bachelor's)": 6,
    "Some postgraduate schooling, no degree": 7, "Postgraduate or professional degree": 8,
}

income_choice = st.selectbox(label="Household income", options=list(income_labels.keys()), index=7)
educ_choice = st.selectbox(label="Highest level of education", options=list(educ_labels.keys()), index=6)
parent_choice = st.selectbox(label="Parent of a child under 18 living at home?", options=("No", "Yes"))
married_choice = st.selectbox(label="Married?", options=("Yes", "No"))
gender_choice = st.selectbox(label="Gender", options=("Female", "Male / other"))
age = st.slider("Age", 18, 98, 42)

# One row with the same column names and order as X
person = pd.DataFrame({
    "income":    [income_labels[income_choice]],
    "education": [educ_labels[educ_choice]],
    "parent":    [1 if parent_choice == "Yes" else 0],
    "married":   [1 if married_choice == "Yes" else 0],
    "female":    [1 if gender_choice == "Female" else 0],
    "age":       [age],
})


# ---------- 5. Prediction ----------
st.markdown("---")
st.markdown("## 2. Prediction")

st.write("Profile sent to the model:")
st.dataframe(person)                      # W06: show a table in the app

predicted_class = lr.predict(person)
probs = lr.predict_proba(person)          # probs[0][1] = probability of being a LinkedIn user (W06)

if predicted_class[0] == 1:
    st.write("### ✅ Predicted LinkedIn user")
else:
    st.write("### ❌ Predicted non-user")
st.write(f"Probability this person uses LinkedIn: **{round(probs[0][1] * 100, 1)}%**")

# How much to trust the model: scores on the 20% test set it never saw
y_pred = lr.predict(X_test)
st.markdown("### How reliable is this model?")
st.write(f"- **Accuracy:** {round(accuracy_score(y_test, y_pred) * 100, 1)}% of test predictions are correct")
st.write(f"- **Recall:** finds {round(recall_score(y_test, y_pred) * 100, 1)}% of real LinkedIn users")
st.write(f"- **Precision:** {round(precision_score(y_test, y_pred) * 100, 1)}% of people it flags as users really are")


# ---------- 6. Charts for the marketing team (from notebook cell 20) ----------
st.markdown("---")
st.markdown("## 3. Explore the survey data")

if st.checkbox("Show LinkedIn use by education"):
    rates = ss.groupby("education")["sm_li"].mean().reset_index()   # reset_index turns education back into a column for Altair
    chart = alt.Chart(rates).mark_bar().encode(
        x=alt.X("education:O", title="Education level"),
        y=alt.Y("sm_li:Q", title="Share who use LinkedIn"),
        color=alt.Color("sm_li:Q", title="Share who use LinkedIn"),
        tooltip=["education", "sm_li"],
    ).properties(title="LinkedIn Usage Rate by Education").interactive()
    st.altair_chart(chart, use_container_width=True)

if st.checkbox("Show LinkedIn use by income"):
    rates = ss.groupby("income")["sm_li"].mean().reset_index()
    chart = alt.Chart(rates).mark_bar().encode(
        x=alt.X("income:O", title="Income level (1 = under $10k, 9 = $150k+)"),
        y=alt.Y("sm_li:Q", title="Share who use LinkedIn"),
        color=alt.Color("sm_li:Q", title="Share who use LinkedIn"),
        tooltip=["income", "sm_li"],
    ).properties(title="LinkedIn Usage Rate by Income").interactive()
    st.altair_chart(chart, use_container_width=True)
