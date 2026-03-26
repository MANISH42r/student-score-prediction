import streamlit as st
import pandas as pd
import numpy as np
import joblib

# ----------------------------
# PAGE CONFIG
# ----------------------------
st.set_page_config(page_title="Student Performance Predictor", layout="wide")

st.title("🎓 Student Performance Predictor")

# ----------------------------
# LOAD MODEL
# ----------------------------
model = joblib.load("model.pkl")

# ----------------------------
# SIDEBAR INPUT
# ----------------------------
st.sidebar.header("📥 Enter Student Details")

gender = st.sidebar.selectbox("Gender", ["male", "female"])
race = st.sidebar.selectbox("Race/Ethnicity", ["group A", "group B", "group C", "group D", "group E"])
parent_edu = st.sidebar.selectbox(
    "Parental Education",
    ["some high school", "high school", "some college", "associate's degree", "bachelor's degree", "master's degree"]
)
lunch = st.sidebar.selectbox("Lunch", ["standard", "free/reduced"])
test_prep = st.sidebar.selectbox("Test Preparation", ["none", "completed"])
reading_score = st.sidebar.slider("Reading Score", 0, 100, 50)
writing_score = st.sidebar.slider("Writing Score", 0, 100, 50)

# ----------------------------
# CREATE INPUT DATAFRAME
# ----------------------------
input_dict = {
    "gender": gender,
    "race/ethnicity": race,
    "parental level of education": parent_edu,
    "lunch": lunch,
    "test preparation course": test_prep,
    "reading score": reading_score,
    "writing score": writing_score
}

input_df = pd.DataFrame([input_dict])

# ----------------------------
# ENCODING (IMPORTANT)
# ----------------------------
df_encoded = pd.get_dummies(input_df)

# Align columns with training
model_columns = joblib.load("columns.pkl")

for col in model_columns:
    if col not in df_encoded:
        df_encoded[col] = 0

df_encoded = df_encoded[model_columns]

# ----------------------------
# DISPLAY INPUT
# ----------------------------
st.subheader("📊 Input Summary")
st.write(input_df)

# ----------------------------
# PREDICTION
# ----------------------------
if st.button("🚀 Predict Math Score"):
    prediction = model.predict(df_encoded)[0]

    st.success(f"🎯 Predicted Math Score: {round(prediction, 2)}")

    if prediction >= 80:
        st.info("🔥 Excellent Student")
    elif prediction >= 50:
        st.warning("⚡ Average Performance")
    else:
        st.error("❗ Needs Improvement")

# ----------------------------
# VISUALIZATION
# ----------------------------
st.subheader("📈 Performance Trend")

chart_data = pd.DataFrame({
    "Subjects": ["Reading", "Writing"],
    "Scores": [reading_score, writing_score]
})

st.bar_chart(chart_data.set_index("Subjects"))