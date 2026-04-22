import streamlit as st
import numpy as np
import pandas as pd
import pickle
import matplotlib.pyplot as plt

# load model
model = pickle.load(open("models/zombie_model.pkl", "rb"))
scaler = pickle.load(open("models/scaler.pkl", "rb"))

# dataset
data = {
    "height": [150, 160, 170, 180, 190],
    "screen_time": [2, 4, 6, 8, 10],
    "junk_food": [1, 2, 3, 4, 5],
    "zombie_score": [20, 40, 60, 80, 100]
}

df = pd.DataFrame(data)

# UI
st.title("🧟 Zombie Predictor")

height = st.slider("Height", 140, 210, 170)
screen_time = st.slider("Screen Time", 0, 12, 5)
junk_food = st.slider("Junk Food", 0, 10, 3)

# prediction
if st.button("Predict"):

    input_data = np.array([[height, screen_time, junk_food]], dtype=float)
    input_scaled = scaler.transform(input_data)
    prediction = model.predict(input_scaled)

    st.success(f"Zombie Score: {prediction[0]:.2f}")

# dataset
st.subheader("Dataset")
st.dataframe(df)

# graph 1
st.subheader("Height vs Score")
fig, ax = plt.subplots()
ax.scatter(df["height"], df["zombie_score"])
st.pyplot(fig)

# graph 2
st.subheader("Screen Time vs Score")
fig2, ax2 = plt.subplots()
ax2.scatter(df["screen_time"], df["zombie_score"])
st.pyplot(fig2)

# graph 3
st.subheader("Junk Food vs Score")
fig3, ax3 = plt.subplots()
ax3.scatter(df["junk_food"], df["zombie_score"])
st.pyplot(fig3)