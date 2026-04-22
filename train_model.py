import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
import pickle
import os

# dataset
data = {
    "height": [150, 160, 170, 180, 190],
    "screen_time": [2, 4, 6, 8, 10],
    "junk_food": [1, 2, 3, 4, 5],
    "zombie_score": [20, 40, 60, 80, 100]
}

df = pd.DataFrame(data)

X = df[["height", "screen_time", "junk_food"]]
y = df["zombie_score"]

# scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# model
model = LinearRegression()
model.fit(X_scaled, y)

# create folder
os.makedirs("models", exist_ok=True)

# save model
with open("models/zombie_model.pkl", "wb") as f:
    pickle.dump(model, f)

# save scaler
with open("models/scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

print("Model & Scaler Saved!")