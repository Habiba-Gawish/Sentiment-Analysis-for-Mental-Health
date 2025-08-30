# train_model.py
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import joblib
import os

# Load data
df = pd.read_csv("Combined Data.csv")

# Drop rows with missing text or label
df.dropna(subset=["statement", "status"], inplace=True)

# Features and labels
X = df["statement"]
y = df["status"]

# Vectorize text
vectorizer = TfidfVectorizer()
X_vec = vectorizer.fit_transform(X)

# Train model
model = LogisticRegression(max_iter=1000)  # increase max_iter to avoid convergence warning
model.fit(X_vec, y)

# Ensure models/ directory exists
os.makedirs("models", exist_ok=True)

# Save model and vectorizer
joblib.dump(model, "models/sentiment_model.pkl")
joblib.dump(vectorizer, "models/vectorizer.pkl")

print("✅ Model and vectorizer saved successfully.")
