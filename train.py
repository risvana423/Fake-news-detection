import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import joblib

# Read CSV file
data = pd.read_csv("news.csv")

# Join title and text
data["content"] = data["title"] + " " + data["text"]

# Convert text into numbers
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(data["content"])

# Labels
y = data["label"]

# Train model
model = LogisticRegression()
model.fit(X, y)

# Save model
joblib.dump(model, "model.pkl")
joblib.dump(vectorizer, "vectorizer.pkl")

print("Model trained successfully!")