from flask import Flask, render_template, request
import joblib

app = Flask(__name__)

# Load model and vectorizer
model = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

# Dashboard data
TOTAL_NEWS = 100
REAL_NEWS = 60
FAKE_NEWS = 40
ACCURACY = "98.40%"

# Prediction history
prediction_history = []


@app.route("/")
def home():
    return render_template(
        "index.html",
        prediction=None,
        confidence=None,
        history=prediction_history,
        total_news=TOTAL_NEWS,
        real_news=REAL_NEWS,
        fake_news=FAKE_NEWS,
        accuracy=ACCURACY
    )


@app.route("/predict", methods=["POST"])
def predict():

    title = request.form["title"]
    text = request.form["text"]

    # Combine title and content
    content = title + " " + text

    # Convert text into vector
    data = vectorizer.transform([content])

    # Predict
    prediction = model.predict(data)[0]

    # Calculate confidence
    confidence = None

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(data)[0]
        confidence = round(max(probabilities) * 100, 2)

    # Result
    if prediction.upper() == "REAL":
        result = "🟢 REAL NEWS"
    else:
        result = "🔴 FAKE NEWS"

    # Add prediction to history
    history_item = {
        "title": title,
        "result": result,
        "confidence": confidence
    }

    prediction_history.insert(0, history_item)

    # Keep only latest 10 predictions
    if len(prediction_history) > 10:
        prediction_history.pop()

    return render_template(
        "index.html",
        prediction=result,
        confidence=confidence,
        history=prediction_history,
        total_news=TOTAL_NEWS,
        real_news=REAL_NEWS,
        fake_news=FAKE_NEWS,
        accuracy=ACCURACY
    )


if __name__ == "__main__":
    app.run(debug=True)