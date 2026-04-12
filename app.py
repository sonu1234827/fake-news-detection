from flask import Flask, request, render_template, jsonify
import pickle
import os

app = Flask(__name__)

# Load model
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model = pickle.load(open(os.path.join(BASE_DIR, "model.pkl"), "rb"))
tfidf = pickle.load(open(os.path.join(BASE_DIR, "tfidf.pkl"), "rb"))

# Global stats
stats = {"total": 0, "real": 0, "fake": 0}
history = []

# Explanation
def generate_explanation(text):
    suspicious_words = ["shocking", "secret", "breaking", "viral", "banned"]
    found = [w for w in suspicious_words if w in text.lower()]
    return f"⚠️ Suspicious words: {', '.join(found)}" if found else "✅ No strong suspicious patterns detected"

# Category
def detect_category(text):
    text = text.lower()
    if "government" in text: return "Politics"
    if "match" in text: return "Sports"
    if "technology" in text or "ai" in text: return "Technology"
    if "movie" in text: return "Entertainment"
    if "market" in text: return "Business"
    return "General"

@app.route("/", methods=["GET", "POST"])
def home():
    prediction = ""
    probability = None
    risk_level = ""
    category = ""
    word_count = 0
    explanation = ""

    if request.method == "POST":
        news = request.form.get("news", "").strip()

        if news:
            word_count = len(news.split())
            vector = tfidf.transform([news])
            result = model.predict(vector)[0]

            try:
                prob = abs(model.decision_function(vector)[0]) * 100
                probability = min(round(prob, 2), 100)   # 🔥 FIXED
            except:
                probability = None

            if result == 1:
                prediction = "🟢 Real News"
                stats["real"] += 1
            else:
                prediction = "🔴 Fake News"
                stats["fake"] += 1

            stats["total"] += 1

            if probability:
                if probability > 70: risk_level = "HIGH ⚠️"
                elif probability > 40: risk_level = "MEDIUM ⚡"
                else: risk_level = "LOW ✅"

            category = detect_category(news)
            explanation = generate_explanation(news)

            history.append({
                "text": news[:60],
                "result": prediction
            })

    return render_template(
        "index.html",
        prediction=prediction,
        probability=probability,
        risk_level=risk_level,
        category=category,
        word_count=word_count,
        explanation=explanation
    )

@app.route("/stats")
def stats_api():
    return jsonify({
        "total": stats["total"],
        "real": stats["real"],
        "fake": stats["fake"],
        "history": history[-5:]
    })

if __name__ == "__main__":
    app.run(debug=True)