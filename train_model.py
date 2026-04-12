import pandas as pd
import joblib
import re

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report

from sklearn.svm import LinearSVC

# -------------------------------
# Load datasets
# -------------------------------
bbc = pd.read_csv("fakenews/bbc-text.csv", encoding="latin1")
fake = pd.read_csv("fakenews/fake_news_dataset.csv", encoding="latin1")

# -------------------------------
# Process BBC (REAL)
# -------------------------------
bbc["title"] = ""
bbc["label"] = 0
bbc = bbc[["title", "text", "label"]]

# -------------------------------
# Process Fake Dataset
# -------------------------------
fake = fake.rename(columns={
    "content": "text",
    "article": "text",
    "news": "text",
    "headline": "title"
})

if "text" not in fake.columns:
    raise ValueError("❌ 'text' column missing in fake dataset")

if "title" not in fake.columns:
    fake["title"] = ""

# Label handling
if "label" not in fake.columns:
    if "class" in fake.columns:
        fake = fake.rename(columns={"class": "label"})
    else:
        fake["label"] = 1

fake = fake[["title", "text", "label"]]

# 🔥 Force FAKE label = 1
fake["label"] = 1

# -------------------------------
# Clean text (light cleaning)
# -------------------------------
def clean_text(text):
    text = str(text)
    text = re.sub(r"http\S+", "", text)
    return text.lower()

bbc["text"] = bbc["text"].fillna("").apply(clean_text)
fake["text"] = fake["text"].fillna("").apply(clean_text)

bbc["title"] = bbc["title"].fillna("").apply(clean_text)
fake["title"] = fake["title"].fillna("").apply(clean_text)

# Remove very long noisy fake text
fake = fake[fake["text"].str.len() < 2000]

# -------------------------------
# 🔥 Dynamic Balancing (FIXED)
# -------------------------------
min_size = min(len(bbc), len(fake))

bbc = bbc.sample(n=min_size, random_state=42)
fake = fake.sample(n=min_size, random_state=42)

# Combine
df = pd.concat([bbc, fake])
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

print("\nDataset Balance:")
print(df["label"].value_counts())

# -------------------------------
# Features
# -------------------------------
X = df["title"] + " " + df["text"]
y = df["label"]

# -------------------------------
# TF-IDF (FIXED FEATURES)
# -------------------------------
tfidf = TfidfVectorizer(
    stop_words="english",
    max_features=5000,
    ngram_range=(1, 2),
    sublinear_tf=True   # 🔥 KEY FIX
)

X_tfidf = tfidf.fit_transform(X)

# -------------------------------
# Train-Test Split
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X_tfidf, y, test_size=0.2, random_state=42
)

# -------------------------------
# Model (FIXED)
# -------------------------------
model = LinearSVC(class_weight="balanced", dual=False)

print("\n🔹 Training Model...")
model.fit(X_train, y_train)

# -------------------------------
# Evaluation
# -------------------------------
y_pred = model.predict(X_test)

print("\nAccuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

print("\nPrediction Distribution:")
print(pd.Series(y_pred).value_counts())

# -------------------------------
# Save model
# -------------------------------
joblib.dump(model, "model.pkl")
joblib.dump(tfidf, "tfidf.pkl")

print("\n✅ Model Saved Successfully!")