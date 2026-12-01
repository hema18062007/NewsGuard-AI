import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# ==========================================
# 1. LOAD DATASETS
# ==========================================

print("Loading datasets...")

fake = pd.read_csv("Fake.csv")
true = pd.read_csv("True.csv")

print("Fake articles:", len(fake))
print("Real articles:", len(true))


# ==========================================
# 2. ASSIGN LABELS
# ==========================================

fake["label"] = 0
true["label"] = 1

data = pd.concat([fake, true], axis=0)

# ==========================================
# 3. PREPARE TEXT
# ==========================================

data = data.dropna(subset=["title", "text"])

data["content"] = (
    data["title"].astype(str) + " " +
    data["text"].astype(str)
)

data = data[["content", "label"]]

# Shuffle the dataset
data = data.sample(
    frac=1,
    random_state=42
).reset_index(drop=True)

print("\nDataset distribution:")
print(data["label"].value_counts())

# ==========================================
# 4. SPLIT DATA
# ==========================================

X = data["content"]
y = data["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining articles:", len(X_train))
print("Testing articles:", len(X_test))

# ==========================================
# 5. TF-IDF VECTORIZATION
# ==========================================

print("\nConverting text into numerical features...")

vectorizer = TfidfVectorizer(
    stop_words="english",
    max_df=0.7
)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# ==========================================
# 6. TRAIN MODEL
# ==========================================

print("\nTraining Logistic Regression model...")

model = LogisticRegression(
    max_iter=1000,
    random_state=42
)

model.fit(X_train_tfidf, y_train)

# ==========================================
# 7. MODEL EVALUATION
# ==========================================

print("\nEvaluating model...")

predictions = model.predict(X_test_tfidf)

accuracy = accuracy_score(y_test, predictions)

print("\nMODEL ACCURACY:")
print(f"{accuracy * 100:.2f}%")

print("\nCLASSIFICATION REPORT:")
print(
    classification_report(
        y_test,
        predictions,
        target_names=["Fake News", "Real News"]
    )
)

print("\nCONFUSION MATRIX:")
print(confusion_matrix(y_test, predictions))

# ==========================================
# 8. TEST SAMPLE ARTICLES
# ==========================================

print("\nTesting sample articles...")

samples = [
    "NASA announced a new scientific research mission to study distant planets.",
    "Scientists have secretly discovered that chocolate milk makes humans invisible."
]

sample_features = vectorizer.transform(samples)
sample_predictions = model.predict(sample_features)

for article, prediction in zip(samples, sample_predictions):

    result = "Fake News" if prediction == 0 else "Real News"

    print("\nArticle:", article)
    print("Prediction:", result)

# ==========================================
# 9. SAVE MODEL V2
# ==========================================

joblib.dump(model, "fake_news_model_v2.pkl")
joblib.dump(vectorizer, "tfidf_vectorizer_v2.pkl")

print("\n================================")
print("MODEL V2 TRAINING COMPLETED!")
print("================================")

print("Saved: fake_news_model_v2.pkl")
print("Saved: tfidf_vectorizer_v2.pkl")