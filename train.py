import pandas as pd
from preprocess import clean_text
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score
import pickle
import os

# Load dataset
df = pd.read_csv("data/dataset.csv")

# Clean text
df["clean_text"] = df["text"].apply(clean_text)

# TF-IDF
tfidf = TfidfVectorizer(max_features=5000)
X = tfidf.fit_transform(df["clean_text"])
y = df["label"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Models
nb_model = MultinomialNB()
lr_model = LogisticRegression(max_iter=1000)

# Train models
nb_model.fit(X_train, y_train)
lr_model.fit(X_train, y_train)

# Evaluate accuracy
nb_acc = accuracy_score(y_test, nb_model.predict(X_test))
lr_acc = accuracy_score(y_test, lr_model.predict(X_test))

# Print accuracy CLEARLY ✅
print("📊 Model Accuracy Results")
print(f"Naive Bayes Accuracy        : {nb_acc * 100:.2f}%")
print(f"Logistic Regression Accuracy: {lr_acc * 100:.2f}%")

# Save models & vectorizer
os.makedirs("models", exist_ok=True)
pickle.dump(nb_model, open("models/nb_model.pkl", "wb"))
pickle.dump(lr_model, open("models/lr_model.pkl", "wb"))
pickle.dump(tfidf, open("models/tfidf.pkl", "wb"))

# Save results
results_df = pd.DataFrame({
    "Model": ["Naive Bayes (Baseline)", "Logistic Regression (Main)"],
    "Accuracy": [nb_acc, lr_acc]
})
results_df.to_csv("models/model_results.csv", index=False)

print("✅ Models trained & saved successfully")
