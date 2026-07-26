import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# -----------------------------
# READ DATA
# -----------------------------
df = pd.read_csv("spam.csv", encoding="latin-1")

print(df.head())

# -----------------------------
# FEATURES AND TARGET
# -----------------------------
X = df["Message"]
y = df["Category"]

# Convert labels to numbers
y = y.map({"ham": 0, "spam": 1})

# -----------------------------
# VECTORIZATION
# -----------------------------
vectorizer = CountVectorizer()

X = vectorizer.fit_transform(X)

# -----------------------------
# TRAIN TEST SPLIT
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# -----------------------------
# TRAIN MODEL
# -----------------------------
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# -----------------------------
# TEST MODEL
# -----------------------------
y_pred = model.predict(X_test)

print("\nAccuracy:", accuracy_score(y_test, y_pred))

print("\nClassification Report")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix")
print(confusion_matrix(y_test, y_pred))

# -----------------------------
# SPAM DETECTOR TOOL
# -----------------------------
print("\n==============================")
print("      SPAM DETECTOR")
print("==============================")

while True:

    message = input("\nEnter a message (type 'exit' to quit): ")

    if message.lower() == "exit":
        print("Goodbye!")
        break

    message_vector = vectorizer.transform([message])

    prediction = model.predict(message_vector)[0]
    confidence = model.predict_proba(message_vector).max() * 100

    if prediction == 1:
        print(f"\n🚨 SPAM ({confidence:.2f}% confidence)")
    else:
        print(f"\n✅ NOT SPAM ({confidence:.2f}% confidence)")