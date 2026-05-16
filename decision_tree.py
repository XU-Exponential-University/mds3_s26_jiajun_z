#!/usr/bin/env python3
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

# 1. Load the dataset
df = pd.read_csv("review_features.csv")

# 2. Clean column names and labels by removing leading/trailing whitespaces
df.columns = df.columns.str.strip()
df["label"] = df["label"].astype(str).str.strip()

# 3. Print the first few rows and data types to inspect the data
print("=== Data Preview ===")
print(df.head())
print()
print("=== Data Types ===")
print(df.dtypes)
print()

# 4. Extract features (X) and target variable (y)
X = df[
    [
        "review_length",
        "positive_count",
        "negative_count",
        "contains_late",
        "contains_broken",
    ]
].astype(int)

y = df["label"]

# 5. Initialize and train the Decision Tree classifier
model = DecisionTreeClassifier()
model.fit(X, y)

print("=== Model Training Complete ===")
print(f"Training samples: {len(X)}")
print(f"Label classes: {model.classes_}")
print()

# 6. Make a prediction
# [review_length, positive_count, negative_count, contains_late, contains_broken]
sample = [[8, 2, 1, 0, 0]]
prediction = model.predict(sample)
print("=== Prediction Result ===")
print(f"Input features: review_length=8, positive_count=2, negative_count=1, contains_late=0, contains_broken=0")
print(f"Predicted label: {prediction[0]}")