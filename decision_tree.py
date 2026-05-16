#!/usr/bin/env python3
import os
import joblib
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

# 1. Load the dataset
df = pd.read_csv("review_features.csv")

# 2. Clean column names and labels by removing leading/trailing whitespaces
df.columns = df.columns.str.strip()
df["label"] = df["label"].astype(str).str.strip()

# Drop rows with invalid labels
df = df[df["label"].isin(["0", "1"])]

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

# 6. Save the trained model to the program folder
script_dir = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(script_dir, "decision_tree_model.pkl")
joblib.dump(model, model_path)
print("=== Model Saved ===")
print(f"Model saved to: {model_path}")
print()

# 7. Make a prediction
# [review_length, positive_count, negative_count, contains_late, contains_broken]
sample = [[8, 2, 1, 0, 0]]
prediction = model.predict(sample)
print("=== Prediction Result ===")
print(f"Input features: review_length=8, positive_count=2, negative_count=1, contains_late=0, contains_broken=0")
print(f"Predicted label: {prediction[0]} ({'Positive' if prediction[0] == '1' else 'Negative'})")