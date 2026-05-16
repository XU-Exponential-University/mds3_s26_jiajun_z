#!/usr/bin/env python3
import csv
import re
import sys

# Define sets of positive and negative words for feature extraction
positive_words = {
    "excellent",
    "good",
    "great",
    "fast",
    "happy",
    "perfect",
    "quality",
}

negative_words = {"bad", "late", "broken", "poor", "slow", "angry"}

# Column indices in Books_rating.csv:
# 0:Id, 1:Title, 2:Price, 3:User_id, 4:profileName,
# 5:review/helpfulness, 6:review/score, 7:review/time,
# 8:review/summary, 9:review/text

# Print header
print("review_id,review_length,positive_count,negative_count,contains_late,contains_broken,label")

# Initialize the CSV reader to read from standard input (stdin)
reader = csv.reader(sys.stdin)

for row in reader:
    # Skip incomplete rows (need at least 10 columns)
    if len(row) < 10:
        continue

    # Skip the header row
    if row[0] == "Id":
        continue

    # Unpack the relevant columns
    review_id = row[0]
    text      = row[9]   # review/text
    score     = row[6]   # review/score (1.0 - 5.0)

    # --- Data Cleaning ---
    # Skip rows with empty text or score
    if not text.strip() or not score.strip():
        continue

    # Convert score to float, skip invalid values
    try:
        score_val = float(score)
    except ValueError:
        continue

    # Only keep scores in valid range 1.0 - 5.0
    if score_val < 1.0 or score_val > 5.0:
        continue

    # Convert score to binary label: positive (1) or negative (0)
    # score >= 4 → positive, score <= 2 → negative, score == 3 → skip
    if score_val >= 4.0:
        label = 1
    elif score_val <= 2.0:
        label = 0
    else:
        continue  # skip neutral reviews (score == 3)

    # Tokenize the text to extract all words, converted to lowercase
    words = re.findall(r"[a-zA-Z]+", text.lower())

    # Skip reviews with no words
    if not words:
        continue

    # Calculate features based on the extracted words
    review_length   = len(words)
    positive_count  = sum(1 for word in words if word in positive_words)
    negative_count  = sum(1 for word in words if word in negative_words)
    contains_late   = 1 if "late"   in words else 0
    contains_broken = 1 if "broken" in words else 0

    # Output the results in CSV format
    print(f"{review_id},{review_length},{positive_count},{negative_count},{contains_late},{contains_broken},{label}")
