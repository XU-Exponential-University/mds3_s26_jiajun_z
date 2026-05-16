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

# Print header
print("review_id,review_length,positive_count,negative_count,contains_late,contains_broken,label")

# Initialize the CSV reader to read from standard input (stdin)
reader = csv.reader(sys.stdin)

for row in reader:
    # Skip incomplete rows
    if len(row) < 3:
        continue

    # Skip the header row if it contains "review_id"
    if row[0] == "review_id":
        continue

    # Unpack the row data
    review_id = row[0]
    text = row[1]
    label = row[2]

    # Tokenize the text to extract all words, converted to lowercase
    words = re.findall(r"[a-zA-Z]+", text.lower())

    # Calculate features based on the extracted words
    review_length   = len(words)
    positive_count  = sum(1 for word in words if word in positive_words)
    negative_count  = sum(1 for word in words if word in negative_words)
    contains_late   = 1 if "late"   in words else 0
    contains_broken = 1 if "broken" in words else 0

    # Output the results in CSV format
    print(f"{review_id},{review_length},{positive_count},{negative_count},{contains_late},{contains_broken},{label}")
