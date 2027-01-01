"""
Day 85: Bag of Words and TF-IDF
100 Days of Machine Learning - original practice code by Pururaj Chauhan.
Reference fork: https://github.com/Pururajchauhan/100-days-of-machine-learning
(original course material belongs to its original author; this code is my own)
"""

import numpy as np

rng = np.random.default_rng(85)
# Synthetic data: study hours + attendance -> pass (1) or fail (0)
hours = rng.uniform(0, 10, 80)
attendance = rng.uniform(40, 100, 80)
score = 0.55 * hours + 0.045 * attendance - 5.2
y = (score + rng.normal(0, 0.7, 80) > 0).astype(int)

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

prob = sigmoid(score)
pred = (prob >= 0.5).astype(int)
tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
fn = int(((pred == 0) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
precision = tp / (tp + fp) if tp + fp else 0
recall = tp / (tp + fn) if tp + fn else 0

print("Topic: Bag of Words and TF-IDF")
print(f"TP={tp} FP={fp} FN={fn} TN={tn}")
print(f"Accuracy={(tp + tn) / len(y):.3f} Precision={precision:.3f} Recall={recall:.3f}")
print("Example probabilities:", prob[:5].round(3))
