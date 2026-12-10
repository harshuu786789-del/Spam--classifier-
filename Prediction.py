"""Type a message, get spam / not spam. Run spam_classifier.py first."""
import sys
from pathlib import Path

import joblib

MODEL_PATH = Path("model.joblib")

if not MODEL_PATH.exists():
    sys.exit("model.joblib not found. Run `python spam_classifier.py` first.")

model = joblib.load(MODEL_PATH)
print("Type a message (or 'quit' to exit).")

while True:
    try:
        text = input("\n> ").strip()
    except EOFError:
        break
    if text.lower() in {"quit", "exit", "q"}:
        break
    if not text:
        continue
    spam_prob = model.predict_proba([text])[0][1]
    label = "SPAM" if spam_prob >= 0.5 else "NOT SPAM"
    print(f"{label} (spam probability: {spam_prob:.1%})")
