# SMS Spam Classifier

Classifies SMS messages as spam or not spam using TF-IDF features and
machine learning (scikit-learn).

## Results

Trained on the UCI SMS Spam Collection (5,574 messages), 80/20 split.

| Model | Accuracy |
|---|---|
| Naive Bayes | fill in after running |
| Logistic Regression | fill in after running |

## How it works

1. Load and label the dataset (spam = 1, ham = 0)
2. Convert text to TF-IDF features (unigrams + bigrams, stop words removed)
3. Train Naive Bayes and Logistic Regression
4. Print accuracy, confusion matrix and precision/recall
5. Save the better model to `model.joblib`

## Run it

```bash
pip install -r requirements.txt
python spam_classifier.py
python predict.py
```
