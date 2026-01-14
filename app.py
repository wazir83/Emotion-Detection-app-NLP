import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import string
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score
from sklearn.linear_model import LogisticRegression
import pickle

# Load the dataset
print("Loading dataset...")
df = pd.read_csv('train.txt', sep=';', header=None, names=['text', 'emotion'])
print("\nDataFrame head after loading:")
print(df.head())

# Check for missing values
print("\nMissing values:")
print(df.isnull().sum())

# Map emotion labels to numerical values
unique_emotions = df['emotion'].unique()
emotion_numbers = {}
i = 0
for emo in unique_emotions:
    emotion_numbers[emo] = i
    i += 1

df['emotion'] = df['emotion'].map(emotion_numbers)

# Save emotion mapping for later use
with open('emotion_mapping.pkl', 'wb') as file:
    pickle.dump(emotion_numbers, file)
print("\nEmotion mapping saved:")
print(emotion_numbers)

print("\nDataFrame after emotion mapping:")
print(df.head())

# Convert text to lowercase
print("\nPreprocessing text...")
df['text'] = df['text'].apply(lambda x: x.lower())

# Define and apply a function to remove punctuation
def remove_punc(txt):
    return txt.translate(str.maketrans('', '', string.punctuation))

df['text'] = df['text'].apply(remove_punc)

# Define and apply a function to remove numbers
def remove_numbers(txt):
    new = ""
    for i in txt:
        if not i.isdigit():
            new = new + i
    return new

df['text'] = df['text'].apply(remove_numbers)

# Define and apply a function to remove emojis (non-ASCII characters)
def remove_emojis(txt):
    new = ""
    for i in txt:
        if i.isascii():
            new += i
    return new

df['text'] = df['text'].apply(remove_emojis)

# Download NLTK data packages
print("\nDownloading NLTK data...")
nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)

# Initialize English stopwords
stop_words = set(stopwords.words('english'))
stop_words.add('i')
stop_words.add('not')

print("\nText before stopword removal (example row 1):")
print(df.loc[1]['text'])

# Define and apply a function to remove stopwords
def remove(txt):
    words = txt.split()
    cleaned = []
    for i in words:
        if i not in stop_words:
            cleaned.append(i)
    return ' '.join(cleaned)

df['text'] = df['text'].apply(remove)

print("\nText after stopword removal (example row 1):")
print(df.loc[1]['text'])

print("\nDataFrame head after all text preprocessing:")
print(df.head())

# Split data into training and testing sets
print("\nSplitting data into train and test sets...")
X_train, X_test, y_train, y_test = train_test_split(
    df['text'], df['emotion'], test_size=0.20, random_state=42
)
print(f"Training samples: {len(X_train)}, Testing samples: {len(X_test)}")

# Train and evaluate Multinomial Naive Bayes with CountVectorizer (Bag-of-Words)
print("\n" + "="*60)
print("Training Multinomial Naive Bayes with CountVectorizer...")
print("="*60)
bow_vectorizer = CountVectorizer()
X_train_bow = bow_vectorizer.fit_transform(X_train)
X_test_bow = bow_vectorizer.transform(X_test)

nb_model = MultinomialNB()
nb_model.fit(X_train_bow, y_train)
pred_bow = nb_model.predict(X_test_bow)
bow_accuracy = accuracy_score(y_test, pred_bow)
print(f"\nAccuracy: {bow_accuracy:.4f}")

# Train Multinomial Naive Bayes with TfidfVectorizer
print("\n" + "="*60)
print("Training Multinomial Naive Bayes with TfidfVectorizer...")
print("="*60)
tfidf_vectorizer = TfidfVectorizer()
X_train_tfidf = tfidf_vectorizer.fit_transform(X_train)
X_test_tfidf = tfidf_vectorizer.transform(X_test)

nb2_model = MultinomialNB()
nb2_model.fit(X_train_tfidf, y_train)
y_pred = nb2_model.predict(X_test_tfidf)
tfidf_nb_accuracy = accuracy_score(y_test, y_pred)
print(f"\nAccuracy: {tfidf_nb_accuracy:.4f}")

# Initialize, train, make predictions, and print accuracy for Logistic Regression model
print("\n" + "="*60)
print("Training Logistic Regression model...")
print("="*60)
logistic_model = LogisticRegression(max_iter=1000)
logistic_model.fit(X_train_tfidf, y_train)
log_pred = logistic_model.predict(X_test_tfidf)
log_accuracy = accuracy_score(y_test, log_pred)
print(f"\nAccuracy: {log_accuracy:.4f}")

# Save the Logistic Regression model
print("\n" + "="*60)
print("Saving models and vectorizer...")
print("="*60)
with open('logistic_model.pkl', 'wb') as file:
    pickle.dump(logistic_model, file)
print("✓ Logistic Regression model saved as 'logistic_model.pkl'")

# IMPORTANT: Save the TfidfVectorizer for use in the Streamlit app
with open('tfidf_vectorizer.pkl', 'wb') as file:
    pickle.dump(tfidf_vectorizer, file)
print("✓ TfidfVectorizer saved as 'tfidf_vectorizer.pkl'")

print("✓ Emotion mapping saved as 'emotion_mapping.pkl'")

# Summary
print("\n" + "="*60)
print("TRAINING COMPLETE - SUMMARY")
print("="*60)
print(f"Model 1 - Naive Bayes (CountVectorizer):  {bow_accuracy:.4f}")
print(f"Model 2 - Naive Bayes (TfidfVectorizer):  {tfidf_nb_accuracy:.4f}")
print(f"Model 3 - Logistic Regression (TF-IDF):   {log_accuracy:.4f}")
print("\nFiles created:")
print("  - logistic_model.pkl")
print("  - tfidf_vectorizer.pkl")
print("  - emotion_mapping.pkl")
print("\nYou can now run: streamlit run app.py")
print("="*60)