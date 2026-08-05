import pandas as pd
import re
import pickle

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.naive_bayes import MultinomialNB

# Load data
fake = pd.read_csv("Fake.csv")
true = pd.read_csv("True.csv")

# Add labels
fake['label'] = 0   # Fake
true['label'] = 1   # Real

# Combine datasets
df = pd.concat([fake, true])

# Shuffle data
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

# Combine title and text
df['content'] = df['title'] + " " + df['text']

# Clean text
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z]', ' ', text)
    return text

df['content'] = df['content'].apply(clean_text)

# Remove very small/noisy text
df = df[df['content'].str.len() > 50]

# Vectorization (IMPROVED)
vectorizer = TfidfVectorizer(
    stop_words='english',
    max_features=20000,
    ngram_range=(1,2)
)

X = vectorizer.fit_transform(df['content'])
y = df['label']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Model (IMPROVED)
model = MultinomialNB()
model.fit(X_train, y_train)

# Accuracy check
y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))

# Save model and vectorizer
pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(vectorizer, open("vectorizer.pkl", "wb"))

print("Model trained successfully!")