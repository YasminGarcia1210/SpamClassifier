import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report
import joblib
import os

# 1. Load Dataset
print("Loading dataset...")
try:
    # Try reading with different encodings as CSVs can be tricky
    df = pd.read_csv('data/spam.csv', encoding='latin-1')
except FileNotFoundError:
    print("Error: data/spam.csv not found. Please ensure the dataset is downloaded.")
    exit(1)

# The dataset usually has 'v1' as label and 'v2' as text
# Let's rename for clarity if those columns exist, otherwise assume first two
if 'v1' in df.columns and 'v2' in df.columns:
    df = df[['v1', 'v2']]
    df.columns = ['label', 'text']
else:
    # Fallback: take first two columns
    df = df.iloc[:, :2]
    df.columns = ['label', 'text']

print(f"Dataset loaded. Shape: {df.shape}")
print(df.head())

# 2. Preprocessing
# Convert labels to binary (optional, but good for some metrics)
# Ham = 0, Spam = 1
df['label_num'] = df['label'].map({'ham': 0, 'spam': 1})

# 3. Split Data
X_train, X_test, y_train, y_test = train_test_split(
    df['text'], df['label'], test_size=0.2, random_state=42
)

# 4. Vectorization
print("Vectorizing text...")
tfidf = TfidfVectorizer(stop_words='english', max_features=5000)
X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

# 5. Model Training
print("Training Naive Bayes model...")
model = MultinomialNB()
model.fit(X_train_tfidf, y_train)

# 6. Evaluation
print("Evaluating model...")
y_pred = model.predict(X_test_tfidf)
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy:.4f}")
print("Classification Report:")
print(classification_report(y_test, y_pred))

# 7. Save Model
print("Saving artifacts...")
if not os.path.exists('models'):
    os.makedirs('models')

joblib.dump(model, 'models/spam_classifier.pkl')
joblib.dump(tfidf, 'models/tfidf_vectorizer.pkl')
print("Model and vectorizer saved to 'models/' directory.")
