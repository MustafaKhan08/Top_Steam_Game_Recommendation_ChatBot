import re
import joblib
import nltk
import pandas as pd

from pathlib import Path
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import RegexpTokenizer
from sklearn.feature_extraction.text import TfidfVectorizer

# ==========================================
# DOWNLOAD NLTK RESOURCES
# ==========================================

nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)
nltk.download("omw-1.4", quiet=True)

# ==========================================
# PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_FILE = BASE_DIR / "data" / "cleaned_games.csv"

MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(exist_ok=True)

# ==========================================
# LOAD DATASET
# ==========================================

df = pd.read_csv(DATA_FILE)

print("=" * 50)
print("DATASET LOADED")
print("=" * 50)

# ==========================================
# CREATE TEXT CORPUS
# ==========================================

df["combined_features"] = (
    df["Name"].fillna("").astype(str)
    + " "
    + df["Primary_Genre"].fillna("").astype(str)
    + " "
    + df["All_Tags"].fillna("").astype(str)
)

# ==========================================
# NLP PREPROCESSING
# ==========================================

stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()
tokenizer = RegexpTokenizer(r"\w+")


def clean_text(text):
    text = str(text).lower()

    # Remove special characters
    text = re.sub(r"[^a-z0-9\s]", " ", text)

    # Tokenize
    tokens = tokenizer.tokenize(text)

    # Remove stopwords + lemmatize
    tokens = [
        lemmatizer.lemmatize(word)
        for word in tokens
        if word not in stop_words and len(word) > 1
    ]

    return " ".join(tokens)


print("\nPreprocessing text...")

df["processed_text"] = df["combined_features"].apply(clean_text)

# ==========================================
# TF-IDF VECTORIZATION
# ==========================================

print("Creating TF-IDF Matrix...")

vectorizer = TfidfVectorizer(
    max_features=10000,
    ngram_range=(1, 2)
)

tfidf_matrix = vectorizer.fit_transform(df["processed_text"])

# ==========================================
# SAVE MODELS
# ==========================================

joblib.dump(vectorizer, MODEL_DIR / "tfidf_vectorizer.pkl")
joblib.dump(tfidf_matrix, MODEL_DIR / "game_vectors.pkl")
joblib.dump(df, MODEL_DIR / "games_dataframe.pkl")

# ==========================================
# SUMMARY
# ==========================================

print("\nTraining Complete!")
print("-" * 50)
print(f"Games Processed : {len(df)}")
print(f"Vocabulary Size : {len(vectorizer.vocabulary_)}")

print("\nModels Saved Successfully:")

print("✔ tfidf_vectorizer.pkl")
print("✔ game_vectors.pkl")
print("✔ games_dataframe.pkl")

print("=" * 50)