import re
import joblib
import numpy as np

from pathlib import Path
from rapidfuzz import process, fuzz
from sklearn.metrics.pairwise import cosine_similarity

# ==========================================
# PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_DIR = BASE_DIR / "models"

# ==========================================
# LOAD MODELS
# ==========================================

print("Loading recommendation models...")

vectorizer = joblib.load(MODEL_DIR / "tfidf_vectorizer.pkl")
tfidf_matrix = joblib.load(MODEL_DIR / "game_vectors.pkl")
games_df = joblib.load(MODEL_DIR / "games_dataframe.pkl")

print("Models Loaded Successfully!")

# ==========================================
# GAME ALIASES
# ==========================================

ALIASES = {
    "gta": "grand theft auto",
    "gta v": "grand theft auto v",
    "gta 5": "grand theft auto v",
    "rdr2": "red dead redemption 2",
    "cs2": "counter strike 2",
    "cs": "counter strike",
    "pubg": "pubg: battlegrounds",
    "cod": "call of duty",
    "gow": "god of war",
    "fh5": "forza horizon 5",
    "elden": "elden ring",
    "dbd": "dead by daylight"
}

# ==========================================
# QUERY PREPROCESSING
# ==========================================

def preprocess_query(query):
    query = query.lower().strip()

    for alias, actual in ALIASES.items():
        query = query.replace(alias, actual)

    query = re.sub(r"[^a-z0-9\s]", " ", query)

    return query


# ==========================================
# FUZZY MATCH
# ==========================================

def fuzzy_correct(query):

    game_names = games_df["Name"].tolist()

    match = process.extractOne(
        query,
        game_names,
        scorer=fuzz.token_sort_ratio
    )

    if match is None:
        return query

    matched_name, score, _ = match

    if score >= 85:
        return matched_name.lower()

    return query


# ==========================================
# RECOMMENDATION FUNCTION
# ==========================================

def recommend_games(query, top_n=5):

    query = preprocess_query(query)

    query = fuzzy_correct(query)

    query_vector = vectorizer.transform([query])

    similarity = cosine_similarity(
        query_vector,
        tfidf_matrix
    ).flatten()

    top_indices = similarity.argsort()[::-1]

    recommendations = []

    for idx in top_indices:

        if similarity[idx] <= 0:
            continue

        game = games_df.iloc[idx]

        recommendations.append({
    "Name": game["Name"],
    "Genre": game["Primary_Genre"],
    "Review": game["Review_Score_Pct"],
    "Price": game["Price_USD"],
    "Similarity": round(float(similarity[idx]), 3),

    "Release_Date": game["Release_Date"],
    "Discount": game["Discount_Pct"],
    "Tags": game["All_Tags"],
    "Reviews": game["Total_Reviews"],
    "Owners": game["Estimated_Owners"],
    "PeakPlayers": game["24h_Peak_Players"]
})

        if len(recommendations) == top_n:
            break

    return recommendations


# ==========================================
# TEST
# ==========================================

if __name__ == "__main__":

    print("\nRecommendation Engine Ready!\n")

    while True:

        query = input("Search Game (or type exit): ")

        if query.lower() == "exit":
            break

        results = recommend_games(query)

        if not results:
            print("\nNo games found.\n")
            continue

        print("\nTop Recommendations:\n")

        for i, game in enumerate(results, start=1):

            print(f"{i}. {game['Name']}")
            print(f"   Genre : {game['Genre']}")
            print(f"   Review Score : {game['Review']}%")
            print(f"   Price : ${game['Price']}")
            print(f"   Similarity : {game['Similarity']}")
            print("-" * 45)