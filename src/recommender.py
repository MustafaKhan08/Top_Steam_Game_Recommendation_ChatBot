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
# CHATBOT INTENT DETECTION
# ==========================================

def extract_game_name(message):
    """
    Extract game name from conversational sentences.
    """

    message = message.lower().strip()

    patterns = [
        "recommend games like",
        "recommend game like",
        "games like",
        "game like",
        "similar to",
        "recommend",
        "suggest",
        "show me",
        "i like",
        "find games like"
    ]

    for pattern in patterns:
        if pattern in message:
            message = message.replace(pattern, "").strip()

    return message  

# ==========================================
# EXTRACT MULTIPLE GAMES FOR COMPARISON
# ==========================================

def extract_compare_games(message):

    message = message.lower().strip()

    # Remove "compare" if present
    message = re.sub(r"^\s*compare\s+", "", message)

    # Split on commas, vs, versus, and
    games = re.split(r"\s*(?:,|vs\.?|versus|and)\s*", message)

    # Remove blanks
    games = [g.strip() for g in games if g.strip()]

    # Remove duplicates
    unique = []

    for game in games:
        if game not in unique:
            unique.append(game)

    return unique[:10]

# ==========================================
# QUERY PREPROCESSING
# ==========================================

def preprocess_query(query):
    query = query.lower().strip()

    # Replace longer aliases first
    for alias in sorted(ALIASES.keys(), key=len, reverse=True):
        query = query.replace(alias, ALIASES[alias])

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

    query = extract_game_name(query)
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
# MULTI GAME COMPARISON
# ==========================================

def compare_games(game_list):

    comparison = []
    used_games = set()

    for game in game_list:

        game = preprocess_query(game)
        game = fuzzy_correct(game)

        # 👇 Replace only this matching section
        normalized_query = re.sub(r"[^a-z0-9]", "", game.lower())

        row = games_df[
            games_df["Name"].apply(
                lambda x: re.sub(r"[^a-z0-9]", "", str(x).lower()) == normalized_query
            )
        ]

        if row.empty:

            row = games_df[
                games_df["Name"].apply(
                    lambda x: normalized_query in re.sub(r"[^a-z0-9]", "", str(x).lower())
                )
            ]

        if row.empty:
            continue

        row = row.iloc[0]

        if row["Name"] in used_games:
            continue

        used_games.add(row["Name"])

        comparison.append({
            "Name": row["Name"],
            "Genre": row["Primary_Genre"],
            "Price": row["Price_USD"],
            "Review": row["Review_Score_Pct"],
            "Owners": row["Estimated_Owners"],
            "PeakPlayers": row["24h_Peak_Players"],
            "Release_Date": row["Release_Date"],
            "Discount": row["Discount_Pct"],
            "Reviews": row["Total_Reviews"],
            "Tags": row["All_Tags"]
        })

    return comparison

# ==========================================
# TOP GAMES
# ==========================================

def get_top_games(top_n=5):

    top_df = games_df.copy()

    top_df["Ranking_Score"] = (
        top_df["Review_Score_Pct"] * 0.5 +
        top_df["Total_Reviews"] * 0.0002 +
        top_df["24h_Peak_Players"] * 0.001 +
        top_df["Estimated_Owners"] * 0.000001
    )

    top_df = top_df.sort_values(
        by="Ranking_Score",
        ascending=False
    )

    recommendations = []

    for _, game in top_df.head(top_n).iterrows():

        recommendations.append({
            "Name": game["Name"],
            "Genre": game["Primary_Genre"],
            "Review": game["Review_Score_Pct"],
            "Price": game["Price_USD"],
            "Similarity": 1.0,
            "Release_Date": game["Release_Date"],
            "Discount": game["Discount_Pct"],
            "Tags": game["All_Tags"],
            "Reviews": game["Total_Reviews"],
            "Owners": game["Estimated_Owners"],
            "PeakPlayers": game["24h_Peak_Players"]
        })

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