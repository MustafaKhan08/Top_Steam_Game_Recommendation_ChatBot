import streamlit as st
import pandas as pd
from src.recommender import (
    recommend_games,
    compare_games,
    extract_compare_games,
    get_top_games
)

# ==========================================
# PAGE CONFIG
# ==========================================

st.set_page_config(
    page_title="Steam Game Recommendation System",
    page_icon="🎮",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# HELPER FUNCTIONS
# ==========================================

def format_price(price):
    try:
        price = float(price)
        if price == 0:
            return "FREE"
        return f"${price:.2f}"
    except:
        return str(price)


def format_number(value):
    try:
        return f"{int(float(value)):,}"
    except:
        return str(value)


def format_review(review):
    try:
        return f"{int(float(review))}%"
    except:
        return str(review)


def format_discount(discount):
    try:
        discount = float(discount)
        if discount <= 0:
            return "No Discount"
        return f"{int(discount)}%"
    except:
        return str(discount)


def split_tags(tags):

    if not tags:
        return []

    tags = str(tags)

    if ";" in tags:
        return [t.strip() for t in tags.split(";")[:8]]

    if "," in tags:
        return [t.strip() for t in tags.split(",")[:8]]

    return [tags]


def genre_icon(genre):

    genre = str(genre).lower()

    if "action" in genre:
        return "🎮"

    if "racing" in genre:
        return "🏎️"

    if "sports" in genre:
        return "⚽"

    if "horror" in genre:
        return "👻"

    if "rpg" in genre:
        return "⚔️"

    if "strategy" in genre:
        return "🧠"

    if "simulation" in genre:
        return "🛠️"

    if "adventure" in genre:
        return "🗺️"

    if "puzzle" in genre:
        return "🧩"

    return "🎮"

# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""

<style>

/* Google Font */

@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;500;600;700&display=swap');

html,
body,
[class*="css"]{

font-family:'Poppins',sans-serif;

}

/* Background */

.stApp{

background:
linear-gradient(
135deg,
#0B1120 0%,
#111827 40%,
#1E293B 100%);

color:white;

}

/* Hide Streamlit */

#MainMenu{
visibility:hidden;
}

header{
visibility:hidden;
}

footer{
visibility:hidden;
}

/* Hero */

.hero{

padding:40px;

border-radius:20px;

background:
linear-gradient(
135deg,
#2563EB,
#4338CA);

box-shadow:
0 15px 35px rgba(0,0,0,.35);

margin-bottom:35px;

}

.hero h1{

font-size:48px;

font-weight:700;

margin-bottom:10px;

}

.hero p{

font-size:18px;

opacity:.9;

line-height:1.7;

}

/* Search */

.stTextInput input{

background:#1F2937;

color:white;

border:2px solid #3B82F6;

border-radius:14px;

padding:16px;

font-size:18px;

}

.stButton>button{

background:
linear-gradient(
90deg,
#2563EB,
#4F46E5);

color:white;

font-size:18px;

font-weight:600;

border:none;

border-radius:14px;

padding:14px;

width:100%;

transition:.3s;

}

.stButton>button:hover{

transform:translateY(-3px);

box-shadow:
0 10px 25px rgba(37,99,235,.4);

}

/* Recommendation Card */

.game-card{

background:#1E293B;

padding:25px;

border-radius:20px;

border:1px solid rgba(255,255,255,.08);

margin-bottom:25px;

transition:.3s;

}

.game-card:hover{

transform:translateY(-6px);

box-shadow:
0 15px 35px rgba(0,0,0,.35);

}

.game-title{

font-size:30px;

font-weight:700;

color:white;

margin-bottom:10px;

}

.genre{

display:inline-block;

background:#2563EB;

padding:7px 16px;

border-radius:30px;

font-size:14px;

font-weight:500;

margin-bottom:20px;

}

.metric-grid{

display:grid;

grid-template-columns:repeat(2,1fr);

gap:12px;

margin-top:15px;

margin-bottom:20px;

}

.metric{

background:#111827;

padding:14px;

border-radius:12px;

border:1px solid rgba(255,255,255,.05);

}

.metric-title{

font-size:13px;

color:#9CA3AF;

margin-bottom:5px;

}

.metric-value{

font-size:18px;

font-weight:600;

color:white;

}

/* Tags */

.tag-container{

margin-top:15px;

margin-bottom:20px;

}

.tag{

display:inline-block;

background:#0F766E;

color:white;

padding:6px 12px;

border-radius:20px;

font-size:12px;

margin:4px;

font-weight:500;

}

/* Similarity */

.progress-bg{

height:12px;

background:#374151;

border-radius:30px;

overflow:hidden;

margin-top:10px;

}

.progress-fill{

height:12px;

background:linear-gradient(
90deg,
#22C55E,
#10B981);

border-radius:30px;

}

/* Sidebar */

section[data-testid="stSidebar"]{

background:#111827;

}

.sidebar-title{

font-size:22px;

font-weight:700;

color:white;

}

.footer{

margin-top:50px;

text-align:center;

opacity:.75;

font-size:14px;

}

hr{

border:1px solid #374151;

}

</style>

""", unsafe_allow_html=True)

# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.markdown(
        """
        <div class="sidebar-title">
        🎮 Steam AI
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("---")

    st.subheader("🔥 Popular Searches")

    st.write("🎮 GTA V")
    st.write("🤠 Red Dead Redemption 2")
    st.write("💍 Elden Ring")
    st.write("🏎 Racing")
    st.write("👻 Horror")
    st.write("🌍 Open World")
    st.write("⚔ RPG")
    st.write("👥 Multiplayer")

    st.markdown("---")

    st.subheader("⚙ Powered By")

    st.write("✅ TF-IDF")
    st.write("✅ Cosine Similarity")
    st.write("✅ RapidFuzz")
    st.write("✅ Scikit-Learn")

    st.markdown("---")

    st.info(
        "💡 Search using a game title, genre, or keywords like "
        "**Open World**, **Horror**, **Racing**, or **Multiplayer**."
    )

# ==========================================
# HERO SECTION
# ==========================================

st.markdown(
"""
<div class="hero">

<h1>🎮 Steam Game Recommendation System</h1>

<p>

Find your next favourite game using an AI-powered recommendation engine.

<br><br>

🎯 Search by Game Name &nbsp;&nbsp;&nbsp;
🏷 Genre &nbsp;&nbsp;&nbsp;
⚡ Tags &nbsp;&nbsp;&nbsp;
🤖 Smart Recommendations

</p>

</div>
""",
unsafe_allow_html=True
)

# ==========================================
# SEARCH
# ==========================================

query = st.text_input(
    "🔍 Search Games",
    placeholder="Example: GTA V, Horror, Racing, Open World, RPG..."
)

search = st.button("🚀 Recommend Games")

top_n = st.slider(
    "🎯 Number of Recommendations",
    min_value=1,
    max_value=10,
    value=5,
    step=1
)

# ==========================================
# RESULTS
# ==========================================

if search:

    if query.strip() == "":

        st.warning("⚠ Please enter a game name or some keywords.")

    else:

        # ==========================
        # COMPARISON MODE
        # ==========================

        compare_list = extract_compare_games(query)

        if len(compare_list) >= 2:

            with st.spinner("Comparing games..."):

                compared_games = compare_games(compare_list)

            if len(compared_games) == 0:

                st.error("❌ No matching games found.")

            else:

                st.success(f"Comparing {len(compared_games)} game(s)")

                comparison_data = []

                for game in compared_games:

                    comparison_data.append({

                        "Game": game["Name"],

                        "Genre": game["Genre"],

                        "Price": format_price(game["Price"]),

                        "Review": format_review(game["Review"]),

                        "Discount": format_discount(game["Discount"]),

                        "Release": game["Release_Date"],

                        "Owners": str(game["Owners"]),

                        "Peak Players": format_number(game["PeakPlayers"]),

                        "Reviews": format_number(game["Reviews"]),

                        "Tags": game["Tags"]

                    })

                comparison_df = pd.DataFrame(comparison_data)

                st.markdown("## 🎮 Game Comparison")

                st.dataframe(
                    comparison_df,
                    use_container_width=True,
                    hide_index=True,
                )

        # ==========================
        # RECOMMENDATION MODE
        # ==========================

        else:

            message = query.lower()

            TOP_KEYWORDS = [
                "top",
                "best",
                "popular",
                "highest rated",
                "good"
            ]

            with st.spinner("Searching Steam library..."):

                if any(word in message for word in TOP_KEYWORDS) and "game" in message:
                    results = get_top_games(top_n)
                else:
                    results = recommend_games(query, top_n)

            if len(results) == 0:

                st.error("❌ No matching games found.")

            else:

                st.success(f"Found {len(results)} recommendation(s)!")

                st.markdown("<br>", unsafe_allow_html=True)

                for game in results:

                    similarity = int(game.get("Similarity", 1.0) * 100)

                    price = format_price(game["Price"])

                    review = format_review(game["Review"])

                    discount = format_discount(game["Discount"])

                    reviews = format_number(game["Reviews"])

                    peak = format_number(game["PeakPlayers"])

                    owners = str(game["Owners"])

                    tags = split_tags(game["Tags"])

                    tag_html = ""

                    for tag in tags:

                        if tag.strip():

                            tag_html += f'<span class="tag">{tag}</span>'

                    st.markdown(
                        f"""
<div class="game-card">

<div class="game-title">
🎮 {game["Name"]}
</div>

<div class="genre">
{genre_icon(game["Genre"])} {game["Genre"]}
</div>
<div class="metric-grid">

<div class="metric">
<div class="metric-title">
⭐ Review Score
</div>
<div class="metric-value">
{review}
</div>
</div>

<div class="metric">
<div class="metric-title">
💰 Price
</div>
<div class="metric-value">
{price}
</div>
</div>

<div class="metric">
<div class="metric-title">
🔥 Discount
</div>
<div class="metric-value">
{discount}
</div>
</div>

<div class="metric">
<div class="metric-title">
📅 Release Date
</div>
<div class="metric-value">
{game["Release_Date"]}
</div>
</div>

<div class="metric">
<div class="metric-title">
👥 Total Reviews
</div>
<div class="metric-value">
{reviews}
</div>
</div>

<div class="metric">
<div class="metric-title">
👑 Estimated Owners
</div>
<div class="metric-value">
{owners}
</div>
</div>

<div class="metric">
<div class="metric-title">
🔥 Peak Players (24h)
</div>
<div class="metric-value">
{peak}
</div>
</div>

<div class="metric">
<div class="metric-title">
🎯 Similarity
</div>
<div class="metric-value">
{similarity}%
</div>
</div>

</div>

<div class="tag-container">

<b>🏷️ Tags</b>

<br><br>

{tag_html}

</div>

<div class="progress-bg">

<div
class="progress-fill"
style="width:{similarity}%;">

</div>

</div>

</div>

                        """,
                        unsafe_allow_html=True,
                    )

# ==========================================
# FOOTER
# ==========================================

st.markdown("<br><br>", unsafe_allow_html=True)

st.markdown(
"""
<div class="footer">

<hr>

<p>

🎮 Steam Game Recommendation System

<br><br>

Built with ❤️ using

<b>Streamlit</b> •
<b>Scikit-Learn</b> •
<b>TF-IDF</b> •
<b>Cosine Similarity</b> •
<b>RapidFuzz</b>

</p>

</div>
""",
unsafe_allow_html=True
)