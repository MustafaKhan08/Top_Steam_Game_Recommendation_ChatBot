# 🎮 Steam Game Recommendation Chatbot

An AI-powered Steam Game Recommendation Chatbot that recommends similar games based on user input using Natural Language Processing (NLP). The project utilizes **TF-IDF Vectorization**, **Cosine Similarity**, and **RapidFuzz** to provide accurate game recommendations from a Steam games dataset.

---

## 📖 Project Overview

Choosing a game from thousands of available titles on Steam can be overwhelming. This project helps users discover games similar to the ones they already enjoy.

The chatbot allows users to search using:

- Game names
- Game genres
- Tags
- Common aliases (e.g., GTA 5, RDR2, CS2, PUBG)
- Misspelled game names

It then recommends the most relevant games based on textual similarity.

---

## ✨ Features

- 🎮 Search games by name
- 🔍 Supports fuzzy search for misspelled game names
- 🎯 Alias recognition (GTA 5, RDR2, CS2, PUBG, etc.)
- 🤖 TF-IDF based recommendation engine
- 📊 Cosine Similarity for ranking recommendations
- 💻 Interactive Streamlit web interface
- 🌙 Modern Steam-inspired dark UI
- 📌 Displays:
  - Genre
  - Price
  - Discount
  - Review Score
  - Release Date
  - Total Reviews
  - Estimated Owners
  - Peak Players
  - Game Tags
  - Similarity Score

---

## 🛠 Technologies Used

### Programming Language

- Python 3

### Libraries

- Streamlit
- Pandas
- NumPy
- Scikit-learn
- RapidFuzz
- Joblib

---

## 🧠 Machine Learning & NLP Techniques

- TF-IDF Vectorization
- Cosine Similarity
- Text Preprocessing
- Fuzzy String Matching (RapidFuzz)

---

## 📂 Project Structure

```text
Top_Steam_Game_Recommendation_Chatbot/
│
├── app.py
├── data/
│   ├── steam_games_2026.csv
│   └── cleaned_games.csv
│
├── models/
│   ├── tfidf_vectorizer.pkl
│   ├── game_vectors.pkl
│   └── games_dataframe.pkl
│
├── src/
│   ├── cleaning.py
│   ├── preprocessing.py
│   └── recommender.py
│
└── requirements.txt
```

---

## ⚙ Installation

### 1. Clone the repository

```bash
git clone https://github.com/yourusername/Top_Steam_Game_Recommendation_Chatbot.git
```

### 2. Navigate to the project

```bash
cd Top_Steam_Game_Recommendation_Chatbot
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

---

## ▶ Running the Application

Run the Streamlit app:

```bash
streamlit run app.py
```

The application will open automatically in your web browser.

---

## 📊 Dataset

The recommendation system is built using a Steam games dataset containing information such as:

- Game Name
- Genre
- Tags
- Price
- Discount
- Review Score
- Total Reviews
- Estimated Owners
- Peak Players
- Release Date

---

## 🔍 Recommendation Workflow

1. User enters a game name or keyword.
2. Alias mapping is applied (if applicable).
3. RapidFuzz corrects misspelled inputs.
4. Input text is converted using TF-IDF.
5. Cosine Similarity compares the input with all games.
6. Top matching games are displayed with detailed information.

---

## 📸 Screenshots

Add screenshots of:

- Home page
- Search results
- Recommendation cards

Example:

```
screenshots/
├── homepage.png
├── recommendations.png
```

---

## 🚀 Future Improvements

- Game cover images
- Steam store links
- Personalized recommendations
- Advanced filtering
- Hybrid recommendation system
- User ratings and favorites
- Content + Collaborative filtering

---

## 👨‍💻 Author

**Mustafa Khan**

AI & ML Internship Mini Project

---

## 📄 License

This project is developed for educational and internship purposes.