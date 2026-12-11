# 🎬 Movie Recommender System

A **hybrid movie recommendation system** built using Machine Learning (TF-IDF + Cosine Similarity), FastAPI backend, and Streamlit frontend, enriched with TMDB API data.

---

## 🚀 Features

- 🔎 Smart Movie Search (autocomplete + keyword matching)
- 🎯 TF-IDF Based Recommendations
- 🎭 Genre-Based Recommendations
- 🌐 Live TMDB API Integration
- 🖼️ Posters + Backdrops
- ⚡ FastAPI Backend
- 🎨 Streamlit Frontend UI
- 📄 Movie Details Page

---

## 🧠 How It Works

Movies are processed using:
- TF-IDF Vectorization
- Cosine Similarity
- Hybrid TMDB + Local ML recommendations

---

## 🏗️ Tech Stack

- FastAPI
- Streamlit
- Scikit-learn
- Pandas / NumPy
- TMDB API

---

## 📡 API Endpoints

- `/home` → Popular movies
- `/tmdb/search` → Search movies
- `/movie/id/{id}` → Movie details
- `/recommend/tfidf` → Similar movies
- `/recommend/genre` → Genre-based recommendations
- `/movie/search` → Full recommendation bundle

---

## ⚙️ Setup

```bash
pip install -r requirements.txt
uvicorn main:app --reload
streamlit run app.py
```

Set `API_BASE` to the FastAPI server URL when running the frontend locally. The default points to the hosted API.

To show IMDb scores on movie detail pages, configure `OMDB_API_KEY` in the FastAPI server environment. The server uses TMDB external IDs to look up a movie through OMDb; IMDb scores are omitted when the key or a score is unavailable. Check the data provider's terms before enabling ratings on a public or commercial deployment.

Movie detail pages also show up to 12 available TMDB backdrops in a gallery. TMDB may return fewer images for some titles.

## WEBSITE LINK
https://movie-recommendation-vdueb99nnwagbs8he93qww.streamlit.app/
