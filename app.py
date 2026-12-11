import html
import os

import requests
import streamlit as st

# =============================
# CONFIG
# =============================
API_BASE = os.getenv("API_BASE", "https://movie-rec-466x.onrender.com").rstrip("/")
TMDB_IMG = "https://image.tmdb.org/t/p/w500"

st.set_page_config(page_title="Movie Recommender", page_icon="🎬", layout="wide")

# =============================
# STYLES (minimal modern)
# =============================
st.markdown(
    """
<style>
.block-container { padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1440px; }
[data-testid="stAppViewContainer"] { background: radial-gradient(ellipse at 10% 0%, rgba(59,130,246,0.10), transparent 34%), radial-gradient(ellipse at 90% 5%, rgba(168,85,247,0.08), transparent 28%); }
[data-testid="stSidebar"] { border-right: 1px solid rgba(148,163,184,0.18); }
.small-muted { color: var(--text-color); opacity: 0.72; font-size: 0.92rem; }
.movie-title { font-size: 0.98rem; line-height: 1.3rem; min-height: 2.6rem; font-weight: 650; overflow: hidden; }
.movie-meta { color: var(--text-color); opacity: 0.72; font-size: 0.82rem; min-height: 1.25rem; }
.card { border: 1px solid rgba(148,163,184,0.24); border-radius: 18px; padding: 16px; background: rgba(148,163,184,0.07); }
[data-testid="stImage"] img { border-radius: 12px; object-fit: cover; }
[data-testid="stButton"] button { border-radius: 10px; font-weight: 600; min-height: 2.6rem; }
.hero-label { text-transform: uppercase; letter-spacing: 0.14em; font-size: 0.75rem; font-weight: 700; color: #60a5fa; }
.backdrop-caption { color: var(--text-color); opacity: 0.72; font-size: 0.82rem; }
</style>
""",
    unsafe_allow_html=True,
)

# =============================
# STATE + ROUTING (single-file pages)
# =============================
if "view" not in st.session_state:
    st.session_state.view = "home"  # home | details
if "selected_tmdb_id" not in st.session_state:
    st.session_state.selected_tmdb_id = None

qp_view = st.query_params.get("view")
qp_id = st.query_params.get("id")
if qp_view in ("home", "details"):
    st.session_state.view = qp_view
if qp_id:
    try:
        st.session_state.selected_tmdb_id = int(qp_id)
        st.session_state.view = "details"
    except:
        pass


def goto_home():
    st.session_state.view = "home"
    st.query_params["view"] = "home"
    if "id" in st.query_params:
        del st.query_params["id"]
    st.rerun()


def goto_details(tmdb_id: int):
    st.session_state.view = "details"
    st.session_state.selected_tmdb_id = int(tmdb_id)
    st.query_params["view"] = "details"
    st.query_params["id"] = str(int(tmdb_id))
    st.rerun()


# =============================
# API HELPERS
# =============================
@st.cache_data(ttl=30)  # short cache for autocomplete
def api_get_json(path: str, params: dict | None = None):
    try:
        r = requests.get(f"{API_BASE}{path}", params=params, timeout=25)
        if r.status_code >= 400:
            return None, f"HTTP {r.status_code}: {r.text[:300]}"
        return r.json(), None
    except Exception as e:
        return None, f"Request failed: {e}"


def poster_grid(cards, cols=6, key_prefix="grid"):
    if not cards:
        st.info("No movies to show.")
        return

    rows = (len(cards) + cols - 1) // cols
    idx = 0
    for r in range(rows):
        colset = st.columns(cols)
        for c in range(cols):
            if idx >= len(cards):
                break
            m = cards[idx]
            idx += 1

            tmdb_id = m.get("tmdb_id")
            title = m.get("title", "Untitled")
            poster = m.get("poster_url")
            release_date = m.get("release_date") or ""
            year = release_date[:4] if len(release_date) >= 4 else ""
            rating = m.get("vote_average")

            with colset[c]:
                if poster:
                    st.image(poster, use_container_width=True)
                else:
                    st.markdown("<div class='card'>🎞️ Poster unavailable</div>", unsafe_allow_html=True)

                st.markdown(
                    f"<div class='movie-title'>{html.escape(str(title))}</div>",
                    unsafe_allow_html=True,
                )
                metadata = [year] if year else []
                if isinstance(rating, (int, float)) and rating > 0:
                    metadata.append(f"TMDb ★ {rating:.1f}")
                st.markdown(
                    f"<div class='movie-meta'>{html.escape(' · '.join(metadata))}</div>",
                    unsafe_allow_html=True,
                )

                if st.button("View details", key=f"{key_prefix}_{r}_{c}_{idx}_{tmdb_id}", use_container_width=True):
                    if tmdb_id:
                        goto_details(tmdb_id)


def featured_movie(movie, key="featured"):
    poster, info = st.columns([1, 2.4], gap="large")
    with poster:
        if movie.get("poster_url"):
            st.image(movie["poster_url"], use_container_width=True)
        else:
            st.markdown("<div class='card'>Poster unavailable</div>", unsafe_allow_html=True)
    with info:
        st.markdown("<div class='hero-label'>Featured pick</div>", unsafe_allow_html=True)
        st.markdown(f"## {html.escape(str(movie.get('title') or 'Untitled'))}")
        year = (movie.get("release_date") or "")[:4]
        rating = movie.get("vote_average")
        details = [year] if year else []
        if isinstance(rating, (int, float)) and rating > 0:
            details.append(f"TMDb ★ {rating:.1f}")
        if details:
            st.caption(" · ".join(details))
        st.write("A handpicked title from your current movie feed. Open it to see details and similar recommendations.")
        if st.button("Explore this movie", key=key, type="primary") and movie.get("tmdb_id"):
            goto_details(movie["tmdb_id"])


def to_cards_from_tfidf_items(tfidf_items):
    cards = []
    for x in tfidf_items or []:
        tmdb = x.get("tmdb") or {}
        if tmdb.get("tmdb_id"):
            cards.append(
                {
                    "tmdb_id": tmdb["tmdb_id"],
                    "title": tmdb.get("title") or x.get("title") or "Untitled",
                    "poster_url": tmdb.get("poster_url"),
                }
            )
    return cards


# =============================
# IMPORTANT: Robust TMDB search parsing
# Supports BOTH API shapes:
# 1) raw TMDB: {"results":[{id,title,poster_path,...}]}
# 2) list cards: [{tmdb_id,title,poster_url,...}]
# =============================
def parse_tmdb_search_to_cards(data, keyword: str, limit: int = 24):
    """
    Returns:
      suggestions: list[(label, tmdb_id)]
      cards: list[{tmdb_id,title,poster_url}]
    """
    keyword_l = keyword.strip().lower()

    # A) If API returns dict with 'results'
    if isinstance(data, dict) and "results" in data:
        raw = data.get("results") or []
        raw_items = []
        for m in raw:
            title = (m.get("title") or "").strip()
            tmdb_id = m.get("id")
            poster_path = m.get("poster_path")
            if not title or not tmdb_id:
                continue
            raw_items.append(
                {
                    "tmdb_id": int(tmdb_id),
                    "title": title,
                    "poster_url": f"{TMDB_IMG}{poster_path}" if poster_path else None,
                    "release_date": m.get("release_date", ""),
                    "vote_average": m.get("vote_average"),
                    "vote_count": m.get("vote_count"),
                }
            )

    # B) If API returns already as list
    elif isinstance(data, list):
        raw_items = []
        for m in data:
            # might be {tmdb_id,title,poster_url}
            tmdb_id = m.get("tmdb_id") or m.get("id")
            title = (m.get("title") or "").strip()
            poster_url = m.get("poster_url")
            if not title or not tmdb_id:
                continue
            raw_items.append(
                {
                    "tmdb_id": int(tmdb_id),
                    "title": title,
                    "poster_url": poster_url,
                    "release_date": m.get("release_date", ""),
                    "vote_average": m.get("vote_average"),
                    "vote_count": m.get("vote_count"),
                }
            )
    else:
        return [], []

    # Word-match filtering (contains)
    matched = [x for x in raw_items if keyword_l in x["title"].lower()]

    # If nothing matched, fallback to raw list (so never blank)
    final_list = matched if matched else raw_items

    # Suggestions = top 10 labels
    suggestions = []
    for x in final_list[:10]:
        year = (x.get("release_date") or "")[:4]
        label = f"{x['title']} ({year})" if year else x["title"]
        suggestions.append((label, x["tmdb_id"]))

    # Cards = top N
    cards = [
        {
            "tmdb_id": x["tmdb_id"],
            "title": x["title"],
            "poster_url": x["poster_url"],
            "release_date": x.get("release_date"),
            "vote_average": x.get("vote_average"),
            "vote_count": x.get("vote_count"),
        }
        for x in final_list[:limit]
    ]
    return suggestions, cards


# =============================
# SIDEBAR (clean)
# =============================
with st.sidebar:
    st.markdown("## 🎬 Menu")
    if st.button("🏠 Home"):
        goto_home()

    st.markdown("---")
    st.markdown("### 🏠 Home Feed (only home)")
    home_category = st.selectbox(
        "Category",
        ["trending", "popular", "top_rated", "now_playing", "upcoming"],
        index=0,
    )
    grid_cols = st.slider("Grid columns", 4, 8, 6)

# =============================
# HEADER
# =============================
st.title("🎬 Movie Recommender")
st.markdown(
    "<div class='small-muted'>Your next movie night starts here. Search, discover, and find your next favorite.</div>",
    unsafe_allow_html=True,
)
st.divider()

# ==========================================================
# VIEW: HOME
# ==========================================================
if st.session_state.view == "home":
    st.subheader("Find a movie")
    typed = st.text_input("Search by title", placeholder="Try Dune, Batman, or Inception…", label_visibility="collapsed")

    st.divider()

    # SEARCH MODE (Autocomplete + word-match results)
    if typed.strip():
        if len(typed.strip()) < 2:
            st.caption("Enter at least 2 characters to search.")
        else:
            data, err = api_get_json("/tmdb/search", params={"query": typed.strip()})

            if err or data is None:
                st.error(f"Search failed: {err}")
            else:
                suggestions, cards = parse_tmdb_search_to_cards(
                    data, typed.strip(), limit=24
                )

                # Dropdown
                if suggestions:
                    labels = ["-- Select a movie --"] + [s[0] for s in suggestions]
                    selected = st.selectbox("Suggestions", labels, index=0)

                    if selected != "-- Select a movie --":
                        # map label -> id
                        label_to_id = {s[0]: s[1] for s in suggestions}
                        goto_details(label_to_id[selected])
                else:
                    st.info("No suggestions found. Try another keyword.")

                if cards:
                    st.markdown("### Top match")
                    featured_movie(cards[0], key="search_featured")
                    st.markdown("### More results")
                    poster_grid(cards[1:], cols=grid_cols, key_prefix="search_results")

        st.stop()

    # HOME FEED MODE
    st.markdown(f"### Discover · {home_category.replace('_',' ').title()}")

    home_cards, err = api_get_json(
        "/home", params={"category": home_category, "limit": 24}
    )
    if err or not home_cards:
        st.error(f"Home feed failed: {err or 'Unknown error'}")
        st.stop()

    featured_movie(home_cards[0], key="home_featured")
    st.markdown("### Browse movies")
    poster_grid(home_cards[1:], cols=grid_cols, key_prefix="home_feed")

# ==========================================================
# VIEW: DETAILS
# ==========================================================
elif st.session_state.view == "details":
    tmdb_id = st.session_state.selected_tmdb_id
    if not tmdb_id:
        st.warning("No movie selected.")
        if st.button("← Back to Home"):
            goto_home()
        st.stop()

    # Top bar
    a, b = st.columns([3, 1])
    with a:
        st.markdown("### 📄 Movie Details")
    with b:
        if st.button("← Back to Home"):
            goto_home()

    # Details (your FastAPI safe route)
    data, err = api_get_json(f"/movie/id/{tmdb_id}")
    if err or not data:
        st.error(f"Could not load details: {err or 'Unknown error'}")
        st.stop()

    # Layout: Poster LEFT, Details RIGHT
    left, right = st.columns([1, 2.4], gap="large")

    with left:
        st.markdown("<div class='card'>", unsafe_allow_html=True)
        if data.get("poster_url"):
            st.image(data["poster_url"], use_container_width=True)
        else:
            st.write("🖼️ No poster")
        st.markdown("</div>", unsafe_allow_html=True)

    with right:
        st.markdown("<div class='card'>", unsafe_allow_html=True)
        st.markdown(f"## {html.escape(str(data.get('title') or 'Untitled'))}")
        release = data.get("release_date") or "-"
        genres = ", ".join(
            str(genre.get("name", "")) for genre in data.get("genres", [])
            if isinstance(genre, dict) and genre.get("name")
        ) or "-"
        st.markdown(
            f"<div class='small-muted'>Release: {release}</div>", unsafe_allow_html=True
        )
        st.markdown(
            f"<div class='small-muted'>Genres: {html.escape(genres)}</div>", unsafe_allow_html=True
        )
        tmdb_rating = data.get("vote_average")
        tmdb_votes = data.get("vote_count") or 0
        if not (isinstance(tmdb_rating, (int, float)) and tmdb_rating > 0 and tmdb_votes > 0):
            rating_search, rating_error = api_get_json(
                "/tmdb/search", params={"query": data.get("title", "")}
            )
            if not rating_error and rating_search:
                _, rating_cards = parse_tmdb_search_to_cards(
                    rating_search, data.get("title", "")
                )
                matching_card = next(
                    (card for card in rating_cards if card.get("tmdb_id") == tmdb_id),
                    None,
                )
                if matching_card:
                    tmdb_rating = matching_card.get("vote_average") or tmdb_rating
                    tmdb_votes = matching_card.get("vote_count") or tmdb_votes
        imdb_rating = data.get("imdb_rating")
        ratings = []
        if isinstance(tmdb_rating, (int, float)) and tmdb_rating > 0 and tmdb_votes > 0:
            ratings.append(("TMDb", f"{tmdb_rating:.1f} / 10", f"{tmdb_votes:,} votes"))
        if isinstance(imdb_rating, (int, float)) and imdb_rating > 0:
            ratings.append(("IMDb", f"{imdb_rating:.1f} / 10", "IMDb user rating"))
        if ratings:
            st.markdown("#### Ratings")
            rating_columns = st.columns(len(ratings))
            for rating_column, (source, score, description) in zip(rating_columns, ratings):
                with rating_column:
                    st.metric(source, score, description)
        else:
            st.info("No audience ratings are available for this movie yet.")
            if not imdb_rating:
                st.caption("IMDb scores appear when an OMDb key is configured and the title has a rating.")
        st.markdown("---")
        st.markdown("### Overview")
        st.write(data.get("overview") or "No overview available.")
        st.markdown("</div>", unsafe_allow_html=True)

    backdrop_urls = data.get("backdrop_urls") or ([data["backdrop_url"]] if data.get("backdrop_url") else [])
    if backdrop_urls:
        st.markdown("### Backdrops")
        st.caption(f"Explore {len(backdrop_urls)} images from this movie.")
        for row_start in range(0, len(backdrop_urls), 3):
            image_columns = st.columns(3, gap="medium")
            for image_column, image_url in zip(image_columns, backdrop_urls[row_start:row_start + 3]):
                with image_column:
                    st.image(image_url, use_container_width=True)

    st.divider()
    st.markdown("### ✅ Recommendations")

    # Recommendations (TF-IDF + Genre) via your bundle endpoint
    title = (data.get("title") or "").strip()
    if title:
        bundle, err2 = api_get_json(
            "/movie/search",
            params={"query": title, "tfidf_top_n": 12, "genre_limit": 12},
        )

        if not err2 and bundle:
            st.markdown("#### 🔎 Similar Movies ")
            poster_grid(
                to_cards_from_tfidf_items(bundle.get("tfidf_recommendations")),
                cols=grid_cols,
                key_prefix="details_tfidf",
            )

            st.markdown("#### 🎭 More Like This (Genre)")
            poster_grid(
                bundle.get("genre_recommendations", []),
                cols=grid_cols,
                key_prefix="details_genre",
            )
        else:
            st.info("Showing Genre recommendations (fallback).")
            genre_only, err3 = api_get_json(
                "/recommend/genre", params={"tmdb_id": tmdb_id, "limit": 18}
            )
            if not err3 and genre_only:
                poster_grid(
                    genre_only, cols=grid_cols, key_prefix="details_genre_fallback"
                )
            else:
                st.warning("No recommendations available right now.")
    else:
        st.warning("No title available to compute recommendations.")
