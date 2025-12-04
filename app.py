import logging
import os
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
from urllib.parse import quote_plus

import requests
from flask import Flask, render_template, request
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)

IMDB_SUGGEST_URL = "https://v2.sg.media-imdb.com/suggestion/{prefix}/{query}.json"
RESULT_LIMIT_PER_QUERY = 6
MODE_STRUCTURED = "structured"
MODE_REVIEW = "review"
ALLOWED_TITLE_TYPES = {"movie", "feature", "tvMovie"}
STOPWORDS = {
    "ve",
    "ile",
    "bir",
    "çok",
    "gibi",
    "ama",
    "fakat",
    "the",
    "with",
    "that",
    "this",
    "these",
    "those",
    "film",
    "movie",
    "films",
    "movies",
    "about",
    "from",
    "after",
    "before",
    "then",
    "olan",
    "dolayı",
    "çünkü",
    "için",
    "when",
    "where",
    "hangi",
}

TURKISH_GENRE_MAP = {
    "bilim kurgu": "science fiction",
    "korku": "horror",
    "aksiyon": "action",
    "macera": "adventure",
    "dram": "drama",
    "drama": "drama",
    "komedi": "comedy",
    "romantik": "romance",
    "animasyon": "animation",
    "belgesel": "documentary",
    "gerilim": "thriller",
    "suç": "crime",
    "fantastik": "fantasy",
    "müzikal": "musical",
}


@dataclass
class MovieCandidate:
    imdb_id: str
    title: str
    year: Optional[int]
    genres: List[str]
    stars: str
    poster: Optional[str]

    def feature_blob(self) -> str:
        genre_text = " ".join(self.genres)
        return f"{self.title} {self.year or ''} {genre_text} {self.stars}"


def fetch_imdb_titles(query: str) -> List[Dict]:
    """Fetch loosely related IMDb titles using the public suggestion API."""
    sanitized = query.strip()
    if not sanitized:
        return []

    endpoint = IMDB_SUGGEST_URL.format(prefix=sanitized[0].lower(), query=quote_plus(sanitized))
    try:
        response = requests.get(endpoint, timeout=8)
        response.raise_for_status()
    except requests.RequestException as exc:
        logging.warning("IMDb API error for query '%s': %s", query, exc)
        return []

    payload = response.json() or {}
    return payload.get("d", [])[:RESULT_LIMIT_PER_QUERY]


def normalize_entry(entry: Dict) -> Optional[MovieCandidate]:
    imdb_id = entry.get("id", "")
    if not imdb_id.startswith("tt"):
        return None

    content_type = (entry.get("qid") or entry.get("q") or "").lower()
    if content_type and content_type not in ALLOWED_TITLE_TYPES:
        return None

    genres = entry.get("g") or []
    if isinstance(genres, str):
        genres = [genres]

    poster_data = entry.get("i")
    poster_url = None
    if isinstance(poster_data, list) and poster_data:
        poster_url = poster_data[0]
    elif isinstance(poster_data, dict):
        poster_url = poster_data.get("imageUrl") or poster_data.get("url") or poster_data.get("src")

    return MovieCandidate(
        imdb_id=imdb_id,
        title=entry.get("l", "Bilinmeyen Film"),
        year=entry.get("y"),
        genres=genres,
        stars=entry.get("s", "Bilinmeyen Oyuncular"),
        poster=poster_url,
    )


def ascii_variant(text: str) -> str:
    normalized = unicodedata.normalize("NFKD", text or "")
    ascii_bytes = normalized.encode("ascii", "ignore")
    return ascii_bytes.decode("ascii")


def query_variants(text: str) -> List[str]:
    variants = []
    if text:
        variants.append(text)
        ascii_text = ascii_variant(text)
        if ascii_text and ascii_text.lower() != text.lower():
            variants.append(ascii_text)
    return variants


def translate_genre(genre: str) -> str:
    if not genre:
        return genre
    lowered = genre.lower()
    return TURKISH_GENRE_MAP.get(lowered, genre)


def score_candidates(profile_text: str, candidates: List[MovieCandidate], limit: int = 10) -> List[MovieCandidate]:
    if not candidates:
        return []

    documents = [profile_text] + [movie.feature_blob() for movie in candidates]
    vectorizer = TfidfVectorizer(stop_words="english")
    tfidf_matrix = vectorizer.fit_transform(documents)

    similarities = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:]).flatten()
    ranked = sorted(zip(candidates, similarities), key=lambda pair: pair[1], reverse=True)

    return [movie for movie, _ in ranked[:limit]]


def collect_candidates(preferences: Dict[str, List[str]]) -> List[MovieCandidate]:
    """Hit IMDb multiple times with tailored queries and collect deduped titles."""
    combined: Dict[str, MovieCandidate] = {}

    for genre in preferences["genres"]:
        translated = translate_genre(genre)
        genre_query = f"{translated} movie"
        for variant in query_variants(genre_query):
            for entry in fetch_imdb_titles(variant):
                candidate = normalize_entry(entry)
                if candidate:
                    combined[candidate.imdb_id] = candidate

    for actor in preferences["actors"]:
        for variant in query_variants(actor):
            actor_query = f"{variant} film"
            for entry in fetch_imdb_titles(actor_query):
                candidate = normalize_entry(entry)
                if candidate:
                    combined.setdefault(candidate.imdb_id, candidate)

    for film in preferences["films"]:
        for variant in query_variants(film):
            for entry in fetch_imdb_titles(variant):
                candidate = normalize_entry(entry)
                if candidate:
                    combined.setdefault(candidate.imdb_id, candidate)

    return list(combined.values())


def build_user_profile(preferences: Dict[str, List[str]]) -> str:
    """Create a text blob representing the user's taste profile."""
    parts: List[str] = []
    parts.extend(preferences["genres"])
    parts.extend(preferences["actors"])
    parts.extend(preferences["films"])
    return " ".join(parts)


def rank_movies(preferences: Dict[str, List[str]]) -> List[MovieCandidate]:
    candidates = collect_candidates(preferences)
    profile_text = build_user_profile(preferences)
    return score_candidates(profile_text, candidates)


def extract_review_keywords(review_text: str, genre: str) -> List[str]:
    cleaned = review_text.strip().lower()
    tokens: List[str] = []
    if cleaned:
        tokens = re.findall(r"[a-zA-ZçğıöşüÇĞİÖŞÜ0-9']+", cleaned)

    filtered = [
        token
        for token in tokens
        if len(token) > 3 and token not in STOPWORDS
    ]

    top_tokens = [token for token, _ in Counter(filtered).most_common(5)]

    translated_genre = translate_genre(genre).lower() if genre else ""
    if translated_genre:
        top_tokens.insert(0, translated_genre)

    # Ensure uniqueness while preserving order
    seen = set()
    keywords = []
    for token in top_tokens:
        if token and token not in seen:
            seen.add(token)
            keywords.append(token)

    return keywords


def recommend_from_review(review_genre: str, review_text: str) -> Tuple[List[MovieCandidate], List[str]]:
    keywords = extract_review_keywords(review_text, review_genre)
    combined: Dict[str, MovieCandidate] = {}

    for keyword in keywords:
        base_query = f"{keyword} movie"
        for variant in query_variants(base_query):
            for entry in fetch_imdb_titles(variant):
                candidate = normalize_entry(entry)
                if candidate:
                    combined.setdefault(candidate.imdb_id, candidate)

    profile_text = f"{translate_genre(review_genre)} {review_text}"
    recommendations = score_candidates(profile_text, list(combined.values()))
    return recommendations, keywords


def build_actor_feedback(candidates: List[MovieCandidate], actors: List[str], genre: str) -> List[str]:
    missing: List[str] = []
    normalized_genre = translate_genre(genre).lower() if genre else ""

    for actor in actors:
        if not actor:
            continue

        actor_lower = actor.lower()
        found = False
        for movie in candidates:
            if actor_lower in movie.stars.lower():
                if not normalized_genre:
                    found = True
                    break
                if any(normalized_genre in g.lower() for g in movie.genres):
                    found = True
                    break
        if not found:
            missing.append(actor)

    return missing


@app.route("/", methods=["GET", "POST"])
def home():
    recommendations: List[MovieCandidate] = []
    user_input = {
        "mode": MODE_STRUCTURED,
        "genre": "",
        "actors": ["", "", ""],
        "films": ["", "", ""],
        "review_genre": "",
        "review_text": "",
    }
    error_message: Optional[str] = None
    actor_feedback: List[str] = []
    review_keywords: List[str] = []

    if request.method == "POST":
        mode = request.form.get("mode", MODE_STRUCTURED)
        user_input["mode"] = mode

        if mode == MODE_STRUCTURED:
            user_input["genre"] = request.form.get("genre", "").strip()
            user_input["actors"] = [
                request.form.get("actor1", "").strip(),
                request.form.get("actor2", "").strip(),
                request.form.get("actor3", "").strip(),
            ]
            user_input["films"] = [
                request.form.get("film1", "").strip(),
                request.form.get("film2", "").strip(),
                request.form.get("film3", "").strip(),
            ]

            preferences = {
                "genres": [user_input["genre"]] if user_input["genre"] else [],
                "actors": [name for name in user_input["actors"] if name],
                "films": [title for title in user_input["films"] if title],
            }

            if preferences["genres"] and (preferences["actors"] or preferences["films"]):
                recommendations = rank_movies(preferences)
                actor_feedback = build_actor_feedback(
                    recommendations, preferences["actors"], user_input["genre"]
                )
            else:
                error_message = (
                    "Lütfen en az bir film türü ve en az bir oyuncu ya da film adı giriniz."
                )

        elif mode == MODE_REVIEW:
            user_input["review_genre"] = request.form.get("review_genre", "").strip()
            user_input["review_text"] = request.form.get("review_text", "").strip()

            recommendations, review_keywords = recommend_from_review(
                user_input["review_genre"], user_input["review_text"]
            )

            if not review_keywords:
                error_message = (
                    "Açıklamada film türüyle ilgili anahtar kelime çıkarılamadı. "
                    "Lütfen biraz daha ayrıntı yazın."
                )
            elif not recommendations:
                error_message = (
                    "Açıklamanıza uygun film önerisi bulunamadı. "
                    "Farklı anahtar kelimelerle tekrar deneyin."
                )
        else:
            error_message = "Geçersiz seçim. Lütfen bir öneri modu seçin."

    return render_template(
        "index.html",
        recommendations=recommendations,
        form_data=user_input,
        error_message=error_message,
        review_keywords=review_keywords,
        actor_feedback=actor_feedback,
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=True)


