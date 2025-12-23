import os
import requests
from typing import List, Dict, Any, Optional
from requests.exceptions import RequestException
from .genre_encoder import GenreEncoder

TMDB_API_KEY = os.getenv("TMDB_API_KEY")
TMDB_BASE_URL = "https://api.themoviedb.org/3"
TMDB_IMAGE_URL = "https://image.tmdb.org/t/p/w500"

genre_encoder = GenreEncoder()
GENRE_MAP_NAME_TO_ID = {v: k for k, v in genre_encoder.genre_map.items()}

def fetch_tmdb(endpoint: str, params: dict = None) -> Dict[str, Any]:
    if not TMDB_API_KEY:
        raise ValueError("TMDB_API_KEY not set")
    
    params = params or {}
    params["api_key"] = TMDB_API_KEY
    
    try:
        response = requests.get(f"{TMDB_BASE_URL}/{endpoint}", params=params, timeout=10)
        response.raise_for_status()
        return response.json()
    except RequestException as e:
        raise RequestException(f"Failed to fetch from TMDB endpoint {endpoint}. Detail: {e}")

def build_poster_url(path: Optional[str]) -> Optional[str]:
    return f"{TMDB_IMAGE_URL}{path}" if path else None

def map_tmdb_genre_ids_to_names(genre_ids: List[int]) -> List[str]:
    genre_map = genre_encoder.genre_map
    return [
        genre_map.get(str(g_id), "Unknown")
        for g_id in genre_ids
    ]

def fetch_popular_movies(limit: int = 50) -> List[Dict]:
    movies: List[Dict] = []
    page = 1 

    while len(movies) < limit:
        data = fetch_tmdb("movie/popular", {"page": page})
        results = data.get("results", [])

        if not results:
            break

        for movie in results:
            if len(movies) >= limit:
                break

            actual_genres = map_tmdb_genre_ids_to_names(movie.get("genre_ids", []))
            movies.append({
                "id": movie["id"],
                "title": movie["title"],
                "poster": build_poster_url(movie.get("poster_path")),
                "backdrop": build_poster_url(movie.get("backdrop_path")),
                "genres": actual_genres
            })

        page += 1 

    return movies

def fetch_upcoming_movies(limit: int = 5) -> List[Dict]:
    data = fetch_tmdb("movie/upcoming", {"language": "en-US", "page": 1})
    movies = []
    for movie in data.get("results", [])[:limit]:
        movies.append({
            "id": movie["id"],
            "title": movie.get("title", ""),
            "overview": movie.get("overview", "No overview available."),
            "poster": build_poster_url(movie.get("poster_path")),
            "backdrop": build_poster_url(movie.get("backdrop_path")),
            "genres": []
        })
    return movies

def get_movie_detail(movie_id: int) -> Dict[str, Any]:
    data = fetch_tmdb(f"movie/{movie_id}", {"append_to_response": "videos,credits"})
    video_key = next((v["key"] for v in data.get("videos", {}).get("results", [])
                      if v.get("site") == "YouTube" and v.get("type") == "Trailer"), None)
    director = next((c["name"] for c in data.get("credits", {}).get("crew", [])
                      if c.get("job") == "Director"), None)
    cast = [{"name": a["name"], "profile": build_poster_url(a.get("profile_path"))}
            for a in data.get("credits", {}).get("cast", [])[:5]]
    genres = [{"id": g["id"], "name": g["name"]} for g in data.get("genres", [])]
    return {
        "id": data.get("id"),
        "title": data.get("title"),
        "overview": data.get("overview", ""),
        "genres": [g["name"] for g in genres],
        "poster": build_poster_url(data.get("poster_path")),
        "backdrop": build_poster_url(data.get("backdrop_path")),
        "video_key": video_key,
        "vote_average": data.get("vote_average", 0),
        "release_date": data.get("release_date"),
        "director": director,
        "cast": cast,
    }

def get_movies_by_genres(genres: List[str], limit_per_genre: int = 3) -> List[Dict]:
    movies: List[Dict[str, Any]] = []
    seen_ids = set()
    
    for genre_name in genres:
        tmdb_genre_id = GENRE_MAP_NAME_TO_ID.get(genre_name) 
        if not tmdb_genre_id:
            continue
            
        data = fetch_tmdb("discover/movie", {"with_genres": tmdb_genre_id,
                                             "page": 1,
                                             "sort_by": "popularity.desc"})
        count = 0
        for movie in data.get("results", []):
            if count >= limit_per_genre:
                break
            if movie["id"] not in seen_ids:
                actual_genres = map_tmdb_genre_ids_to_names(movie.get("genre_ids", []))
                movies.append({
                    "id": movie["id"],
                    "title": movie["title"],
                    "poster": build_poster_url(movie.get("poster_path")),
                    "backdrop": None,
                    "genres": actual_genres
                })
                seen_ids.add(movie["id"])
                count += 1
    return movies