import os
import json
from pathlib import Path
from typing import List, Dict
import numpy as np
import requests
from dotenv import load_dotenv

load_dotenv()
TMDB_API_KEY = os.getenv("TMDB_API_KEY")
CACHE_FILE = Path(__file__).parent / "genres.json"
PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"

class GenreEncoder:
    def __init__(self):
        self.genre_map: Dict[str, str] = {}
        self.inverse_genre_map: Dict[str, str] = {}
        self.model_genre_to_id: Dict[str, int] = {}
        self.model_id_to_genre: Dict[int, str] = {}
        self.num_genres: int = 0
        self._initialize_genres()
        self._prepare_model_id_mapping()

    def _initialize_genres(self):
        if CACHE_FILE.exists():
            try:
                with open(CACHE_FILE, "r") as f:
                    data = json.load(f)
                    self.genre_map = data.get("map", {})
                    self.inverse_genre_map = data.get("inverse_map", {})
            except Exception:
                self.genre_map = {}
                self.inverse_genre_map = {}
        if not self.genre_map:
            self.genre_map = self._fetch_genres_from_tmdb()
            self.inverse_genre_map = {v: k for k, v in self.genre_map.items()}
            self._save_cache()

    def _fetch_genres_from_tmdb(self) -> Dict[str, str]:
        try:
            response = requests.get("https://api.themoviedb.org/3/genre/movie/list",
                                     params={"api_key": TMDB_API_KEY, "language": "en-US"}, timeout=10)
            response.raise_for_status()
            data = response.json()
            return {str(g["id"]): g["name"] for g in data.get("genres", [])}
        except Exception:
            return {}

    def _save_cache(self):
        try:
            with open(CACHE_FILE, "w") as f:
                json.dump({"map": self.genre_map, "inverse_map": self.inverse_genre_map}, f, indent=2)
        except Exception:
            pass

    def _prepare_model_id_mapping(self):
        genre_names = sorted(list(self.genre_map.values()))
        internal_genres = [PAD_TOKEN, UNK_TOKEN] + genre_names
        self.model_genre_to_id = {name: i for i, name in enumerate(internal_genres)}
        self.model_id_to_genre = {i: name for i, name in enumerate(internal_genres)}
        self.num_genres = len(internal_genres)

    def encode(self, genre_names: List[str]) -> List[float]:
        vector = np.zeros(self.num_genres, dtype=np.float32)
        for name in genre_names:
            genre_id = self.model_genre_to_id.get(name, self.model_genre_to_id[UNK_TOKEN])
            if name != PAD_TOKEN:
                vector[genre_id] = 1.0
        return vector.tolist()

    def vector_size(self) -> int:
        return self.num_genres

encoder = GenreEncoder()
NUM_GENRES = encoder.num_genres
MODEL_ID_TO_GENRE = encoder.model_id_to_genre

def encode_genres_to_multi_hot(genres: List[str]) -> List[float]:
    return encoder.encode(genres)