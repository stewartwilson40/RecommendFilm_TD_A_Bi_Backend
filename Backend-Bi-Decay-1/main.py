from typing import List, Optional, Dict
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from recommender.utils import fetch_popular_movies, fetch_upcoming_movies, get_movie_detail
from recommender.recommender import get_recommendations, train_and_evaluate_model
from recommender.db import create_history_table, insert_history, get_user_history

class MovieOut(BaseModel):
    id: int
    title: str
    poster: Optional[str] = None
    backdrop: Optional[str] = None
    genres: Optional[List[str]] = None

class CollapseMovieOut(BaseModel):
    id: int
    title: str
    overview: Optional[str] = None
    poster: Optional[str] = None
    backdrop: Optional[str] = None
    genres: Optional[List[str]] = None

class HistoryRequest(BaseModel):
    user_id: str
    title: str
    movie_id: int
    poster: Optional[str] = None
    genres: Optional[List[str]] = None

class RecommendationResponse(BaseModel):
    recommended_movies: List[MovieOut]
    top_genres: List[str]

app = FastAPI(title="Bi-LSTM Movie Recommender API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.on_event("startup")
async def startup_event():
    create_history_table()

@app.get("/")
async def root():
    return {"message": "Movie Recommendation API", "version": "1.0.0"}

@app.get("/popular", response_model=List[MovieOut])
async def get_popular_movies_endpoint():
    movies = fetch_popular_movies(limit=50)
    return [
        MovieOut(
            id=movie["id"],
            title=movie["title"],
            poster=movie.get("poster"),
            backdrop=movie.get("backdrop"),
            genres=movie.get("genres", [])
        )
        for movie in movies
    ]

@app.get("/recommend/{user_id}", response_model=RecommendationResponse)
async def get_user_recommendations(user_id: str):
    recs, top_genres = get_recommendations(user_id)
    
    movie_outs = [
        MovieOut(
            id=movie["id"],
            title=movie["title"],
            poster=movie.get("poster"),
            backdrop=movie.get("backdrop"),
            genres=movie.get("genres", [])
        )
        for movie in recs
    ]
    
    return RecommendationResponse(
        recommended_movies=movie_outs, 
        top_genres=top_genres
    )

@app.post("/history")
async def add_history(history_data: HistoryRequest, background_tasks: BackgroundTasks):
    
    last_history = get_user_history(history_data.user_id, limit=1)
    
    is_consecutive_duplicate = (
        last_history and last_history[0].get('movie_id') == history_data.movie_id
    )
    
    insert_history(
        user_id=history_data.user_id,
        title=history_data.title,
        movie_id=history_data.movie_id,
        genres=history_data.genres or []
    )
    
    if not is_consecutive_duplicate:
        background_tasks.add_task(train_and_evaluate_model, history_data.user_id) 
        message = "History added successfully, model training initiated."
    else:
        message = "History added, but model training skipped (consecutive duplicate)."


    return {
        "message": message,
        "user_id": history_data.user_id,
        "movie_id": history_data.movie_id,
        "genres": history_data.genres
    }

@app.get("/collapse", response_model=List[CollapseMovieOut])
async def collapse():
    movies = fetch_upcoming_movies(limit=5)
    return [
        CollapseMovieOut(
            id=movie["id"],
            title=movie["title"],
            overview=movie.get("overview"),
            poster=movie.get("poster"),
            backdrop=movie.get("backdrop"),
            genres=movie.get("genres", [])
        )
        for movie in movies
    ]

@app.get("/film/{film_id}")
async def get_film_detail_endpoint(film_id: int):
    film_data = get_movie_detail(film_id)
    if not film_data:
        raise HTTPException(status_code=404, detail=f"Movie with ID {film_id} not found.")
    return film_data