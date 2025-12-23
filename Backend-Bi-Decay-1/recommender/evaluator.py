import json
import os
import time
from typing import List, Dict
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score
import numpy as np

from .genre_encoder import NUM_GENRES, MODEL_ID_TO_GENRE, PAD_TOKEN, UNK_TOKEN

EVAL_DIR = os.path.join(os.path.dirname(__file__), "eval_results")
PREDICT_THRESHOLD = 0.5 

def ensure_eval_dir():
    os.makedirs(EVAL_DIR, exist_ok=True)

def update_micro_aggregation(
    model_name: str,
    y_true: np.ndarray,
    y_pred: np.ndarray
) -> Dict[str, float]:

    ensure_eval_dir()
    stats_path = os.path.join(EVAL_DIR, f"{model_name}_micro_stats.json")

    TP = int(np.sum((y_true == 1) & (y_pred == 1)))
    FP = int(np.sum((y_true == 0) & (y_pred == 1)))
    FN = int(np.sum((y_true == 1) & (y_pred == 0)))

    if os.path.exists(stats_path):
        with open(stats_path, "r") as f:
            stats = json.load(f)
    else:
        stats = {"TP": 0, "FP": 0, "FN": 0}

    stats["TP"] += TP
    stats["FP"] += FP
    stats["FN"] += FN

    precision_micro = stats["TP"] / max(1, stats["TP"] + stats["FP"])
    recall_micro = stats["TP"] / max(1, stats["TP"] + stats["FN"])
    f1_micro = 2 * precision_micro * recall_micro / max(
        1e-8, precision_micro + recall_micro
    )

    stats.update({
        "precision_micro": precision_micro,
        "recall_micro": recall_micro,
        "f1_score_micro": f1_micro
    })

    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=4)

    return stats

def evaluate_and_log_recommendation(
    user_id: str,
    target_genres_true: List[str],
    predicted_genres_probs: Dict[str, float],
    recommended_movies: List[Dict],
    model_name: str = "vanilla_lstm",
    top_k_genres: int = 3,
    training_accuracy: float = None,
    validation_accuracy: float = None,
    training_loss: float = None,
    validation_loss: float = None,
    epoch_times: List[float] = None,
    total_training_time: float = None
):
    ensure_eval_dir()
    
    all_genres = [MODEL_ID_TO_GENRE[i] for i in range(NUM_GENRES) 
                  if MODEL_ID_TO_GENRE[i] not in [PAD_TOKEN, UNK_TOKEN]]
    
    y_true_labels = [1 if g in target_genres_true else 0 for g in all_genres]
    y_true_np = np.array(y_true_labels)

    predicted_genres_all = [g for g, p in predicted_genres_probs.items() 
                            if g not in [PAD_TOKEN, UNK_TOKEN] and p >= PREDICT_THRESHOLD]
    
    y_pred_labels = [1 if g in predicted_genres_all else 0 for g in all_genres]
    y_pred_np = np.array(y_pred_labels)
    
    micro_metrics = update_micro_aggregation(
        model_name=model_name,
        y_true=y_true_np,
        y_pred=y_pred_np
    )    
    # sorted_probs = sorted(predicted_genres_probs.items(), key=lambda item: item[1], reverse=True)
    # top_predicted_genres = [g[0] for g in sorted_probs 
    #                         if g[0] not in [PAD_TOKEN, UNK_TOKEN]][:top_k_genres]

     # --- NEW: Simpan semua probabilitas genre ke JSON ---
    # Urutkan dari probabilitas tertinggi
    sorted_probabilities = {
        genre: float(prob)
        for genre, prob in sorted(
            predicted_genres_probs.items(),
            key=lambda x: x[1],
            reverse=True
        )
        if genre not in [PAD_TOKEN, UNK_TOKEN]
    }

    # Top-K genres
    top_predicted_genres = list(sorted_probabilities.keys())[:top_k_genres]
    
    recs_log = []
    for movie in recommended_movies:
        recs_log.append({
            "movie_id": movie["id"],
            "title": movie["title"],
            "genres": movie.get("genres", [])
        })

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    log_data = {
        "timestamp": timestamp,
        "user_id": user_id,
        "model": model_name,
        "training_accuracy": training_accuracy,
        "validation_accuracy": validation_accuracy,
        "training_loss": training_loss,
        "validation_loss": validation_loss,
        "predict_threshold": PREDICT_THRESHOLD,
        "target_true_genres": target_genres_true,
        "predicted_genres_active": predicted_genres_all,
        "predicted_top_genres_k": top_predicted_genres,
        "predicted_genre_probabilities": sorted_probabilities, 
        "recommended_films": recs_log,
        "log_training_time": {
            "epoch_times_seconds": epoch_times,
            "average_epoch_time": (
                sum(epoch_times) / len(epoch_times)
                if epoch_times else None
            ),
            "total_training_time_seconds": total_training_time
        }
    }
    
    file_path = os.path.join(EVAL_DIR, f"{user_id}eval{timestamp}.json")
    with open(file_path, 'w') as f:
        json.dump(log_data, f, indent=4)