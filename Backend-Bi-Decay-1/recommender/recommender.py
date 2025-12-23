import os
import time
from typing import List, Dict, Tuple, Optional

import torch
import torch.nn as nn
import torch.optim as optim

from .db import get_user_history, get_history_movie_ids
from .utils import get_movies_by_genres
from .genre_encoder import (
    NUM_GENRES,
    MODEL_ID_TO_GENRE,
    PAD_TOKEN,
    UNK_TOKEN,
    encode_genres_to_multi_hot
)
from .evaluator import evaluate_and_log_recommendation

# =====================================================
# CONFIGURATION
# =====================================================
SEQUENCE_LENGTH = 10
EMBEDDING_DIM = 64
LSTM_UNITS = 128
DECAY_GAMMA = 0.8

MODEL_DIR = os.path.join(os.path.dirname(__file__), "model")
MODEL_PATH = os.path.join(MODEL_DIR, "bilstm_temporal_attention.pt")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL: Optional[nn.Module] = None


# =====================================================
# TEMPORAL DECAY
# =====================================================
def temporal_decay_weights(seq_len: int, gamma: float = DECAY_GAMMA) -> torch.Tensor:
    weights = [gamma ** (seq_len - i - 1) for i in range(seq_len)]
    return torch.tensor(weights, dtype=torch.float32)


# =====================================================
# ATTENTION LAYER
# =====================================================
class AttentionLayer(nn.Module):
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.attn = nn.Linear(hidden_dim, 1)

    def forward(self, lstm_outputs: torch.Tensor):
        scores = self.attn(lstm_outputs).squeeze(-1)
        weights = torch.softmax(scores, dim=1)
        context = torch.sum(lstm_outputs * weights.unsqueeze(-1), dim=1)
        return context


# =====================================================
# BiLSTM + TEMPORAL DECAY + ATTENTION MODEL
# =====================================================
class GenreBiLSTMTemporalAttention(nn.Module):
    def __init__(self, num_genres: int, embedding_dim: int, lstm_units: int):
        super().__init__()

        self.embedding = nn.Linear(num_genres, embedding_dim)

        self.lstm = nn.LSTM(
            embedding_dim,
            lstm_units,
            batch_first=True,
            bidirectional=True
        )

        self.attention = AttentionLayer(lstm_units * 2)
        self.output_layer = nn.Linear(lstm_units * 2, num_genres)

    def forward(self, x: torch.Tensor):
        x = self.embedding(x)

        seq_len = x.size(1)
        decay = temporal_decay_weights(seq_len).to(x.device)
        x = x * decay.view(1, seq_len, 1)

        lstm_out, _ = self.lstm(x)
        context = self.attention(lstm_out)

        return torch.sigmoid(self.output_layer(context))


# =====================================================
# MODEL LOADER
# =====================================================
def load_model() -> GenreBiLSTMTemporalAttention:
    global MODEL

    if MODEL is not None:
        return MODEL

    os.makedirs(MODEL_DIR, exist_ok=True)

    model = GenreBiLSTMTemporalAttention(
        NUM_GENRES,
        EMBEDDING_DIM,
        LSTM_UNITS
    ).to(DEVICE)

    if os.path.exists(MODEL_PATH):
        model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))

    model.eval()
    MODEL = model
    return model


# =====================================================
# HELPER FUNCTIONS
# =====================================================
def pad_sequence(sequence: List[List[float]], max_len: int):
    pad_vector = [0.0] * NUM_GENRES
    if len(sequence) >= max_len:
        return sequence[-max_len:]
    return [pad_vector] * (max_len - len(sequence)) + sequence


def hamming_accuracy(y_true, y_pred, threshold=0.5):
    y_pred_bin = (y_pred >= threshold).float()
    return (y_pred_bin == y_true).float().mean().item()


# =====================================================
# TRAINING
# =====================================================
def train_and_evaluate_model(user_id: str, epochs: int = 10, lr: float = 1e-3):
    history = get_history_movie_ids(user_id)
    history.reverse()

    if len(history) < 2:
        return

    X, Y = [], []

    for i in range(1, len(history)):
        seq = [encode_genres_to_multi_hot(h["genres"]) for h in history[:i]]
        X.append(pad_sequence(seq, SEQUENCE_LENGTH))
        Y.append(encode_genres_to_multi_hot(history[i]["genres"]))

    X = torch.FloatTensor(X).to(DEVICE)
    Y = torch.FloatTensor(Y).to(DEVICE)

    model = load_model()
    model.train()

    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.BCELoss()

    epoch_times = []
    training_start = time.time()

    for _ in range(epochs):
        epoch_start = time.time()

        optimizer.zero_grad()
        outputs = model(X)
        loss = criterion(outputs, Y)
        loss.backward()
        optimizer.step()

        epoch_times.append(time.time() - epoch_start)

    total_training_time = time.time() - training_start
    torch.save(model.state_dict(), MODEL_PATH)

    genre_probs = predict_next_genre_probabilities(user_id)
    recs, _ = get_recommendations(user_id)

    history_full = get_user_history(user_id, 1)
    target_genres = history_full[0].get("genres", []) if history_full else []

    evaluate_and_log_recommendation(
        user_id=user_id,
        model_name="bilstm_temporal_attention",
        target_genres_true=target_genres,
        predicted_genres_probs=genre_probs,
        recommended_movies=recs,
        epoch_times=epoch_times,
        total_training_time=total_training_time
    )


# =====================================================
# PREDICTION
# =====================================================
def predict_next_genre_probabilities(user_id: str) -> Dict[str, float]:
    history = get_history_movie_ids(user_id)
    if not history:
        return {}

    seq = [encode_genres_to_multi_hot(h["genres"]) for h in history[::-1]]
    seq = pad_sequence(seq, SEQUENCE_LENGTH)

    X = torch.FloatTensor([seq]).to(DEVICE)
    model = load_model()

    with torch.no_grad():
        probs = model(X).cpu().numpy()[0]

    return {
        MODEL_ID_TO_GENRE[i]: float(p)
        for i, p in enumerate(probs)
        if MODEL_ID_TO_GENRE[i] not in [PAD_TOKEN, UNK_TOKEN]
    }


# =====================================================
# RECOMMENDATION
# =====================================================
def get_recommendations(
    user_id: str,
    limit: int = 10
) -> Tuple[List[Dict], List[str]]:

    genre_probs = predict_next_genre_probabilities(user_id)
    if not genre_probs:
        return [], []

    sorted_genres = sorted(
        genre_probs.items(),
        key=lambda x: x[1],
        reverse=True
    )

    top_genres = [g[0] for g in sorted_genres[:3]]
    movies = get_movies_by_genres(top_genres, limit_per_genre=5)

    watched_ids = {m["movie_id"] for m in get_user_history(user_id)}
    filtered = [m for m in movies if m["id"] not in watched_ids]

    return filtered[:limit], top_genres
