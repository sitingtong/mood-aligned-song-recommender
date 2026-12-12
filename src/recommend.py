"""Catalog lookup and within-mood nearest-neighbor retrieval."""
import numpy as np
from .model import FEATURES, MOODS


def search_tracks(catalog, query):
    query = query.strip()
    if not query:
        return catalog.iloc[:0]
    return catalog[catalog['name'].str.contains(query, case=False, regex=False) |
                   catalog['artist'].str.contains(query, case=False, regex=False)]


def recommend_tracks(catalog, model, track_id, k=5):
    """Return predicted mood and up to k closest other tracks with that catalog label."""
    if k < 1:
        raise ValueError('k must be positive.')
    match = catalog.loc[catalog['id'] == track_id]
    if len(match) != 1:
        raise ValueError('Track ID not found or not unique.')
    mood = str(model.predict(match[FEATURES])[0])
    candidates = catalog.loc[(catalog['mood'] == mood) & (catalog['id'] != track_id)].copy()
    scaler = model.named_steps['scaler']
    if not candidates.empty:
        query = scaler.transform(match[FEATURES])[0]
        candidates['distance'] = np.linalg.norm(scaler.transform(candidates[FEATURES]) - query, axis=1)
        candidates = candidates.sort_values(['distance', 'id'])
    else:
        candidates['distance'] = []
    return mood, candidates[['id', 'name', 'artist', 'mood', 'distance']].head(k).reset_index(drop=True)


def browse_mood(catalog, mood, k=5, seed=42):
    """Fallback: sample catalog tracks by user-selected mood, not personalized ranking."""
    if mood not in MOODS or k < 1:
        raise ValueError('Choose a known mood and positive k.')
    candidates = catalog.loc[catalog['mood'] == mood, ['id', 'name', 'artist', 'mood']]
    return candidates.sample(n=min(k, len(candidates)), random_state=seed).reset_index(drop=True)
