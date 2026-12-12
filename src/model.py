"""Shared data validation, splitting and classifier definitions."""
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import BaggingClassifier, RandomForestClassifier, GradientBoostingClassifier

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / 'data' / 'data_moods.csv'
FEATURES = ['length', 'danceability', 'acousticness', 'energy', 'instrumentalness', 'valence', 'loudness']
MOODS = ['Calm', 'Energetic', 'Happy', 'Sad']
SEED = 42


def load_catalog(path=DATA_PATH):
    """Load the original labeled catalog; fail clearly on unexpected data."""
    df = pd.read_csv(path, dtype={'id': str})
    required = ['id', 'name', 'artist', 'mood', *FEATURES]
    missing = set(required) - set(df.columns)
    if missing:
        raise ValueError(f'Missing columns: {sorted(missing)}')
    if df[required].isna().any().any():
        raise ValueError('Missing values in required columns.')
    if df['id'].duplicated().any():
        raise ValueError('Track IDs must be unique.')
    df[FEATURES] = df[FEATURES].apply(pd.to_numeric, errors='raise')
    if not np.isfinite(df[FEATURES].to_numpy()).all():
        raise ValueError('Audio features must be finite.')
    if set(df['mood']) != set(MOODS):
        raise ValueError(f'Expected exactly these mood labels: {MOODS}')
    return df


def split_catalog(df):
    return train_test_split(df[FEATURES], df['mood'], test_size=0.2,
                            random_state=SEED, stratify=df['mood'])


def pipeline(estimator):
    return Pipeline([('scaler', StandardScaler()), ('model', estimator)])


def model_grids():
    """Original project search spaces, with a common evaluation protocol."""
    return [
        ('Baseline', DummyClassifier(strategy='most_frequent'), {}),
        ('Logistic Regression', OneVsRestClassifier(LogisticRegression(
            solver='liblinear', max_iter=1000000, random_state=SEED)),
            {'estimator__penalty': ['l1', 'l2']}),
        ('KNN', KNeighborsClassifier(), {'n_neighbors': [5, 10, 15, 18, 50, 100]}),
        ('Decision Tree', DecisionTreeClassifier(random_state=SEED),
            {'max_depth': [5, 10, 15, 20, None], 'min_samples_split': [2, 5, 10], 'min_samples_leaf': [1, 2, 4]}),
        ('Bagged Decision Tree', BaggingClassifier(estimator=DecisionTreeClassifier(), random_state=SEED),
            {'n_estimators': [10, 50, 100], 'max_samples': [.5, .7, 1.0], 'max_features': [.5, .7, 1.0]}),
        ('Random Forest', RandomForestClassifier(random_state=SEED),
            {'n_estimators': [50, 100, 200], 'max_depth': [5, 10, 15, None], 'min_samples_split': [2, 5, 10], 'min_samples_leaf': [1, 2, 4]}),
        ('Gradient Boosting', GradientBoostingClassifier(random_state=SEED),
            {'n_estimators': [50, 100, 200], 'learning_rate': [.01, .1, .5], 'max_depth': [3, 5, 7]})]


def fit_demo_model(df):
    """Fit the previously CV-selected configuration on the original training split."""
    X_train, _, y_train, _ = split_catalog(df)
    model = pipeline(RandomForestClassifier(n_estimators=50, max_depth=15,
                     min_samples_split=10, min_samples_leaf=2, random_state=SEED))
    return model.fit(X_train, y_train)
