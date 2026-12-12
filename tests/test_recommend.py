import numpy as np
import pandas as pd
import pytest
from src.model import FEATURES, MOODS, fit_demo_model, load_catalog
from src.recommend import search_tracks, recommend_tracks, browse_mood

@pytest.fixture(scope='module')
def demo(tmp_path_factory):
    rng = np.random.default_rng(42)
    rows = []
    for i, mood in enumerate(MOODS):
        for j in range(20):
            rows.append(dict(id=f'{i}-{j}', name=f'Track [{j}]', artist=f'Artist {i}', mood=mood,
                             **dict(zip(FEATURES, rng.normal(i*5, .2, len(FEATURES))))))
    path = tmp_path_factory.mktemp('data') / 'catalog.csv'
    pd.DataFrame(rows).to_csv(path, index=False)
    catalog = load_catalog(path)
    return catalog, fit_demo_model(catalog)


def test_literal_search(demo):
    catalog, _ = demo
    assert len(search_tracks(catalog, '[2]')) == 4
    assert search_tracks(catalog, '').empty
    assert search_tracks(catalog, 'missing').empty
    assert len(search_tracks(catalog, 'ARTIST 1')) == 20


def test_recommendation(demo):
    catalog, model = demo
    mood, recs = recommend_tracks(catalog, model, '0-0')
    assert mood in MOODS and len(recs) == 5
    assert recs['mood'].eq(mood).all()
    assert '0-0' not in recs['id'].values
    assert recs['distance'].is_monotonic_increasing
    assert recs['id'].is_unique


def test_small_catalog(demo):
    catalog, model = demo
    small = catalog.iloc[:2]
    mood, recs = recommend_tracks(small, model, '0-0', k=5)
    assert len(recs) <= 1
    assert '0-0' not in recs['id'].values
    with pytest.raises(ValueError):
        recommend_tracks(catalog, model, 'missing')


def test_browse(demo):
    catalog, _ = demo
    result = browse_mood(catalog, 'Happy', k=30)
    assert len(result) == 20 and result['mood'].eq('Happy').all()
    with pytest.raises(ValueError):
        browse_mood(catalog, 'Unknown')
