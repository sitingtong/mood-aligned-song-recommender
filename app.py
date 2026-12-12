"""Run locally with: streamlit run app.py"""
import streamlit as st
from src.model import DATA_PATH, MOODS, fit_demo_model, load_catalog
from src.recommend import search_tracks, recommend_tracks, browse_mood

st.set_page_config(page_title='Mood-Aligned Song Recommender', page_icon='🎵')
st.title('Mood-Aligned Song Recommender')
st.caption('Vanderbilt Applied Machine Learning | 2025 project, portfolio revision')
st.write('Find a song in the catalog and discover five tracks with similar audio features and a matching predicted mood.')

@st.cache_resource
def load_demo(path, modified_time):
    catalog = load_catalog(path)
    return catalog, fit_demo_model(catalog)

if not DATA_PATH.exists():
    st.info('Download data_moods.csv from the [original Kaggle dataset](https://www.kaggle.com/datasets/musicblogger/spotify-music-data-to-identify-the-moods) and place it in data/. Restart the app.')
    st.stop()
try:
    catalog, model = load_demo(str(DATA_PATH), DATA_PATH.stat().st_mtime_ns)
except (ValueError, OSError) as exc:
    st.error(f'Unable to load the catalog: {exc}')
    st.stop()

query = st.text_input('Search by track or artist', placeholder='e.g. Prince')
matches = search_tracks(catalog, query)
if not matches.empty:
    options = matches.set_index('id').apply(lambda row: f"{row['name']} — {row['artist']}", axis=1).to_dict()
    chosen = st.selectbox('Select a track', list(options), format_func=options.get)
    mood, tracks = recommend_tracks(catalog, model, chosen)
    st.subheader(f'Predicted mood: {mood}')
    st.dataframe(tracks[['name', 'artist', 'mood']].rename(columns={'name':'Track','artist':'Artist','mood':'Mood'}), hide_index=True, use_container_width=True)
    st.caption('Ranked by Euclidean distance in standardized audio-feature space; the original track is excluded.')
elif query.strip():
    st.warning('No matching tracks in this catalog. Browse by mood below.')

st.divider()
st.subheader('Browse by mood')
mood = st.selectbox('Choose a mood', MOODS)
if 'sample_seed' not in st.session_state:
    st.session_state.sample_seed = 42
if st.button('Shuffle tracks'):
    st.session_state.sample_seed += 1
st.dataframe(browse_mood(catalog, mood, seed=st.session_state.sample_seed)[['name','artist','mood']].rename(columns={'name':'Track','artist':'Artist','mood':'Mood'}), hide_index=True, use_container_width=True)
st.caption('This offline demo uses a fixed catalog and its supplied mood labels. It does not access Spotify live or evaluate listener satisfaction.')
