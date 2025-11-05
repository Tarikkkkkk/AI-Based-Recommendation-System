import streamlit as st
import requests
import pandas as pd
import pickle

with open("movies.pkl", "rb") as f:
    movies = pickle.load(f)

st.set_page_config(page_title="Movie Recommender", layout="wide")
st.title("AI-Powered Movie Recommendation System")
st.markdown("Choose genres and favorite movies to get personalized recommendations.")

genres = sorted({genre for sublist in movies['genres'] for genre in sublist})
selected_genres = st.multiselect("Select Genres", genres)

if selected_genres:
    filtered_movies = movies[movies['genres'].apply(lambda g: any(genre in g for genre in selected_genres))]
    filtered_titles = sorted(filtered_movies['title'].unique())
else:
    filtered_titles = sorted(movies['title'].unique())

selected_titles = st.multiselect("Select Favorite Movies", filtered_titles)


is_registered = st.toggle("Are you a registered user?")
user_id = None
if is_registered:
    user_id = st.number_input("Enter your user ID", min_value=1, step=1)


top_n = st.number_input("Number of Recommendations", min_value=1, max_value=100, value=10, step=1)

API_URL = "http://localhost:8000/recommend"

if st.button("Get Recommendations"):
    with st.spinner("Requesting recommendations from backend API..."):
        payload = {
            "user_id": user_id if is_registered else None,
            "selected_titles": selected_titles,
            "selected_genres": selected_genres,
            "top_n": top_n
        }

        try:
            response = requests.post(API_URL, json=payload)
            if response.status_code == 200:
                recs = response.json()["recommendations"]
                if recs:
                    st.success("Recommended Movies:")
                    df = pd.DataFrame(recs)
                    df['genres'] = df['genres'].apply(lambda g: ', '.join(g) if isinstance(g, list) else g)
                    df.index = df.index + 1
                    df = df.drop(columns=['score'])
                    st.table(df)
                else:
                    st.warning("No recommendations found for your input.")
            else:
                st.error(f"Error {response.status_code}: {response.text}")
        except Exception as e:
            st.error(f"Failed to connect to API: {e}")

#py -3.11 -m streamlit run web.py