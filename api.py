from fastapi import FastAPI
from pydantic import BaseModel
from typing import List, Optional
import pandas as pd
import pickle


app = FastAPI(title="AI-Powered Movie Recommendation API")

with open("movies.pkl", "rb") as f:
    movies = pickle.load(f)

with open("ratings.pkl", "rb") as f:
    ratings = pickle.load(f)

with open("model.pkl", "rb") as f:
    model = pickle.load(f)

with open("hybrid_sim_df.pkl", "rb") as f:
    hybrid_sim_df = pickle.load(f)


class RecommendRequest(BaseModel):
    user_id: Optional[int] = None
    selected_titles: Optional[List[str]] = []
    selected_genres: Optional[List[str]] = []
    top_n: int = 10


#for registered users
def recommend_hybrid(user_id, selected_titles=[], selected_genres=[], sim_df=None, top_n=10):
    rated_movie_ids = ratings[ratings['userId'] == user_id]['movieId'].tolist()
    filter_movies = movies[~movies['movieId'].isin(rated_movie_ids)]

    if selected_genres:
        filter_movies = filter_movies[filter_movies['genres'].apply(lambda g: any(genre in g for genre in selected_genres))]

    if selected_titles and sim_df is not None:
        selected_ids = movies[movies['title'].isin(selected_titles)]['movieId'].tolist()
        if selected_ids:
            sim_scores = sim_df.loc[selected_ids].mean(axis=0)
            sim_scores = sim_scores.drop(labels=selected_ids + rated_movie_ids, errors='ignore')
        else:
            sim_scores = pd.Series(0, index=filter_movies['movieId'])
    else:
        sim_scores = pd.Series(0, index=filter_movies['movieId'])

    hybrid_scores = []
    for mid in filter_movies['movieId']:
        model_score = model.predict(user_id, mid).est
        cbf_score = sim_scores.get(mid, 0)
        hybrid_score = 0.7 * model_score + 0.3 * cbf_score
        hybrid_scores.append((mid, hybrid_score))

    top = sorted(hybrid_scores, key=lambda x: x[1], reverse=True)[:top_n]
    top_ids = [mid for mid, score in top]
    results = movies[movies['movieId'].isin(top_ids)].copy()
    results['score'] = [score for _, score in top]
    return results[['movieId', 'title', 'genres', 'score']].to_dict(orient='records')



#for new users
def recommend_content_only(selected_titles=[], selected_genres=[], sim_df=None, top_n=10):
    if not selected_titles and not selected_genres:
        return []

    filter_movies = movies.copy()
    if selected_genres:
        filter_movies = filter_movies[filter_movies['genres'].apply(lambda g: any(genre in g for genre in selected_genres))]

    if selected_titles and sim_df is not None:
        selected_ids = movies[movies['title'].isin(selected_titles)]['movieId'].tolist()
        if not selected_ids:
            return []

        sim_scores = sim_df.loc[selected_ids].mean(axis=0)
        sim_scores = sim_scores.drop(labels=selected_ids, errors='ignore')

        top_ids = sim_scores.sort_values(ascending=False).index
        recommended = movies[movies['movieId'].isin(top_ids)]

        if selected_genres:
            recommended = recommended[recommended['movieId'].isin(filter_movies['movieId'])]

        recommended = recommended.set_index('movieId')
        valid_ids = [i for i in top_ids if i in recommended.index]
        if not valid_ids:
            return []

        recommended = recommended.reindex(valid_ids).dropna(subset=['title']).reset_index()
        recommended = recommended[['movieId', 'title', 'genres']].head(top_n)
        recommended['score'] = sim_scores.loc[recommended['movieId']].values
        return recommended.to_dict(orient='records')

    return filter_movies.sample(n=min(top_n, len(filter_movies))).to_dict(orient='records')



#API endpoint
@app.post("/recommend")
def get_recommendations(request: RecommendRequest):
    if request.user_id is not None:
        recs = recommend_hybrid(
            user_id=request.user_id,
            selected_titles=request.selected_titles,
            selected_genres=request.selected_genres,
            sim_df=hybrid_sim_df,
            top_n=request.top_n
        )
    else:
        recs = recommend_content_only(
            selected_titles=request.selected_titles,
            selected_genres=request.selected_genres,
            sim_df=hybrid_sim_df,
            top_n=request.top_n
        )
    return {"recommendations": recs}

@app.get("/ping")
def ping():
    return {"status": "API is live"}

#py -3.11 -m uvicorn api:app --reload