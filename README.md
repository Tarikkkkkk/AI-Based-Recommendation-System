# AI-Powered Movie Recommendation System

This project develops a hybrid movie recommendation engine using the MovieLens dataset, combining collaborative filtering (SVD) and content-based filtering (genres and tags via TF-IDF and cosine similarity). It supports recommendations for both registered users (hybrid) and new users (content-only). The system is deployed as a FastAPI backend with a Streamlit frontend for user interaction.

**Author:** Tair Sembinov

## Dataset
- **Source:** [MovieLens Small Dataset](https://grouplens.org/datasets/movielens/)
- **Overview:** 
  - `movies.csv`: 9742 entries with columns: movieId, title, genres.
  - `ratings.csv`: 100836 entries with columns: userId, movieId, rating, timestamp.
  - `tags.csv`: 3683 entries with columns: userId, movieId, tag, timestamp.
- **Target:** Recommend movies based on user ratings, selected titles, and genres.

## Project Structure
- `movie_system.ipynb`: Jupyter notebook for data preprocessing, EDA, feature engineering, model training, and evaluation.
- `api.py`: FastAPI backend for serving recommendations.
- `web.py`: Streamlit app for the frontend user interface.
- `model.pkl`: Saved SVD model for collaborative filtering.
- `hybrid_sim_df.pkl`: Saved hybrid similarity matrix (genres + tags).
- `movies.pkl`: Processed movies DataFrame.
- `ratings.pkl`: Processed ratings DataFrame.

## Key Steps
### 1. Data Preprocessing
- Loaded datasets: movies, ratings, tags.
- No missing values or duplicates found.
- Extracted genres as lists; filled empty tags.
- Processed timestamps (converted to datetime).

### 2. Exploratory Data Analysis (EDA)
- Rating distribution: Histogram showing most ratings between 3-4.
- Top-rated movies: Bar plot of movies with highest average ratings (min 100 ratings).
- Genre distribution: Bar plot of movie counts per genre.
- User activity: Histogram of ratings per user.
- Correlation heatmap: Analyzed relationships between features like rating and genres.

### 3. Content-Based Filtering
- Used one-hot encoding for genres and TF-IDF for tags.
- Computed cosine similarity matrices for genres and tags.
- Hybrid similarity: 0.7 * genre_sim + 0.3 * tag_sim.
- Recommendations based on similarity to selected titles/genres.

### 4. Collaborative Filtering
- Used Surprise library with SVD for matrix factorization.
- Trained on full ratings dataset.
- Predicted ratings for unseen movies.

### 5. Hybrid Recommendation
- For registered users: 0.7 * SVD score + 0.3 * content similarity.
- For new users: Content-based only, filtering by genres and similar titles.
- Excludes already rated/watched movies.

### 6. Model Evaluation
- SVD cross-validation (5-fold): RMSE ≈ 0.89, MAE ≈ 0.69.
- Compared content-based and hybrid qualitatively via sample recommendations.
- Metrics: RMSE, MAE for collaborative; precision/recall for overall system (details in report).

### 7. Deployment
- Backend: FastAPI endpoint `/recommend` accepts user_id, selected_titles, selected_genres, top_n.
- Frontend: Streamlit app for genre/movie selection, user toggle, and displaying recommendations in a table.
- Deployed on [Heroku/Render] (link: [Add your deployment link here]).

## How to Run
1. **Clone the repository**
2. **Install dependencies**
3. **Run the Notebook**
4. **Run the FastAPI Backend (api.py) in the Terminal:** py -3.11 -m uvicorn api:app --reload
5. **Run the Streamlit Frontend (web.py) in the Terminal:** py -3.11 -m streamlit run web.py

## 8. Conclusion
- Best approach: Hybrid model balances personalization and content relevance.
- Strengths: Handles cold-start for new users; accurate for rated histories.
- Weaknesses: Limited by dataset size; no real-time updates.
- Real-world application: Enhance streaming platforms like Netflix for better user engagement.
- Future improvements: Incorporate more data (e.g., full MovieLens), add deep learning (e.g., neural CF), integrate user feedback loop.