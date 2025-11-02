import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import cosine_similarity
import pickle
import os

# Path to dataset
DATA_CSV = os.path.join(os.path.dirname(__file__), "data.csv")

numerical_features = [
    "valence","danceability","energy","tempo",
    "acousticness","liveness","speechiness","instrumentalness"
]

def build_model(sample_n=5000, random_state=42, n_clusters=6):
    df = pd.read_csv(DATA_CSV)

    if len(df) > sample_n:
        df = df.sample(n=sample_n, random_state=random_state)

    # Check required columns
    for col in numerical_features + ["name","artists","year"]:
        if col not in df.columns:
            raise ValueError(f"Missing column: {col}")

    scaler = StandardScaler()
    scaled = scaler.fit_transform(df[numerical_features])

    kmeans = KMeans(n_clusters=n_clusters, random_state=random_state).fit(scaled)

    df["Cluster"] = kmeans.predict(scaled)

    scaled_df = pd.DataFrame(scaled, columns=numerical_features, index=df.index)
    scaled_df[["name","artists","year","Cluster"]] = df[["name","artists","year","Cluster"]]

    return {
        "scaler": scaler,
        "kmeans": kmeans,
        "scaled_df": scaled_df
    }

# Load or build model
MODEL_PKL = os.path.join(os.path.dirname(__file__), "music_model.pkl")

if os.path.exists(MODEL_PKL):
    with open(MODEL_PKL, "rb") as f:
        model_store = pickle.load(f)
else:
    model_store = build_model()

# ✅ Make scaled_df global so recommend() can see it
scaled_df = model_store["scaled_df"]


# ✅ ✅ FIXED RECOMMEND FUNCTION ✅ ✅
def recommend(song_name, num_recommendations=5):
    """Return safe list of recommendations."""
    
    # Check if song exists
    if song_name not in scaled_df["name"].values:
        return {"error": f"Song '{song_name}' not found in dataset"}

    # Get its cluster
    song_cluster = scaled_df.loc[scaled_df["name"] == song_name, "Cluster"].values[0]

    # Filter cluster & reset index (IMPORTANT FIX)
    cluster_songs = scaled_df[scaled_df["Cluster"] == song_cluster].reset_index(drop=True)

    # Index inside cluster
    try:
        input_index = cluster_songs[cluster_songs["name"] == song_name].index[0]
    except:
        return {"error": "Song found, but cluster mismatch."}

    # Compute similarity
    cluster_features = cluster_songs[numerical_features]
    sim = cosine_similarity(cluster_features)

    # Get top similar songs
    similar_indices = np.argsort(sim[input_index])[::-1][1:num_recommendations+1]

    # Build result
    results = []
    for idx in similar_indices:
        row = cluster_songs.iloc[idx]
        results.append({
            "name": row["name"],
            "artists": row["artists"],
            "year": int(row["year"])
        })

    return results


def save_model():
    with open(MODEL_PKL, "wb") as f:
        pickle.dump(model_store, f)
