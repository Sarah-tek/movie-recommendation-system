from flask import Flask, render_template, request
import pandas as pd
import ast
import os
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)

# ---------------------------
# Load dataset
# ---------------------------
movies = pd.read_csv("movierecommedation.csv")
movies = movies[['title', 'overview', 'genres', 'keywords', 'tagline']]
movies.dropna(inplace=True)

def convert(text):
    return [i['name'] for i in ast.literal_eval(text)]

movies['genres'] = movies['genres'].apply(convert)
movies['keywords'] = movies['keywords'].apply(convert)

movies['overview'] = movies['overview'].str.lower()
movies['tagline'] = movies['tagline'].str.lower()
movies['genres'] = movies['genres'].apply(lambda x: " ".join(x))
movies['keywords'] = movies['keywords'].apply(lambda x: " ".join(x))

movies['tags'] = (
    movies['overview'] + " " +
    movies['genres'] + " " +
    movies['keywords'] + " " +
    movies['tagline']
)

new_df = movies[['title', 'tags']]

# ---------------------------
# Vectorization & Similarity
# ---------------------------
cv = CountVectorizer(max_features=5000, stop_words='english')
vectors = cv.fit_transform(new_df['tags']).toarray()
similarity = cosine_similarity(vectors)

# ---------------------------
# Recommendation Function
# ---------------------------
def recommend(movie):
    if movie not in new_df['title'].values:
        return []

    index = new_df[new_df['title'] == movie].index[0]
    distances = similarity[index]
    movies_list = sorted(
        list(enumerate(distances)),
        reverse=True,
        key=lambda x: x[1]
    )[1:6]

    return [new_df.iloc[i[0]].title for i in movies_list]

# ---------------------------
# Routes
# ---------------------------
@app.route("/", methods=["GET", "POST"])
def home():
    recommendations = []
    if request.method == "POST":
        movie = request.form.get("movie")
        recommendations = recommend(movie)
    return render_template("index.html", recommendations=recommendations)

# ---------------------------
# Deployment Entry Point
# ---------------------------
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
