import pandas as pd
import ast
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# LOAD DATASETS
movies = pd.read_csv("data/tmdb_5000_movies.csv")
credits = pd.read_csv("data/tmdb_5000_credits.csv")

# MERGE DATASETS
movies = movies.merge(credits, left_on='id', right_on='movie_id')

# SELECT IMPORTANT COLUMNS
movies = movies[['movie_id','title_x','overview','genres','keywords','cast','crew']]

# RENAME COLUMN
movies.rename(columns={'title_x':'title'}, inplace=True)

# REMOVE NULL VALUES
movies.dropna(inplace=True)

# CONVERT STRING TO LIST
def convert(text):
    L = []
    for i in ast.literal_eval(text):
        L.append(i['name'])
    return L

# APPLY CONVERSION
movies['genres'] = movies['genres'].apply(convert)
movies['keywords'] = movies['keywords'].apply(convert)

# FETCH TOP 3 CAST MEMBERS
def convert_cast(text):
    L = []
    counter = 0
    for i in ast.literal_eval(text):
        if counter != 3:
            L.append(i['name'])
            counter += 1
        else:
            break
    return L

movies['cast'] = movies['cast'].apply(convert_cast)

# FETCH DIRECTOR NAME
def fetch_director(text):
    L = []
    for i in ast.literal_eval(text):
        if i['job'] == 'Director':
            L.append(i['name'])
    return L

movies['crew'] = movies['crew'].apply(fetch_director)

# REMOVE SPACES
movies['genres'] = movies['genres'].apply(lambda x:[i.replace(" ","") for i in x])
movies['keywords'] = movies['keywords'].apply(lambda x:[i.replace(" ","") for i in x])
movies['cast'] = movies['cast'].apply(lambda x:[i.replace(" ","") for i in x])
movies['crew'] = movies['crew'].apply(lambda x:[i.replace(" ","") for i in x])

# CONVERT OVERVIEW TO LIST
movies['overview'] = movies['overview'].apply(lambda x:x.split())

# CREATE TAGS
movies['tags'] = movies['overview'] + movies['genres'] + movies['keywords'] + movies['cast'] + movies['crew']

# FINAL DATAFRAME
new = movies[['movie_id','title','tags']].copy()

# CONVERT LIST TO STRING
new['tags'] = new['tags'].apply(lambda x:" ".join(x))

# CONVERT TO LOWERCASE
new['tags'] = new['tags'].apply(lambda x:x.lower())

# TEXT VECTORIZATION
cv = CountVectorizer(max_features=5000, stop_words='english')

vectors = cv.fit_transform(new['tags']).toarray()

# CALCULATE COSINE SIMILARITY
similarity = cosine_similarity(vectors)

# RECOMMENDATION FUNCTION
def recommend(movie):
    try:
        movie_index = new[new['title'] == movie].index[0]

        distances = similarity[movie_index]

        movies_list = sorted(list(enumerate(distances)),
                             reverse=True,
                             key=lambda x:x[1])[1:6]

        print("\nRecommended Movies:\n")

        for i in movies_list:
            print(new.iloc[i[0]].title)

    except:
        print("Movie not found in dataset.")

# USER INPUT
movie_name = input("Enter movie name: ")

recommend(movie_name)