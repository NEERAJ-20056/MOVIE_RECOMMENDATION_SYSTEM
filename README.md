# Movie Recommendation System

## Overview
This project is a content-based Movie Recommendation System built using Python and Machine Learning techniques. The system recommends movies similar to the movie entered by the user.

## Features
- Recommends similar movies
- Uses content-based filtering
- Uses cosine similarity for recommendation
- Processes movie genres, keywords, cast, and director information

## Technologies Used
- Python
- Pandas
- Scikit-learn
- CountVectorizer
- Cosine Similarity

## Dataset Used
TMDB 5000 Movie Dataset

Files:
- tmdb_5000_movies.csv
- tmdb_5000_credits.csv

## Project Workflow
1. Load datasets
2. Merge movie and credits datasets
3. Data preprocessing
4. Extract important features
5. Convert text data into vectors
6. Calculate cosine similarity
7. Recommend similar movies

## Machine Learning Concepts Used
- Natural Language Processing (NLP)
- Feature Engineering
- Vectorization
- Cosine Similarity
- Content-Based Filtering

## How to Run the Project

### Step 1
Install required libraries

```bash
pip install pandas numpy scikit-learn
run the project: 
python app.py
Enter a movie name

Example:

Avatar
Example Output

Recommended Movies:

Titan A.E.
Independence Day
Small Soldiers
Aliens vs Predator: Requiem
Ender's Game
Future Improvements
Add Streamlit UI
Add movie posters
Deploy as web application
Improve recommendation accuracy
Author :-Neeraj