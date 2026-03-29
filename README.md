# Hybrid Movie Recommendation System
**Authors:** Fatima Riaz · Mahnoor Naveed  
**Project Type:** Data Mining + NLP  
**Language:** Python 3.10+

---
(Incomplete readme)
---

## Overview

A **Hybrid Movie Recommendation System** combining:

- **Data Mining:** K-Means clustering + Apriori association rules  
- **NLP:** TF-IDF + Word2Vec for semantic similarity  

The system filters movies using clusters and ranks them using cosine similarity on textual features.

---

## Datasets

- **TMDB 5000:** movie metadata (plot, genres, cast)  
- **MovieLens 25M:** ratings, tags, links  

**Integration:** via `links.csv` (`movieId → tmdbId`)  
**Final dataset:** ~4,600 movies

---

## Tech Stack

**Tools:** Jupyter Notebook, VS Code, Google Colab  

**Libraries:**
```
pip install pandas numpy scikit-learn nltk spacy gensim mlxtend matplotlib seaborn
python -m spacy download en_core_web_sm
```

---

## Project Structure

```
movie_recommendation_project/
├── data/
│   ├── raw/
│   └── processed/
├── notebooks/
│   ├── 01_data_loading.ipynb
│   ├── 02_preprocessing.ipynb
│   ├── 03_eda.ipynb
│   ├── 04_clustering.ipynb
│   ├── 05_association_rules.ipynb
│   ├── 06_nlp_features.ipynb
│   ├── 07_recommendation_engine.ipynb
│   |── 08_evaluation.ipynb
|__ outputs/
└── README.md
```

---

## Workflow

1. Data loading & merging  
2. Preprocessing & feature engineering  
3. Exploratory Data Analysis  
4. Clustering (K-Means)  
5. Association rules (Apriori)  
6. NLP features (TF-IDF, Word2Vec)  
7. Recommendation engine  
8. Evaluation  

---

## Progress

- Completed: Data loading, preprocessing, EDA, association rules  
- In Progress: Clustering  
- Pending: NLP, recommendation system, evaluation  

---

## Installation

```
git clone https://github.com/yourusername/movie_recommendation_project.git
cd movie_recommendation_project
pip install -r requirements.txt
```

---

## Usage

Run notebooks in order:

```
01 → 02 → 03 → 04 → 05 → 06 → 07 → 08
```

---

## Contributors

- Fatima Riaz: Data Mining, Clustering  
- Mahnoor Naveed: NLP, Recommendation System  

---
