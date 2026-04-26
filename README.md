# Hybrid Movie Recommendation System
**Authors:** Fatima Riaz (23L-2637) · Mahnoor Naveed (23L-2516)  
**Project Type:** Data Mining + NLP  
**Language:** Python 3.10+

---

## Overview

A **Hybrid Movie Recommendation System** that combines Data Mining and Natural Language Processing to deliver intelligent, context-aware movie recommendations. The system is built on two primary data sources — **TMDB 5000** (rich textual metadata) and **MovieLens 25M** (25 million user ratings) — joined into a unified master dataset of **4,598 movies**.

**Two recommendation modes are supported:**
- **Movie-Based:** Given a movie title, returns the Top-10 most similar movies using cluster-gated hybrid similarity.
- **Keyword-Based:** Given free text (e.g. *"dark psychological thriller"*), searches the full catalogue and returns the Top-10 best matches.

---

## System Architecture

The pipeline is structured as eight sequential modules across two tracks:

```
Data Mining Track                     NLP Track
─────────────────                     ─────────
Module 1: Data Loading          →     (shared)
Module 2: Preprocessing         →     (shared)
Module 3: EDA                   →     (shared)
Module 4: K-Means Clustering         Module 6: NLP Feature Engineering
Module 5: Association Rules               ↓
         ↘                           Module 7: Recommendation Engine
          ──────────────────────────────────↗
                                     Module 8: Evaluation
```

---

## Datasets

| Dataset | Files | Purpose |
|---|---|---|
| **TMDB 5000** | `tmdb_5000_movies.csv`, `tmdb_5000_credits.csv` | Plot overviews, genres, keywords, cast/crew for NLP |
| **MovieLens 25M** | `ratings.csv`, `movies.csv`, `genome-scores.csv`, `genome-tags.csv`, `links.csv` | User ratings, genre backbone, 1,128-tag genome for keyword matching |

**Integration:** Joined via `links.csv` on `tmdbId`. Final dataset: **4,598 movies** after deduplication.

---

## Tech Stack

**Environment:** Python 3.10+ · Jupyter Notebook · VS Code · Google Colab (backup)

**Libraries:**
```bash
pip install pandas numpy scikit-learn nltk spacy gensim mlxtend \
            matplotlib seaborn wordcloud scipy rapidfuzz tqdm
python -m spacy download en_core_web_sm
```

```python
import nltk
nltk.download('stopwords')
nltk.download('wordnet')
```

---

## Project Structure

```
movie_recommendation_project/
├── data/
│   ├── raw/                        ← original downloaded files, never modified
│   │   ├── tmdb_5000_movies.csv
│   │   ├── tmdb_5000_credits.csv
│   │   └── ml-25m/
│   │       ├── movies.csv
│   │       ├── ratings.csv
│   │       ├── links.csv
│   │       ├── genome-scores.csv
│   │       └── genome-tags.csv
│   └── processed/                  ← generated artifacts
│       ├── master_raw.csv
│       ├── master_clean.csv        ← includes cluster_id, cluster_name
│       ├── genre_encoded.csv
│       ├── cluster_features.csv
│       ├── tfidf_matrix.pkl
│       ├── tfidf_vectorizer.pkl
│       ├── w2v_model.model
│       ├── w2v_vectors.npy
│       ├── genome_matrix.pkl
│       ├── genome_coverage_mask.npy
│       ├── genome_tag_names.csv
│       └── kmeans_model.pkl
├── notebooks/
│   ├── 01_data_loading.ipynb
│   ├── 02_preprocessing.ipynb
│   ├── 03_eda.ipynb
│   ├── 04_clustering.ipynb
│   ├── 05_association_rules.ipynb
│   ├── 06_nlp_features.ipynb
│   ├── 07_recommendation_engine.ipynb
│   └── 08_evaluation.ipynb
├── outputs/
│   ├── clustering/
│   ├── eda/
│   ├── nlp/
│   ├── association_rules/
│   ├── recommendations/
│   └── results/
└── README.md
```

---

## Module Summary

### Module 1 — Data Loading ✅
Loads and joins all 7 source files. Aggregates 25M ratings to per-movie averages. Outputs `master_raw.csv` (4,602 rows), `genome_tags.csv`, and `genome_scores_filtered.csv`.

### Module 2 — Preprocessing ✅
Cleans and enriches the dataset: JSON parsing of genres/keywords/crew, runtime imputation, MinMaxScaler normalisation, one-hot genre encoding (20 categories), and text corpus construction (title + overview + genres + keywords + director → lemmatised). Final dataset: **4,598 movies**.

### Module 3 — EDA ✅
12 charts saved to `outputs/eda/`: rating distributions, genre frequency, genre co-occurrence heatmap, decade trends, runtime distribution, director analysis, language split, and feature correlation matrix. Drama dominates at 48.2% of all movies; average MovieLens rating ≈ 3.5.

### Module 4 — K-Means Clustering ✅
Clusters movies by genre profile using a 20-column binary genre matrix. Elbow + silhouette analysis over K=2–15 selects **K=8** — the last meaningful inflection point before diminishing returns. K=15 produced duplicate cluster labels (over-segmentation). Final silhouette score: **0.2405** | Inertia: **4,581.95**.

| Cluster | Name | Count | Avg Rating |
|---|---|---|---|
| 0 | Romance & Drama | 573 | 3.209 |
| 1 | Comedy & Romance | 902 | 3.150 |
| 2 | Crime & Action | 277 | 3.149 |
| 3 | Drama & Comedy | 1,027 | 3.227 |
| 4 | Action & Adventure | 587 | 3.117 |
| 5 | Horror & Thriller | 447 | 3.147 |
| 6 | Family & Animation | 337 | 3.104 |
| 7 | Drama & Thriller | 448 | 3.233 |

### Module 5 — Association Rule Mining ✅
Applies Apriori (mlxtend) on genre transactions with `min_support=0.04`, `min_confidence=0.40`, `min_lift=1.0`. Extracts **20 rules** from 38 frequent itemsets. Avg lift = **2.269**; 12/20 rules have lift ≥ 2.0.

Top rules: `Animation → Family` (conf=0.845, lift=**7.90**) · `Mystery → Thriller` (lift=2.58) · `Crime, Drama → Thriller` (lift=2.23)

### Module 6 — NLP Feature Engineering ✅
Builds three complementary movie representations:
- **TF-IDF** — 4,598 × 10,000 sparse matrix (unigrams + bigrams, sublinear_tf)
- **Word2Vec** — 4,598 × 100 dense matrix (Skip-Gram, 30 epochs, vocab=22,048)
- **Tag Genome** — 4,598 × 1,128 dense matrix (88.2% coverage; 542 movies fall back to TF-IDF)

Sanity check (cosine similarity): The Dark Knight vs Batman Begins — TF-IDF: 0.385 · W2Vec: 0.931 · Genome: **0.951**

### Module 7 — Recommendation Engine ✅
Combines all three representations into a weighted hybrid score. Fuzzy title matching (RapidFuzz) handles partial/misspelled queries.

**Hybrid weights:**
```
Mode 1 (genome available):  0.45 × TF-IDF + 0.20 × W2Vec + 0.35 × Genome
Mode 1 (no genome):         0.65 × TF-IDF + 0.35 × W2Vec
Mode 2 (genome match):      0.55 × TF-IDF + 0.45 × Genome
Mode 2 (no match):          1.00 × TF-IDF
```

Mode 1 gates candidates to the same K-Means cluster before scoring (narrows from 4,598 to ~300–1,000). Mode 2 searches the full catalogue.

### Module 8 — Evaluation ✅
Precision@10 computed over 20 test queries using genre overlap as relevance proxy.

| Component | Metric | Result |
|---|---|---|
| Clustering | Silhouette Score (K=8) | 0.2198 |
| Association Rules | Avg Lift | 2.269 |
| Association Rules | Rules with Lift ≥ 2.0 | 12 / 20 |
| TF-IDF | ≥1 Genre Match Rate (Top-10) | 82% |
| Word2Vec | ≥1 Genre Match Rate (Top-10) | 92% |
| Mode 1 Recommendation | Avg Precision@10 | **93%** |
| Mode 2 Recommendation | Avg Precision@10 | **97%** |
| Overall | Avg Precision@10 (20 queries) | **95%** |

---

## Installation

```bash
git clone https://github.com/yourusername/movie_recommendation_project.git
cd movie_recommendation_project
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

---

## Usage

Run notebooks in order:

```
01 → 02 → 03 → 04 → 05 → 06 → 07 → 08
```

**Quick example (after running all notebooks):**
```python
# Movie-based
from notebooks.recommend import recommend_by_movie
recommend_by_movie("The Dark Knight", top_n=10)

# Keyword-based
from notebooks.recommend import recommend_by_keyword
recommend_by_keyword("dark psychological thriller", top_n=10)
```
