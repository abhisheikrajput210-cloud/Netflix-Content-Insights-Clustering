# Netflix Movies and TV Shows Clustering

## Project Overview

This project uses unsupervised machine learning to group Netflix movies and TV shows based on their content characteristics. The goal is to identify similarities between titles using information such as genres, countries, ratings, and descriptions.

The project explores how clustering algorithms can organize content into meaningful groups without using predefined labels.

## Dataset

- **Dataset:** Netflix Movies and TV Shows
- **Records:** 7,787
- **Original features:** 12
- **Movies:** 5,377
- **TV Shows:** 2,410

The dataset contains information such as title, content type, director, cast, country, release year, rating, duration, genres, and description.

## Project Structure

```text
Netflix Clustering Project/
│
├── data/
│   └── NETFLIX MOVIES AND TV SHOWS CLUSTERING.csv
│
├── notebooks/
│   ├── Netflix_EDA.ipynb
│   └── Netflix_ML_Clustering.ipynb
│
├── outputs/
│   ├── eda/
│   │   ├── visualizations/
│   │   └── analysis_results/
│   │
│   ├── models/
│   │   ├── kmeans/
│   │   └── agglomerative/
│   │
│   ├── clustering_results/
│   └── reports/
│
├── requirements.txt
└── README.md
```

## Technologies Used

- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- SciPy
- Joblib
- Jupyter Notebook

## Project Workflow

### 1. Data Cleaning
- Checked missing values and duplicate records.
- Handled missing ratings.
- Processed country and genre information.
- Converted date and duration columns into useful formats.

### 2. Exploratory Data Analysis
Performed analysis and visualizations to understand:
- Movies and TV Shows distribution.
- Release-year trends.
- Content ratings.
- Popular genres and countries.
- Movie durations and TV Show seasons.
- Content addition trends.
- Genre relationships and content diversity.

### 3. Feature Engineering
Prepared numerical features for clustering using:
- Multi-hot encoding for genres and countries.
- One-hot encoding for ratings.
- Standardization of numerical features.
- TF-IDF vectorization for descriptions.
- Truncated SVD for reducing text-feature dimensions.

### 4. Clustering
Explored K-Means and Agglomerative Clustering and compared different feature combinations.

The final experiment, E6, used:
- Genres
- Countries
- Ratings
- Description-based features

The explicit content-type and duration features were excluded to reduce direct separation based on whether a title was a movie or TV show.

### 5. Final Model
The final candidate model uses **K-Means with 4 clusters**.

PCA was used to visualize the resulting clusters in two dimensions. The PCA visualization is for presentation; clustering was performed using the original 275-dimensional feature matrix.

## Final Model Results

| Metric | Result |
|---|---:|
| Algorithm | K-Means |
| Number of clusters | 4 |
| Feature matrix | 7,787 × 275 |
| Inertia | 21,833.2591 |
| Silhouette Score | 0.2118 |
| Davies-Bouldin Index | 2.8439 |
| Calinski-Harabasz Index | 569.6195 |

### Cluster Distribution

| Cluster | Number of Titles |
|---|---:|
| Cluster 0 | 2,174 |
| Cluster 1 | 2,863 |
| Cluster 2 | 806 |
| Cluster 3 | 1,944 |

The clusters show different combinations of genres and content characteristics. They were given descriptive interpretations based on their dominant genres:

- Cluster 0: Family & Entertainment
- Cluster 1: International Drama & Entertainment
- Cluster 2: Documentary & Informational
- Cluster 3: International Movies & Drama

These names are interpretations of the clusters, not predefined dataset labels.

## Limitations

- The dataset does not contain viewer ratings, watch history, or user preferences.
- Therefore, this project groups titles based on content similarity rather than individual viewer preferences.
- The silhouette score indicates that cluster separation is modest, so the groups should be treated as exploratory.
- Some genres and content characteristics overlap across clusters.

## Conclusion

This project demonstrates how unsupervised machine learning can be applied to a real-world entertainment dataset. Through data cleaning, exploratory analysis, feature engineering, and clustering, Netflix titles were grouped into four content-based clusters.

The project provides practical experience with Python, data analysis, text processing, dimensionality reduction, and clustering algorithms.