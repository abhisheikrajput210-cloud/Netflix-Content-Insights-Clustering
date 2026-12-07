"""
Netflix Movies & TV Shows – EDA + Clustering Dashboard
Streamlit app covering 15 exploratory analyses and unsupervised clustering experiments.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.decomposition import TruncatedSVD, PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
)
from sklearn.preprocessing import MultiLabelBinarizer, StandardScaler, normalize

# -----------------------------------------------------------------------------
# Page config
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Netflix EDA & Clustering Dashboard",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for cleaner look
st.markdown(
    """
    <style>
    .main-header {font-size: 2.2rem; font-weight: 700; color: #E50914;}
    .sub-header {font-size: 1.3rem; font-weight: 600; margin-top: 1rem;}
    .metric-card {background: #1a1a1a; padding: 1rem; border-radius: 8px;}
    div[data-testid="stMetricValue"] {font-size: 1.6rem;}
    </style>
    """,
    unsafe_allow_html=True,
)

# -----------------------------------------------------------------------------
# Data loading & cleaning
# -----------------------------------------------------------------------------
DATA_CANDIDATES = [
    Path("data") / "NETFLIX MOVIES AND TV SHOWS CLUSTERING.csv",
    Path("../data") / "NETFLIX MOVIES AND TV SHOWS CLUSTERING.csv",
    Path(__file__).resolve().parent / "data" / "NETFLIX MOVIES AND TV SHOWS CLUSTERING.csv",
    Path("/home/workdir/artifacts/data/NETFLIX MOVIES AND TV SHOWS CLUSTERING.csv"),
]


@st.cache_data(show_spinner="Loading Netflix dataset…")
def load_raw_data() -> pd.DataFrame:
    path = next((p for p in DATA_CANDIDATES if p.exists()), None)
    if path is None:
        st.error(
            "Dataset not found. Place "
            "`NETFLIX MOVIES AND TV SHOWS CLUSTERING.csv` in a `data/` folder."
        )
        st.stop()
    df = pd.read_csv(path, encoding="utf-8-sig", low_memory=False)
    return df


@st.cache_data(show_spinner="Cleaning data…")
def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    netflix = df.copy()

    # Basic fills
    for col in ["director", "cast", "country", "rating"]:
        if col in netflix.columns:
            netflix[col] = netflix[col].fillna("Unknown")

    # date_added
    netflix["date_added"] = pd.to_datetime(netflix["date_added"], errors="coerce")
    netflix["year_added"] = netflix["date_added"].dt.year
    netflix["month_added"] = netflix["date_added"].dt.month

    # duration parsing
    def parse_duration(row):
        dur = str(row["duration"])
        m = re.search(r"(\d+)", dur)
        return int(m.group(1)) if m else np.nan

    netflix["duration_value"] = netflix.apply(parse_duration, axis=1)
    netflix["movie_duration"] = np.where(
        netflix["type"] == "Movie", netflix["duration_value"], np.nan
    )
    netflix["tv_seasons"] = np.where(
        netflix["type"] == "TV Show", netflix["duration_value"], np.nan
    )

    # genres as list
    netflix["genre_list"] = (
        netflix["listed_in"]
        .fillna("")
        .str.split(",")
        .apply(lambda xs: [g.strip() for g in xs if g.strip()])
    )

    # primary country
    netflix["primary_country"] = (
        netflix["country"]
        .fillna("Unknown")
        .astype(str)
        .str.split(",")
        .str[0]
        .str.strip()
        .replace("", "Unknown")
    )

    # description length
    netflix["description_length"] = netflix["description"].fillna("").str.len()
    netflix["word_count"] = (
        netflix["description"].fillna("").str.split().str.len()
    )

    # rating fill remaining
    netflix["rating"] = netflix["rating"].fillna("Unknown")

    return netflix


# -----------------------------------------------------------------------------
# Feature engineering for clustering (cached)
# -----------------------------------------------------------------------------
@st.cache_data(show_spinner="Building feature matrices (first run may take ~30–60s)…")
def build_feature_matrices(netflix: pd.DataFrame):
    """Return normalized feature groups and experiment matrices (E1–E6)."""
    df = netflix.copy()

    # --- Genre multi-hot ---
    mlb = MultiLabelBinarizer()
    genre_matrix = mlb.fit_transform(df["genre_list"])
    genre_matrix = normalize(genre_matrix.astype(float), norm="l2")

    # --- Country (primary, top + other) ---
    top_countries = df["primary_country"].value_counts().nlargest(20).index.tolist()
    df["country_feat"] = df["primary_country"].where(
        df["primary_country"].isin(top_countries), "Other"
    )
    country_dummies = pd.get_dummies(df["country_feat"], prefix="country")
    country_matrix = normalize(country_dummies.values.astype(float), norm="l2")

    # --- Type ---
    type_dummies = pd.get_dummies(df["type"], prefix="type")
    type_matrix = normalize(type_dummies.values.astype(float), norm="l2")

    # --- Rating ---
    rating_dummies = pd.get_dummies(df["rating"].fillna("Unknown"), prefix="rating")
    rating_matrix = normalize(rating_dummies.values.astype(float), norm="l2")

    # --- Numerical: release_year, duration ---
    num_df = pd.DataFrame(
        {
            "release_year": df["release_year"].fillna(df["release_year"].median()),
            "duration_value": df["duration_value"].fillna(
                df["duration_value"].median()
            ),
        }
    )
    scaler = StandardScaler()
    num_scaled = scaler.fit_transform(num_df)
    numerical_matrix = normalize(num_scaled, norm="l2")

    # --- Description TF-IDF + SVD ---
    tfidf = TfidfVectorizer(
        max_features=5000,
        stop_words="english",
        ngram_range=(1, 2),
        min_df=3,
        max_df=0.9,
    )
    desc_tfidf = tfidf.fit_transform(df["description"].fillna(""))
    n_comp = min(100, desc_tfidf.shape[1] - 1, desc_tfidf.shape[0] - 1)
    svd = TruncatedSVD(n_components=n_comp, random_state=42)
    desc_svd = svd.fit_transform(desc_tfidf)
    description_matrix = normalize(desc_svd, norm="l2")

    groups = {
        "genre": genre_matrix,
        "country": country_matrix,
        "type": type_matrix,
        "rating": rating_matrix,
        "numerical": numerical_matrix,
        "description": description_matrix,
    }

    # Equal-ish weights (can be tuned)
    weights = {
        "genre": 1.0,
        "country": 0.8,
        "type": 0.6,
        "rating": 0.7,
        "numerical": 0.5,
        "description": 1.2,
    }

    experiment_defs = {
        "E1_Metadata_Baseline": ["genre", "country", "type", "rating", "numerical"],
        "E2_Hybrid_Model": [
            "genre",
            "country",
            "type",
            "rating",
            "numerical",
            "description",
        ],
        "E3_Content_Focused": ["genre", "description"],
        "E4_Without_Country": [
            "genre",
            "type",
            "rating",
            "numerical",
            "description",
        ],
        "E5_No_Type": ["genre", "country", "rating", "numerical", "description"],
        "E6_Final": ["genre", "country", "rating", "description"],
    }

    matrices = {}
    for name, keys in experiment_defs.items():
        mats = [groups[k] * weights[k] for k in keys]
        matrices[name] = np.hstack(mats)

    return groups, matrices, experiment_defs


@st.cache_data(show_spinner="Running clustering experiments…")
def run_clustering_experiments(matrices: dict, sample_size: int = 3000):
    """Run K-Means (and Agglomerative on sample) for each experiment."""
    rng = np.random.RandomState(42)
    n = next(iter(matrices.values())).shape[0]
    sample_idx = rng.choice(n, size=min(sample_size, n), replace=False)

    results = []
    labels_store = {}

    # Prefer K from silhouette on E6 / hybrid; we evaluate a small range
    k_range = range(2, 9)

    for exp_name, X in matrices.items():
        X_sample = X[sample_idx]

        best_k = 4
        best_sil = -1
        k_metrics = []

        for k in k_range:
            km = KMeans(
                n_clusters=k,
                init="k-means++",
                n_init=10,
                max_iter=200,
                random_state=42,
            )
            labs = km.fit_predict(X_sample)
            sil = silhouette_score(
                X_sample, labs, metric="cosine", sample_size=min(2000, len(labs))
            )
            db = davies_bouldin_score(X_sample, labs)
            ch = calinski_harabasz_score(X_sample, labs)
            k_metrics.append(
                {
                    "K": k,
                    "Silhouette": sil,
                    "Davies-Bouldin": db,
                    "Calinski-Harabasz": ch,
                    "Inertia": km.inertia_,
                }
            )
            if sil > best_sil:
                best_sil = sil
                best_k = k

        # Final K-Means on full data for this experiment (using best_k)
        km_full = KMeans(
            n_clusters=best_k,
            init="k-means++",
            n_init=15,
            max_iter=300,
            random_state=42,
        )
        full_labels = km_full.fit_predict(X)

        # Metrics on sample for fair comparison
        km_s = KMeans(
            n_clusters=best_k,
            init="k-means++",
            n_init=10,
            max_iter=200,
            random_state=42,
        )
        s_labs = km_s.fit_predict(X_sample)
        sil = silhouette_score(
            X_sample, s_labs, metric="cosine", sample_size=min(2000, len(s_labs))
        )
        db = davies_bouldin_score(X_sample, s_labs)
        ch = calinski_harabasz_score(X_sample, s_labs)

        results.append(
            {
                "Experiment": exp_name,
                "Algorithm": "K-Means",
                "Best_K": best_k,
                "Silhouette Score": round(sil, 4),
                "Davies-Bouldin": round(db, 4),
                "Calinski-Harabasz": round(ch, 2),
                "n_features": X.shape[1],
            }
        )
        labels_store[exp_name] = full_labels

        # Agglomerative on sample only (memory)
        try:
            agg = AgglomerativeClustering(n_clusters=best_k, linkage="ward")
            # Ward needs euclidean; use L2-normalized features
            a_labs = agg.fit_predict(X_sample)
            a_sil = silhouette_score(
                X_sample, a_labs, metric="euclidean", sample_size=min(2000, len(a_labs))
            )
            a_db = davies_bouldin_score(X_sample, a_labs)
            a_ch = calinski_harabasz_score(X_sample, a_labs)
            results.append(
                {
                    "Experiment": exp_name,
                    "Algorithm": "Agglomerative",
                    "Best_K": best_k,
                    "Silhouette Score": round(a_sil, 4),
                    "Davies-Bouldin": round(a_db, 4),
                    "Calinski-Harabasz": round(a_ch, 2),
                    "n_features": X.shape[1],
                }
            )
        except Exception:
            pass

    comparison_df = pd.DataFrame(results)
    return comparison_df, labels_store, sample_idx


# -----------------------------------------------------------------------------
# Helper plot functions
# -----------------------------------------------------------------------------
def plot_bar(series, title, xlabel, ylabel, color="#E50914", horizontal=False):
    dfp = series.reset_index()
    dfp.columns = [xlabel, ylabel]
    if horizontal:
        fig = px.bar(
            dfp,
            x=ylabel,
            y=xlabel,
            orientation="h",
            title=title,
            color_discrete_sequence=[color],
        )
        fig.update_layout(yaxis={"categoryorder": "total ascending"})
    else:
        fig = px.bar(
            dfp, x=xlabel, y=ylabel, title=title, color_discrete_sequence=[color]
        )
    fig.update_layout(margin=dict(t=50, b=40), height=420)
    return fig


def plot_pie(series, title):
    fig = px.pie(
        values=series.values,
        names=series.index,
        title=title,
        color_discrete_sequence=px.colors.qualitative.Set2,
        hole=0.35,
    )
    fig.update_layout(height=420, margin=dict(t=50, b=20))
    return fig


# -----------------------------------------------------------------------------
# Sidebar navigation
# -----------------------------------------------------------------------------
st.sidebar.markdown("## 🎬 Netflix Dashboard")
st.sidebar.markdown("---")

section = st.sidebar.radio(
    "Navigate",
    [
        "🏠 Overview",
        "📊 EDA 01 – Type Distribution",
        "📊 EDA 02 – Release Year Trends",
        "📊 EDA 03 – Content Ratings",
        "📊 EDA 04 – Top Genres",
        "📊 EDA 05 – Genre Combinations",
        "📊 EDA 06 – Country Distribution",
        "📊 EDA 07 – Country × Genre",
        "📊 EDA 08 – Movie Duration",
        "📊 EDA 09 – TV Seasons",
        "📊 EDA 10 – Content Addition Trends",
        "📊 EDA 11 – Release vs Added Year",
        "📊 EDA 12 – Ratings Across Periods",
        "📊 EDA 13 – Genre Co-occurrence",
        "📊 EDA 14 – Description Text",
        "📊 EDA 15 – Genre Diversity by Year",
        "🤖 Clustering Models & Comparison",
        "🏆 Final Model (E6) Insights",
    ],
)

st.sidebar.markdown("---")
st.sidebar.info(
    "Dataset: Netflix Movies & TV Shows (7,787 titles). "
    "EDA + K-Means / Agglomerative clustering."
)

# -----------------------------------------------------------------------------
# Load data
# -----------------------------------------------------------------------------
raw = load_raw_data()
df = clean_data(raw)

# -----------------------------------------------------------------------------
# OVERVIEW
# -----------------------------------------------------------------------------
if section == "🏠 Overview":
    st.markdown(
        '<p class="main-header">Netflix Movies & TV Shows Dashboard</p>',
        unsafe_allow_html=True,
    )
    st.markdown(
        """
        This interactive dashboard presents **15 exploratory data analyses** and
        **unsupervised clustering experiments** (K-Means & Agglomerative) on the
        Netflix catalogue.
        """
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Titles", f"{len(df):,}")
    c2.metric("Movies", f"{(df['type']=='Movie').sum():,}")
    c3.metric("TV Shows", f"{(df['type']=='TV Show').sum():,}")
    c4.metric("Features", df.shape[1])

    st.markdown("### Dataset preview")
    st.dataframe(
        df[
            [
                "show_id",
                "type",
                "title",
                "country",
                "release_year",
                "rating",
                "duration",
                "listed_in",
            ]
        ].head(10),
        use_container_width=True,
    )

    st.markdown("### Missing values")
    miss = (
        raw.isnull()
        .sum()
        .to_frame("Missing")
        .query("Missing > 0")
        .sort_values("Missing", ascending=False)
    )
    miss["%"] = (miss["Missing"] / len(raw) * 100).round(2)
    st.dataframe(miss, use_container_width=True)

    st.markdown("### Project objectives")
    st.markdown(
        """
        - Understand content distribution, genres, ratings, countries, and release patterns  
        - Prepare clean features for unsupervised learning  
        - Compare feature configurations (E1–E6) with K-Means and Agglomerative clustering  
        - Interpret the final content clusters (E6)
        """
    )

# -----------------------------------------------------------------------------
# EDA 01 – Type distribution
# -----------------------------------------------------------------------------
elif section == "📊 EDA 01 – Type Distribution":
    st.markdown("## EDA 01 – Distribution of Movies and TV Shows")
    st.write(
        "Share of Movies vs TV Shows in the Netflix catalogue. Movies dominate the library."
    )
    counts = df["type"].value_counts()
    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(plot_pie(counts, "Movies vs TV Shows"), use_container_width=True)
    with col2:
        st.plotly_chart(
            plot_bar(counts, "Count by Content Type", "Type", "Count"),
            use_container_width=True,
        )
    st.dataframe(
        counts.to_frame("Count").assign(Percentage=lambda x: (x["Count"] / x["Count"].sum() * 100).round(2)),
        use_container_width=True,
    )

# -----------------------------------------------------------------------------
# EDA 02 – Release year
# -----------------------------------------------------------------------------
elif section == "📊 EDA 02 – Release Year Trends":
    st.markdown("## EDA 02 – Content Release-Year Trends")
    st.write(
        "Original release years of titles. Content volume rises sharply in the 2010s."
    )
    year_counts = df["release_year"].value_counts().sort_index()
    fig = px.area(
        x=year_counts.index,
        y=year_counts.values,
        labels={"x": "Release Year", "y": "Number of Titles"},
        title="Titles by Original Release Year",
        color_discrete_sequence=["#E50914"],
    )
    st.plotly_chart(fig, use_container_width=True)

    by_type = (
        df.groupby(["release_year", "type"]).size().reset_index(name="count")
    )
    fig2 = px.line(
        by_type,
        x="release_year",
        y="count",
        color="type",
        title="Release Year Trends by Content Type",
        markers=True,
    )
    st.plotly_chart(fig2, use_container_width=True)

# -----------------------------------------------------------------------------
# EDA 03 – Ratings
# -----------------------------------------------------------------------------
elif section == "📊 EDA 03 – Content Ratings":
    st.markdown("## EDA 03 – Distribution of Content Ratings")
    st.write("Maturity ratings across the catalogue. TV-MA and TV-14 are most common.")
    rating_counts = df["rating"].value_counts()
    st.plotly_chart(
        plot_bar(rating_counts, "Content Ratings", "Rating", "Count"),
        use_container_width=True,
    )
    ct = pd.crosstab(df["rating"], df["type"])
    fig = px.bar(ct, barmode="group", title="Ratings by Content Type")
    st.plotly_chart(fig, use_container_width=True)

# -----------------------------------------------------------------------------
# EDA 04 – Top genres
# -----------------------------------------------------------------------------
elif section == "📊 EDA 04 – Top Genres":
    st.markdown("## EDA 04 – Top 15 Genres on Netflix")
    st.write("Individual genre labels after exploding multi-label `listed_in`.")
    genres = df.explode("genre_list")
    top = genres["genre_list"].value_counts().head(15)
    st.plotly_chart(
        plot_bar(top, "Top 15 Genres", "Genre", "Titles", horizontal=True),
        use_container_width=True,
    )
    st.dataframe(top.to_frame("Title Count"), use_container_width=True)

# -----------------------------------------------------------------------------
# EDA 05 – Genre combinations
# -----------------------------------------------------------------------------
elif section == "📊 EDA 05 – Genre Combinations":
    st.markdown("## EDA 05 – Most Common Genre Combinations")
    st.write("Most frequent exact `listed_in` strings (multi-genre combinations).")
    combos = df["listed_in"].value_counts().head(15)
    st.plotly_chart(
        plot_bar(combos, "Top 15 Genre Combinations", "Combination", "Count", horizontal=True),
        use_container_width=True,
    )

# -----------------------------------------------------------------------------
# EDA 06 – Countries
# -----------------------------------------------------------------------------
elif section == "📊 EDA 06 – Country Distribution":
    st.markdown("## EDA 06 – Country-wise Content Distribution")
    st.write("Primary production country (first listed). United States leads by a large margin.")
    top_c = df["primary_country"].value_counts().head(15)
    st.plotly_chart(
        plot_bar(top_c, "Top 15 Production Countries", "Country", "Titles", horizontal=True),
        use_container_width=True,
    )
    # by type
    ct = (
        df[df["primary_country"].isin(top_c.index)]
        .groupby(["primary_country", "type"])
        .size()
        .reset_index(name="count")
    )
    fig = px.bar(
        ct,
        x="primary_country",
        y="count",
        color="type",
        barmode="group",
        title="Top Countries – Movies vs TV Shows",
        category_orders={"primary_country": top_c.index.tolist()},
    )
    st.plotly_chart(fig, use_container_width=True)

# -----------------------------------------------------------------------------
# EDA 07 – Country × Genre
# -----------------------------------------------------------------------------
elif section == "📊 EDA 07 – Country × Genre":
    st.markdown("## EDA 07 – Country-wise Genre Analysis")
    st.write("Top genres within selected production countries.")
    countries = st.multiselect(
        "Select countries",
        options=df["primary_country"].value_counts().head(12).index.tolist(),
        default=["United States", "India", "United Kingdom"],
    )
    if countries:
        sub = df[df["primary_country"].isin(countries)].explode("genre_list")
        pivot = (
            sub.groupby(["primary_country", "genre_list"])
            .size()
            .reset_index(name="count")
        )
        # keep top genres overall among selection
        top_g = sub["genre_list"].value_counts().head(12).index
        pivot = pivot[pivot["genre_list"].isin(top_g)]
        fig = px.bar(
            pivot,
            x="genre_list",
            y="count",
            color="primary_country",
            barmode="group",
            title="Genre counts by Country",
        )
        fig.update_layout(xaxis_tickangle=-40, height=480)
        st.plotly_chart(fig, use_container_width=True)

# -----------------------------------------------------------------------------
# EDA 08 – Movie duration
# -----------------------------------------------------------------------------
elif section == "📊 EDA 08 – Movie Duration":
    st.markdown("## EDA 08 – Movie Duration Analysis")
    st.write("Running time (minutes) for movies only.")
    movies = df[df["type"] == "Movie"].dropna(subset=["movie_duration"])
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Median duration", f"{movies['movie_duration'].median():.0f} min")
        st.metric("Mean duration", f"{movies['movie_duration'].mean():.1f} min")
    with col2:
        st.metric("Min", f"{movies['movie_duration'].min():.0f} min")
        st.metric("Max", f"{movies['movie_duration'].max():.0f} min")
    fig = px.histogram(
        movies,
        x="movie_duration",
        nbins=40,
        title="Movie Duration Distribution (minutes)",
        color_discrete_sequence=["#E50914"],
    )
    st.plotly_chart(fig, use_container_width=True)
    fig2 = px.box(movies, y="movie_duration", title="Movie Duration Box Plot")
    st.plotly_chart(fig2, use_container_width=True)

# -----------------------------------------------------------------------------
# EDA 09 – TV seasons
# -----------------------------------------------------------------------------
elif section == "📊 EDA 09 – TV Seasons":
    st.markdown("## EDA 09 – TV Show Season Analysis")
    st.write("Number of seasons for TV Shows. Most shows have only 1 season.")
    tv = df[df["type"] == "TV Show"].dropna(subset=["tv_seasons"])
    season_counts = tv["tv_seasons"].value_counts().sort_index()
    st.plotly_chart(
        plot_bar(
            season_counts.head(15),
            "TV Shows by Number of Seasons",
            "Seasons",
            "Count",
        ),
        use_container_width=True,
    )
    st.write(
        f"**Median seasons:** {tv['tv_seasons'].median():.0f} · "
        f"**Mean:** {tv['tv_seasons'].mean():.2f}"
    )

# -----------------------------------------------------------------------------
# EDA 10 – Date added
# -----------------------------------------------------------------------------
elif section == "📊 EDA 10 – Content Addition Trends":
    st.markdown("## EDA 10 – Netflix Content Addition Trends")
    st.write("When titles were added to the Netflix platform (`date_added`).")
    added = df.dropna(subset=["year_added"])
    yearly = added["year_added"].value_counts().sort_index()
    fig = px.bar(
        x=yearly.index.astype(int),
        y=yearly.values,
        labels={"x": "Year Added", "y": "Titles Added"},
        title="Titles Added to Netflix by Year",
        color_discrete_sequence=["#E50914"],
    )
    st.plotly_chart(fig, use_container_width=True)

    monthly = (
        added.groupby(["year_added", "month_added"]).size().reset_index(name="count")
    )
    monthly["year_added"] = monthly["year_added"].astype(int)
    fig2 = px.line(
        monthly,
        x="month_added",
        y="count",
        color="year_added",
        title="Monthly Addition Patterns by Year",
        markers=True,
    )
    st.plotly_chart(fig2, use_container_width=True)

# -----------------------------------------------------------------------------
# EDA 11 – Release vs added
# -----------------------------------------------------------------------------
elif section == "📊 EDA 11 – Release vs Added Year":
    st.markdown("## EDA 11 – Release Year vs Netflix Addition Year")
    st.write(
        "Relationship between original release year and the year a title was added to Netflix."
    )
    sub = df.dropna(subset=["year_added"]).copy()
    sub["lag"] = sub["year_added"] - sub["release_year"]
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Median lag (years)", f"{sub['lag'].median():.0f}")
    with col2:
        st.metric("Mean lag (years)", f"{sub['lag'].mean():.1f}")
    fig = px.scatter(
        sub.sample(min(2000, len(sub)), random_state=42),
        x="release_year",
        y="year_added",
        color="type",
        opacity=0.5,
        title="Release Year vs Year Added to Netflix",
        labels={"release_year": "Release Year", "year_added": "Year Added"},
    )
    st.plotly_chart(fig, use_container_width=True)
    fig2 = px.histogram(
        sub[sub["lag"].between(0, 40)],
        x="lag",
        nbins=40,
        title="Distribution of Years Between Release and Netflix Addition",
        color_discrete_sequence=["#E50914"],
    )
    st.plotly_chart(fig2, use_container_width=True)

# -----------------------------------------------------------------------------
# EDA 12 – Ratings across periods
# -----------------------------------------------------------------------------
elif section == "📊 EDA 12 – Ratings Across Periods":
    st.markdown("## EDA 12 – Content Rating Patterns Across Release Periods")
    st.write("How maturity ratings shift across release eras.")

    def era(y):
        if y < 1990:
            return "Before 1990"
        if y < 2000:
            return "1990s"
        if y < 2010:
            return "2000s"
        if y < 2015:
            return "2010–2014"
        return "2015+"

    tmp = df.copy()
    tmp["era"] = tmp["release_year"].apply(era)
    ct = pd.crosstab(tmp["era"], tmp["rating"], normalize="index") * 100
    # order eras
    order = ["Before 1990", "1990s", "2000s", "2010–2014", "2015+"]
    ct = ct.reindex([e for e in order if e in ct.index])
    fig = px.imshow(
        ct.T,
        aspect="auto",
        title="Rating Share (%) by Release Era",
        labels=dict(x="Era", y="Rating", color="%"),
        color_continuous_scale="Reds",
    )
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(ct.round(1), use_container_width=True)

# -----------------------------------------------------------------------------
# EDA 13 – Genre co-occurrence
# -----------------------------------------------------------------------------
elif section == "📊 EDA 13 – Genre Co-occurrence":
    st.markdown("## EDA 13 – Genre Co-occurrence Analysis")
    st.write(
        "How often genre pairs appear together on the same title (top genres only)."
    )
    from itertools import combinations
    from collections import Counter

    top_genres = (
        df.explode("genre_list")["genre_list"].value_counts().head(12).index.tolist()
    )
    pair_counts = Counter()
    for genres in df["genre_list"]:
        g = [x for x in genres if x in top_genres]
        for a, b in combinations(sorted(set(g)), 2):
            pair_counts[(a, b)] += 1

    if pair_counts:
        pairs = (
            pd.DataFrame(
                [(a, b, c) for (a, b), c in pair_counts.items()],
                columns=["Genre A", "Genre B", "Count"],
            )
            .sort_values("Count", ascending=False)
            .head(25)
        )
        st.dataframe(pairs, use_container_width=True)
        # heatmap matrix
        mat = pd.DataFrame(0, index=top_genres, columns=top_genres)
        for (a, b), c in pair_counts.items():
            mat.loc[a, b] = c
            mat.loc[b, a] = c
        fig = px.imshow(
            mat,
            title="Genre Co-occurrence Heatmap (Top 12 Genres)",
            color_continuous_scale="Reds",
            aspect="auto",
        )
        st.plotly_chart(fig, use_container_width=True)

# -----------------------------------------------------------------------------
# EDA 14 – Description text
# -----------------------------------------------------------------------------
elif section == "📊 EDA 14 – Description Text":
    st.markdown("## EDA 14 – Description Length and Text Analysis")
    st.write("Character and word counts of plot descriptions.")
    col1, col2, col3 = st.columns(3)
    col1.metric("Median chars", f"{df['description_length'].median():.0f}")
    col2.metric("Median words", f"{df['word_count'].median():.0f}")
    col3.metric("Mean words", f"{df['word_count'].mean():.1f}")
    fig = px.histogram(
        df,
        x="description_length",
        nbins=40,
        title="Description Length (characters)",
        color_discrete_sequence=["#E50914"],
    )
    st.plotly_chart(fig, use_container_width=True)
    fig2 = px.box(
        df,
        x="type",
        y="word_count",
        title="Word Count by Content Type",
        color="type",
    )
    st.plotly_chart(fig2, use_container_width=True)

# -----------------------------------------------------------------------------
# EDA 15 – Diversity by year
# -----------------------------------------------------------------------------
elif section == "📊 EDA 15 – Genre Diversity by Year":
    st.markdown("## EDA 15 – Content Diversity Across Release Years")
    st.write(
        "Number of titles and number of unique genres per release year – "
        "volume and diversity both increase in recent years."
    )
    exploded = df.explode("genre_list")
    yearly_titles = df.groupby("release_year").size().rename("Number of Titles")
    yearly_genres = (
        exploded.groupby("release_year")["genre_list"].nunique().rename("Unique Genres")
    )
    summary = pd.concat([yearly_titles, yearly_genres], axis=1).reset_index()
    summary = summary[summary["release_year"] >= 1980]

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Scatter(
            x=summary["release_year"],
            y=summary["Number of Titles"],
            name="Titles",

            mode="lines+markers",
            line=dict(color="#E50914"),
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=summary["release_year"],
            y=summary["Unique Genres"],
            name="Unique Genres",
            mode="lines+markers",
            line=dict(color="#F5C518"),
        ),
        secondary_y=True,
    )
    fig.update_layout(title="Yearly Content Volume vs Genre Diversity")
    fig.update_yaxes(title_text="Number of Titles", secondary_y=False)
    fig.update_yaxes(title_text="Unique Genres", secondary_y=True)
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("#### Most diverse years (by unique genres)")
    top_div = summary.sort_values("Unique Genres", ascending=False).head(12)
    st.dataframe(top_div, use_container_width=True)

# -----------------------------------------------------------------------------
# CLUSTERING MODELS
# -----------------------------------------------------------------------------
elif section == "🤖 Clustering Models & Comparison":
    st.markdown("## Clustering Models & Experiment Comparison")
    st.markdown(
        """
        Unsupervised clustering groups similar Netflix titles without predefined labels.

        **Feature groups used**
        - **Genre** – multi-hot from `listed_in`
        - **Country** – primary production country (top 20 + Other)
        - **Type** – Movie / TV Show
        - **Rating** – content rating
        - **Numerical** – release year + duration (scaled)
        - **Description** – TF-IDF → Truncated SVD

        **Experiments**
        | Experiment | Features |
        |---|---|
        | E1 Metadata Baseline | genre, country, type, rating, numerical |
        | E2 Hybrid Model | E1 + description |
        | E3 Content Focused | genre + description |
        | E4 Without Country | genre, type, rating, numerical, description |
        | E5 No Type | genre, country, rating, numerical, description |
        | **E6 Final** | genre, country, rating, description |
        """
    )

    run = st.button("▶ Build features & run clustering experiments", type="primary")
    if run or "cluster_comparison" in st.session_state:
        if run or "cluster_comparison" not in st.session_state:
            with st.spinner("Building feature matrices…"):
                groups, matrices, exp_defs = build_feature_matrices(df)
            with st.spinner("Running K-Means & Agglomerative experiments…"):
                comparison_df, labels_store, sample_idx = run_clustering_experiments(
                    matrices
                )
            st.session_state["cluster_comparison"] = comparison_df
            st.session_state["cluster_labels"] = labels_store
            st.session_state["matrices"] = matrices
            st.session_state["exp_defs"] = exp_defs

        comparison_df = st.session_state["cluster_comparison"]
        labels_store = st.session_state["cluster_labels"]

        st.markdown("### Experiment comparison (sample-based metrics)")
        st.dataframe(
            comparison_df.sort_values(
                ["Algorithm", "Silhouette Score"], ascending=[True, False]
            ),
            use_container_width=True,
        )

        # Bar chart of silhouette
        fig = px.bar(
            comparison_df,
            x="Experiment",
            y="Silhouette Score",
            color="Algorithm",
            barmode="group",
            title="Silhouette Score by Experiment & Algorithm (higher is better)",
            color_discrete_sequence=["#E50914", "#F5C518"],
        )
        fig.update_layout(xaxis_tickangle=-25, height=450)
        st.plotly_chart(fig, use_container_width=True)

        fig2 = px.bar(
            comparison_df,
            x="Experiment",
            y="Davies-Bouldin",
            color="Algorithm",
            barmode="group",
            title="Davies-Bouldin Index (lower is better)",
            color_discrete_sequence=["#E50914", "#F5C518"],
        )
        fig2.update_layout(xaxis_tickangle=-25, height=400)
        st.plotly_chart(fig2, use_container_width=True)

        st.markdown("### Feature matrix dimensions")
        dim_rows = [
            {"Experiment": k, "Features": v.shape[1], "Records": v.shape[0]}
            for k, v in st.session_state["matrices"].items()
        ]
        st.dataframe(pd.DataFrame(dim_rows), use_container_width=True)

        st.info(
            "**Interpretation tip:** E6 (genre + country + rating + description) is used as the "
            "final model because it emphasises content similarity while reducing the "
            "dominance of structural cues like type and duration."
        )
    else:
        st.warning("Click the button above to compute features and run clustering.")

# -----------------------------------------------------------------------------
# FINAL MODEL E6
# -----------------------------------------------------------------------------
elif section == "🏆 Final Model (E6) Insights":
    st.markdown("## Final Model – E6 Content Clustering")
    st.markdown(
        """
        **E6** removes explicit content-type and duration features so clusters form
        primarily from **genre, country, rating, and description** signals.

        Default cluster count follows the silhouette-selected K from the experiment run
        (typically around 4).
        """
    )

    if "cluster_labels" not in st.session_state:
        st.warning(
            "Please run the clustering experiments first "
            "(section **Clustering Models & Comparison**)."
        )
    else:
        labels = st.session_state["cluster_labels"].get("E6_Final")
        if labels is None:
            st.error("E6 labels not found. Re-run clustering experiments.")
        else:
            res = df[
                ["show_id", "title", "type", "release_year", "rating", "listed_in", "primary_country"]
            ].copy()
            res["Cluster"] = labels

            st.markdown("### Cluster sizes")
            sizes = res["Cluster"].value_counts().sort_index()
            c1, c2 = st.columns(2)
            with c1:
                st.plotly_chart(
                    plot_bar(sizes, "Titles per Cluster", "Cluster", "Count"),
                    use_container_width=True,
                )
            with c2:
                st.plotly_chart(
                    plot_pie(sizes, "Cluster Share"),
                    use_container_width=True,
                )

            st.markdown("### Content type mix by cluster (%)")
            type_mix = (
                pd.crosstab(res["Cluster"], res["type"], normalize="index") * 100
            ).round(1)
            st.dataframe(type_mix, use_container_width=True)

            st.markdown("### Top genres per cluster")
            gdf = res.assign(Genre=res["listed_in"].str.split(",")).explode("Genre")
            gdf["Genre"] = gdf["Genre"].str.strip()
            for cl in sorted(res["Cluster"].unique()):
                topg = (
                    gdf[gdf["Cluster"] == cl]["Genre"]
                    .value_counts()
                    .head(8)
                    .to_frame("Count")
                )
                with st.expander(f"Cluster {cl} – top genres ({sizes[cl]} titles)"):
                    st.dataframe(topg, use_container_width=True)
                    sample_titles = res[res["Cluster"] == cl][
                        ["title", "type", "release_year", "rating", "listed_in"]
                    ].head(8)
                    st.markdown("Sample titles")
                    st.dataframe(sample_titles, use_container_width=True)

            st.markdown("### Rating distribution by cluster (%)")
            rating_mix = (
                pd.crosstab(res["Cluster"], res["rating"], normalize="index") * 100
            ).round(1)
            st.dataframe(rating_mix, use_container_width=True)

            st.markdown("### Release year by cluster")
            fig = px.box(
                res,
                x="Cluster",
                y="release_year",
                title="Release Year Distribution by Cluster",
                color="Cluster",
                color_discrete_sequence=px.colors.qualitative.Set2,
            )
            st.plotly_chart(fig, use_container_width=True)

            # PCA viz
            st.markdown("### PCA projection of E6 clusters")
            X = st.session_state["matrices"]["E6_Final"]
            # sample for speed if large
            rng = np.random.RandomState(42)
            idx = rng.choice(len(X), size=min(2500, len(X)), replace=False)
            pca = PCA(n_components=2, random_state=42)
            coords = pca.fit_transform(X[idx])
            pca_df = pd.DataFrame(
                {
                    "PCA_1": coords[:, 0],
                    "PCA_2": coords[:, 1],
                    "Cluster": labels[idx].astype(str),
                }
            )
            fig = px.scatter(
                pca_df,
                x="PCA_1",
                y="PCA_2",
                color="Cluster",
                opacity=0.65,
                title="E6 Clusters – PCA (2D)",
                color_discrete_sequence=px.colors.qualitative.Set2,
            )
            st.plotly_chart(fig, use_container_width=True)

            st.markdown("### Download cluster assignments")
            csv = res.to_csv(index=False).encode("utf-8")
            st.download_button(
                "Download E6 cluster assignments (CSV)",
                data=csv,
                file_name="Netflix_E6_Cluster_Assignments.csv",
                mime="text/csv",
            )

# -----------------------------------------------------------------------------
# Footer
# -----------------------------------------------------------------------------
st.sidebar.markdown("---")
st.sidebar.caption("Netflix EDA + Clustering · Streamlit dashboard")
