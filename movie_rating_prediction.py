"""End-to-end Movie Rating Prediction pipeline using the MovieLens dataset.

Implements data collection, cleaning, exploratory data analysis (EDA),
leakage-free feature engineering, regression modeling (Ridge Regression and
Random Forest Regressor), and model evaluation (MAE, RMSE, R^2).
"""

import argparse
import os
import urllib.request
import zipfile

import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

DATASET_URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
DEFAULT_ZIP_PATH = "ml-latest-small.zip"
DEFAULT_DATA_DIR = "ml-latest-small"
DEFAULT_OUTPUT_DIR = "outputs"


def download_and_extract_dataset(
    dataset_url: str = DATASET_URL,
    zip_path: str = DEFAULT_ZIP_PATH,
    data_dir: str = DEFAULT_DATA_DIR,
) -> str:
    """Download and extract the MovieLens Latest Small dataset if not present."""
    ratings_path = os.path.join(data_dir, "ratings.csv")
    movies_path = os.path.join(data_dir, "movies.csv")

    if os.path.exists(ratings_path) and os.path.exists(movies_path):
        print(f"Dataset directory '{data_dir}' already exists.")
        return data_dir

    print("Downloading MovieLens Latest Small dataset...")
    extract_dir = os.path.dirname(os.path.abspath(data_dir))
    os.makedirs(extract_dir, exist_ok=True)
    target_zip = (
        os.path.join(extract_dir, zip_path) if not os.path.isabs(zip_path) else zip_path
    )
    urllib.request.urlretrieve(dataset_url, target_zip)
    with zipfile.ZipFile(target_zip, "r") as zip_ref:
        zip_ref.extractall(extract_dir)
    print("Download and extraction complete!")
    return data_dir


def load_and_clean_data(data_dir: str = DEFAULT_DATA_DIR) -> pd.DataFrame:
    """Load ratings and movies CSVs, clean records, extract release year, and merge."""
    ratings = pd.read_csv(os.path.join(data_dir, "ratings.csv"))
    movies = pd.read_csv(os.path.join(data_dir, "movies.csv"))

    print(f"Initial Ratings Shape: {ratings.shape}")
    print(f"Initial Movies Shape: {movies.shape}")
    print("\nMissing values in ratings:\n", ratings.isnull().sum())
    print("\nMissing values in movies:\n", movies.isnull().sum())

    # Remove duplicate interactions/entries and drop timestamp
    ratings = ratings.drop_duplicates(subset=["userId", "movieId"]).drop(
        columns=["timestamp"]
    )
    movies = movies.drop_duplicates(subset=["movieId"]).copy()

    # Extract release year from title (e.g., 'Toy Story (1995)' -> 1995)
    movies["year"] = pd.to_numeric(
        movies["title"].str.extract(r"\((\d{4})\)", expand=False),
        errors="coerce",
    )
    movies["year"] = movies["year"].fillna(movies["year"].median())

    df = pd.merge(ratings, movies, on="movieId", how="inner")
    print(f"\nMerged Cleaned Dataset Shape: {df.shape}")
    return df


def _finalize_plot(plt_module, filename: str, output_dir: str, show_plots: bool) -> None:
    """Save the active Matplotlib figure and optionally display it interactively."""
    os.makedirs(output_dir, exist_ok=True)
    save_path = os.path.join(output_dir, filename)
    plt_module.tight_layout()
    plt_module.savefig(save_path, dpi=150)
    if show_plots:
        plt_module.show()
    plt_module.close()


def perform_eda(
    df: pd.DataFrame,
    output_dir: str = DEFAULT_OUTPUT_DIR,
    show_plots: bool = False,
) -> pd.DataFrame:
    """Generate exploratory plots and return summary statistics by genre."""
    import matplotlib.pyplot as plt

    sns.set_theme(style="whitegrid")

    # 1. Rating Distribution
    plt.figure(figsize=(10, 5))
    sns.countplot(data=df, x="rating", hue="rating", palette="viridis", legend=False)
    plt.title("1. Distribution of User Ratings", fontsize=14, fontweight="bold")
    plt.xlabel("Rating (Stars)")
    plt.ylabel("Count")
    _finalize_plot(plt, "01_rating_distribution.png", output_dir, show_plots)

    # 2. Top 10 Most Frequently Rated Movies
    plt.figure(figsize=(10, 5))
    top_rated_count = df["title"].value_counts().head(10)
    sns.barplot(
        y=top_rated_count.index,
        x=top_rated_count.values,
        hue=top_rated_count.index,
        palette="magma",
        legend=False,
    )
    plt.title("2. Top 10 Most Frequently Rated Movies", fontsize=14, fontweight="bold")
    plt.xlabel("Number of Ratings")
    plt.ylabel("Title")
    _finalize_plot(plt, "02_top_10_movies.png", output_dir, show_plots)

    # 3. User Activity Distribution
    plt.figure(figsize=(10, 5))
    user_activity = df.groupby("userId")["rating"].count()
    sns.histplot(user_activity, bins=40, kde=True, color="teal")
    plt.title(
        "3. User Activity Distribution (Ratings per User)",
        fontsize=14,
        fontweight="bold",
    )
    plt.xlabel("Number of Ratings Given")
    plt.xlim(0, 500)
    _finalize_plot(plt, "03_user_activity_distribution.png", output_dir, show_plots)

    # 4. Genre Frequency Analysis
    plt.figure(figsize=(10, 5))
    exploded_genres = df.assign(genres=df["genres"].str.split("|")).explode("genres")
    genre_counts = exploded_genres["genres"].value_counts().head(10)
    sns.barplot(
        y=genre_counts.index,
        x=genre_counts.values,
        hue=genre_counts.index,
        palette="coolwarm",
        legend=False,
    )
    plt.title(
        "4. Top 10 Most Common Genres in Interactions",
        fontsize=14,
        fontweight="bold",
    )
    plt.xlabel("Total Interactions")
    plt.ylabel("Genres")
    _finalize_plot(plt, "04_top_10_genres.png", output_dir, show_plots)

    genre_stats = exploded_genres.groupby("genres")["rating"].agg(["count", "mean"])
    genre_stats = genre_stats[genre_stats["count"] >= 1000].sort_values(
        by="mean", ascending=False
    )
    print("\n--- Highest Average Rated Genres (Minimum 1000 Ratings) ---")
    print(genre_stats.round(2))
    return genre_stats


def prepare_features(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split train/test data and compute leakage-free user, movie, and genre features."""
    train_df, test_df = train_test_split(df, test_size=test_size, random_state=random_state)

    global_mean = train_df["rating"].mean()
    user_stats = (
        train_df.groupby("userId")["rating"]
        .agg(user_mean="mean", user_count="count")
        .reset_index()
    )
    movie_stats = (
        train_df.groupby("movieId")["rating"]
        .agg(movie_mean="mean", movie_count="count")
        .reset_index()
    )

    def build_features(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
        merged = data.merge(user_stats, on="userId", how="left").merge(
            movie_stats, on="movieId", how="left"
        )
        # Fallback to global training average and 0 count for unseen cold-start entries
        merged["user_mean"] = merged["user_mean"].fillna(global_mean)
        merged["movie_mean"] = merged["movie_mean"].fillna(global_mean)
        merged["user_count"] = merged["user_count"].fillna(0)
        merged["movie_count"] = merged["movie_count"].fillna(0)

        genre_dummies = merged["genres"].str.get_dummies(sep="|")
        feature_cols = ["user_mean", "movie_mean", "user_count", "movie_count", "year"]
        features = pd.concat([merged[feature_cols], genre_dummies], axis=1)
        return features, merged["rating"]

    X_train, y_train = build_features(train_df)
    X_test, y_test = build_features(test_df)
    X_train, X_test = X_train.align(X_test, join="left", axis=1, fill_value=0)

    print(f"\nFeatures dimension: {X_train.shape[1]} features")
    print(f"Training samples: {X_train.shape[0]} | Testing samples: {X_test.shape[0]}")
    return X_train, X_test, y_train, y_test


def train_and_evaluate(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> tuple[dict[str, object], pd.DataFrame]:
    """Train regression models and evaluate them using MAE, RMSE, and R^2 score."""
    models = {
        "Ridge Regression (Baseline)": Ridge(alpha=1.0),
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=100, max_depth=12, random_state=42, n_jobs=-1
        ),
    }

    results = []
    for name, model in models.items():
        print(f"Training {name}...")
        model.fit(X_train, y_train)
        preds = np.clip(model.predict(X_test), 0.5, 5.0)

        mae = mean_absolute_error(y_test, preds)
        rmse = np.sqrt(mean_squared_error(y_test, preds))
        r2 = r2_score(y_test, preds)

        results.append(
            {
                "Model": name,
                "MAE": round(mae, 4),
                "RMSE": round(rmse, 4),
                "R² Score": round(r2, 4),
            }
        )

    results_df = pd.DataFrame(results)
    print("\n" + "=" * 50)
    print("             FINAL MODEL EVALUATION TABLE")
    print("=" * 50)
    print(results_df.to_string(index=False))
    return models, results_df


def show_sample_predictions(
    model: object,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    n_samples: int = 5,
    random_state: int = 42,
) -> pd.DataFrame:
    """Print actual vs. predicted ratings on random test examples."""
    sample_test = X_test.sample(n_samples, random_state=random_state)
    actual_ratings = y_test.loc[sample_test.index]
    predicted_ratings = np.clip(model.predict(sample_test), 0.5, 5.0)

    comparison = pd.DataFrame(
        {
            "Actual Rating": actual_ratings.values,
            "Predicted Rating": np.round(predicted_ratings, 2),
            "Absolute Error": np.round(
                np.abs(actual_ratings.values - predicted_ratings), 2
            ),
        }
    )
    print("\nSample Predictions Comparison:")
    print(comparison.to_string(index=False))
    return comparison


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for script execution."""
    parser = argparse.ArgumentParser(
        description="Movie Rating Prediction pipeline using MovieLens Latest Small."
    )
    parser.add_argument(
        "--data-dir",
        default=DEFAULT_DATA_DIR,
        help="Directory containing (or to extract) ml-latest-small CSV files.",
    )
    parser.add_argument(
        "--output-dir",
        default=DEFAULT_OUTPUT_DIR,
        help="Directory where generated EDA plots will be saved.",
    )
    parser.add_argument(
        "--show-plots",
        action="store_true",
        help="Display plots interactively in addition to saving them.",
    )
    return parser.parse_args()


def main() -> None:
    """Run the end-to-end movie rating prediction workflow."""
    args = parse_args()
    if not args.show_plots:
        matplotlib.use("Agg")

    data_dir = download_and_extract_dataset(data_dir=args.data_dir)
    df = load_and_clean_data(data_dir=data_dir)
    perform_eda(df, output_dir=args.output_dir, show_plots=args.show_plots)
    X_train, X_test, y_train, y_test = prepare_features(df)
    models, _ = train_and_evaluate(X_train, X_test, y_train, y_test)
    show_sample_predictions(models["Random Forest Regressor"], X_test, y_test)


if __name__ == "__main__":
    main()
