import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel
from scipy.sparse import save_npz, load_npz


# ============================================================
# 1. PROJECT PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_PATH = (
    BASE_DIR
    / "Dataset"
    / "processed"
    / "netflix_cleaned.csv"
)

MODEL_DIR = BASE_DIR / "models"

OUTPUT_DIR = BASE_DIR / "outputs" / "reports"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# Model files

VECTORIZER_PATH = MODEL_DIR / "netflix_tfidf_vectorizer.joblib"

MATRIX_PATH = MODEL_DIR / "netflix_tfidf_matrix.npz"

METADATA_PATH = MODEL_DIR / "recommendation_metadata.csv"


# ============================================================
# 2. LOAD DATASET
# ============================================================

def load_dataset():

    print("\nLoading Netflix Dataset...")

    df = pd.read_csv(DATA_PATH)

    print("Dataset Loaded Successfully!")

    print("Dataset Shape:", df.shape)

    return df


# ============================================================
# 3. FEATURE EXTRACTION
# ============================================================

def extract_features(df):

    print("\nExtracting Content Features...")

    required_columns = [
        "show_id",
        "title",
        "type",
        "director",
        "country",
        "rating",
        "listed_in"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    metadata = df[required_columns].copy()

    # Handle missing values

    feature_columns = [
        "type",
        "director",
        "country",
        "rating",
        "listed_in"
    ]

    for col in feature_columns:

        metadata[col] = (
            metadata[col]
            .fillna("")
            .astype(str)
            .str.strip()
        )

    # Remove unknown values from feature text

    metadata.replace(
        ["Unknown", "Not Given", "nan"],
        "",
        inplace=True
    )

    # Feature combination

    metadata["combined_features"] = (
        "type " + metadata["type"] + " "
        + "director " + metadata["director"] + " "
        + "country " + metadata["country"] + " "
        + "rating " + metadata["rating"] + " "
        + "genre " + metadata["listed_in"]
    )

    print("Feature Extraction Completed!")

    return metadata


# ============================================================
# 4. TEXT PREPROCESSING AND TF-IDF
# ============================================================

def build_tfidf_model(metadata):

    print("\nBuilding TF-IDF Model...")

    vectorizer = TfidfVectorizer(
        stop_words="english",
        lowercase=True,
        ngram_range=(1, 2),
        max_features=10000,
        sublinear_tf=True
    )

    tfidf_matrix = vectorizer.fit_transform(
        metadata["combined_features"]
    )

    print("TF-IDF Vectorization Completed!")

    print("TF-IDF Matrix Shape:", tfidf_matrix.shape)

    return vectorizer, tfidf_matrix


# ============================================================
# 5. SAVE MODEL
# ============================================================

def save_model(vectorizer, tfidf_matrix, metadata):

    print("\nSaving Recommendation Model...")

    joblib.dump(
        vectorizer,
        VECTORIZER_PATH
    )

    save_npz(
        MATRIX_PATH,
        tfidf_matrix
    )

    metadata.to_csv(
        METADATA_PATH,
        index=False
    )

    print("Model Saved Successfully!")

    print("Saved Files:")

    print(VECTORIZER_PATH)
    print(MATRIX_PATH)
    print(METADATA_PATH)


# ============================================================
# 6. LOAD MODEL
# ============================================================

def load_model():

    vectorizer = joblib.load(
        VECTORIZER_PATH
    )

    tfidf_matrix = load_npz(
        MATRIX_PATH
    )

    metadata = pd.read_csv(
        METADATA_PATH
    )

    return vectorizer, tfidf_matrix, metadata


# ============================================================
# 7. RECOMMENDATION FUNCTION
# ============================================================

def recommend_movies(
    title,
    metadata,
    tfidf_matrix,
    top_n=10
):

    print(f"\nFinding recommendations for: {title}")

    # Case-insensitive title matching

    matched_indices = metadata.index[
        metadata["title"].str.casefold()
        == title.strip().casefold()
    ].tolist()

    if not matched_indices:

        print("\nTitle not found in Netflix Dataset.")

        print("\nSome available titles:")

        print(
            metadata["title"]
            .head(10)
            .to_string(index=False)
        )

        return pd.DataFrame()

    if len(matched_indices) > 1:

        print(
            "\nMultiple matching records found. "
            "Using the first matching record."
        )

    movie_index = matched_indices[0]

    # Calculate similarity

    similarity_scores = linear_kernel(
        tfidf_matrix[movie_index],
        tfidf_matrix
    ).flatten()

    # Sort similarity scores

    similar_indices = np.argsort(
        similarity_scores
    )[::-1]

    # Exclude selected title

    similar_indices = [
        idx for idx in similar_indices
        if idx != movie_index
        and similarity_scores[idx] > 0
    ]

    # Select top recommendations

    similar_indices = similar_indices[:top_n]

    recommendations = metadata.iloc[
        similar_indices
    ][
        [
            "show_id",
            "title",
            "type",
            "director",
            "country",
            "listed_in"
        ]
    ].copy()

    recommendations["similarity_score"] = (
        similarity_scores[similar_indices]
    )

    recommendations = recommendations.reset_index(
        drop=True
    )

    print("\nRecommended Netflix Titles:")

    print(recommendations.to_string(index=False))

    return recommendations


# ============================================================
# 8. RECOMMENDATION EVALUATION
# ============================================================

def evaluate_recommendations(
    metadata,
    tfidf_matrix,
    test_titles
):

    print("\nEvaluating Recommendation System...")

    evaluation_results = []

    for title in test_titles:

        recommendations = recommend_movies(
            title=title,
            metadata=metadata,
            tfidf_matrix=tfidf_matrix,
            top_n=10
        )

        if recommendations.empty:

            continue

        # Average similarity

        avg_similarity = (
            recommendations["similarity_score"].mean()
        )

        evaluation_results.append({

            "input_title": title,

            "recommendations_count": len(
                recommendations
            ),

            "average_similarity": round(
                avg_similarity, 4
            ),

            "unique_recommendations": (
                recommendations["title"].nunique()
            )

        })

    results = pd.DataFrame(
        evaluation_results
    )

    if not results.empty:

        print("\nEvaluation Results:")

        print(results.to_string(index=False))

        results.to_csv(
            OUTPUT_DIR / "task3_evaluation.csv",
            index=False
        )

    return results


# ============================================================
# 9. MAIN EXECUTION
# ============================================================

def main():

    print("=" * 65)

    print("NETFLIX CONTENT-BASED RECOMMENDATION SYSTEM")

    print("AUSPIFY DATA SCIENCE INTERNSHIP - TASK 3")

    print("=" * 65)

    # Load dataset

    df = load_dataset()

    # Extract features

    metadata = extract_features(df)

    # Build TF-IDF

    vectorizer, tfidf_matrix = build_tfidf_model(
        metadata
    )

    # Save model

    save_model(
        vectorizer,
        tfidf_matrix,
        metadata
    )

    # Generate recommendation

    selected_title = "Stranger Things"

    recommendations = recommend_movies(
        title=selected_title,
        metadata=metadata,
        tfidf_matrix=tfidf_matrix,
        top_n=10
    )

    if not recommendations.empty:

        recommendations.to_csv(
            OUTPUT_DIR / "sample_recommendations.csv",
            index=False
        )

    # Evaluation

    test_titles = [
        "Stranger Things",
        "Breaking Bad",
        "Money Heist",
        "The Crown"
    ]

    evaluate_recommendations(
        metadata,
        tfidf_matrix,
        test_titles
    )

    print("\n" + "=" * 65)

    print("TASK 3 EXECUTION COMPLETED")

    print("=" * 65)


if __name__ == "__main__":

    main()