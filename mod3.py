import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import euclidean_distances


def first_n_words(text, n=5):
    words = str(text).strip().split()
    return " ".join(words[:n])


def shorten_title(title, max_len=80):
    title = str(title).strip()
    return title if len(title) <= max_len else title[: max_len - 3] + "..."


def make_unique_short_labels(df, label_col="short_label", asin_col="asin"):
    label_counts = df[label_col].value_counts()
    duplicate_labels = label_counts[label_counts > 1].index.tolist()

    for i in df.index:
        if df.loc[i, label_col] in duplicate_labels:
            df.loc[i, label_col] = f"{df.loc[i, label_col]} ({df.loc[i, asin_col][-4:]})"

    return df


def get_query_indices(df):
    sorted_by_price = df.sort_values("price").reset_index()
    query_indices = [
        sorted_by_price.loc[0, "index"],
        sorted_by_price.loc[len(sorted_by_price) // 2, "index"],
        sorted_by_price.loc[len(sorted_by_price) - 1, "index"],
    ]

    seen = set()
    query_indices = [x for x in query_indices if not (x in seen or seen.add(x))]

    for idx in df.index:
        if len(query_indices) >= 3:
            break
        if idx not in query_indices:
            query_indices.append(idx)

    return query_indices


def get_top_similar_products(df, distance_matrix, similarity_matrix, query_idx, top_n=10):
    distances = distance_matrix[query_idx]
    similarities = similarity_matrix[query_idx]

    temp = df.copy()
    temp["distance"] = distances
    temp["similarity_score"] = similarities

    temp = temp[temp.index != query_idx]
    temp = temp.sort_values("distance", ascending=True).head(top_n).copy()

    temp["query_asin"] = df.loc[query_idx, "asin"]
    temp["query_short_label"] = df.loc[query_idx, "short_label"]
    temp["query_title"] = df.loc[query_idx, "title"]

    return temp[
        [
            "query_asin",
            "query_short_label",
            "query_title",
            "asin",
            "short_label",
            "title",
            "price",
            "rating",
            "distance",
            "similarity_score",
            "link",
        ]
    ]


def main():
    file_name = "amazon_headphones.csv"
    df = pd.read_csv(file_name)

    print("Original dataset shape:", df.shape)
    print("\nColumns:")
    print(df.columns.tolist())

    # Basic cleaning
    df = df.drop_duplicates()
    df = df.drop_duplicates(subset=["asin"], keep="first").reset_index(drop=True)

    numeric_cols = ["price", "rating"]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=numeric_cols).reset_index(drop=True)

    print("\nCleaned dataset shape:", df.shape)

    # Short labels for display
    df["short_label"] = df["title"].apply(lambda x: first_n_words(x, 5))
    df["short_title"] = df["title"].apply(shorten_title)
    df = make_unique_short_labels(df)

    # Similarity features
    feature_cols = ["price", "rating"]
    X = df[feature_cols].copy()

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    distance_matrix = euclidean_distances(X_scaled, X_scaled)
    similarity_matrix = 1 / (1 + distance_matrix)

    # Query items
    query_indices = get_query_indices(df)

    print("\nChosen query item indices:", query_indices)
    print("\nChosen query items:")
    for i, idx in enumerate(query_indices, start=1):
        print(f"{i}. {df.loc[idx, 'short_label']}")

    # Save top similar results
    all_results = []
    for q_idx in query_indices:
        result = get_top_similar_products(
            df,
            distance_matrix,
            similarity_matrix,
            q_idx,
            top_n=min(10, len(df) - 1),
        )
        all_results.append(result)

    results_df = pd.concat(all_results, ignore_index=True)
    results_df.to_csv("top_similar_headphones_results.csv", index=False)
    print("\nSaved: top_similar_headphones_results.csv")

    # Print readable results
    for q_idx in query_indices:
        query_label = df.loc[q_idx, "short_label"]
        query_full = df.loc[q_idx, "short_title"]

        print("\n" + "=" * 100)
        print("QUERY PRODUCT:")
        print(f"{query_label} | {query_full}")
        print("=" * 100)

        top_matches = get_top_similar_products(
            df,
            distance_matrix,
            similarity_matrix,
            q_idx,
            top_n=min(10, len(df) - 1),
        ).copy()

        display_cols = ["short_label", "price", "rating", "distance", "similarity_score"]
        print(top_matches[display_cols].to_string(index=False))

    # Save query summary
    query_summary = df.loc[
        query_indices,
        ["asin", "short_label", "title", "price", "rating", "link"],
    ].copy()

    query_summary.to_csv("query_items_summary.csv", index=False)
    print("\nSaved: query_items_summary.csv")

    # Scatter plot
    plt.figure(figsize=(10, 7))
    plt.scatter(df["price"], df["rating"])

    for _, row in df.iterrows():
        plt.annotate(
            row["short_label"],
            (row["price"], row["rating"]),
            fontsize=8,
            alpha=0.8,
        )

    plt.xlabel("Price")
    plt.ylabel("Rating")
    plt.title("Amazon Headphones: Price vs Rating")
    plt.tight_layout()
    plt.savefig("price_vs_rating.png", dpi=300)
    plt.show()

    print("\nSaved chart:")
    print("- price_vs_rating.png")

    # Validation summary
    print("\nValidation checks:")
    print("- Final row count:", len(df))
    print("- Missing values in feature columns:")
    print(df[feature_cols].isnull().sum())

    print("\nFeature summary:")
    print(df[feature_cols].describe())


if __name__ == "__main__":
    main()