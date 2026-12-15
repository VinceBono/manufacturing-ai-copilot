"""Offline retrieval baseline over fictional maintenance documents."""

from sklearn.feature_extraction.text import TfidfVectorizer

DOCS = [
    "Bearing vibration requires inspection by qualified maintenance personnel.",
    "Battery charging records are stored in the fleet maintenance log.",
    "Hydraulic leak reports require equipment isolation and supervisor review.",
]


def retrieve(query: str) -> list[tuple[int, float]]:
    """Return ranked document IDs and cosine scores; abstain on zero overlap."""
    vectorizer = TfidfVectorizer()
    matrix = vectorizer.fit_transform(DOCS)
    # TF-IDF vectors are L2 normalized, so dot product equals cosine similarity.
    scores = (matrix @ vectorizer.transform([query]).T).toarray().ravel()
    return [(int(i), float(scores[i])) for i in scores.argsort()[::-1] if scores[i] > 0]


if __name__ == "__main__":
    for index, score in retrieve("bearing vibration"):
        print(index, score, DOCS[index])
