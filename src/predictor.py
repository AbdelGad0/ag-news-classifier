import joblib

from sentence_transformers import SentenceTransformer

from src.preprocessing import preprocess_text


# -----------------------------
# Load Saved Models
# -----------------------------

bow_vectorizer = joblib.load("models/bow_vectorizer.pkl")
tfidf_vectorizer = joblib.load("models/tfidf_vectorizer.pkl")

nb_bow = joblib.load("models/nb_bow.pkl")
nb_tfidf = joblib.load("models/nb_tfidf.pkl")

lr_embedding = joblib.load("models/lr_embedding.pkl")

label_mapping = joblib.load("models/label_mapping.pkl")


# -----------------------------
# Load Embedding Model
# -----------------------------

embedding_model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)


# -----------------------------
# Prediction Function
# -----------------------------

def predict(text, model_name):

    cleaned = preprocess_text(text)

    if model_name == "Naive Bayes + BoW":

        vector = bow_vectorizer.transform([cleaned])

        prediction = nb_bow.predict(vector)[0]

        probabilities = nb_bow.predict_proba(vector)[0]

        confidence = probabilities.max()

    elif model_name == "Naive Bayes + TF-IDF":

        vector = tfidf_vectorizer.transform([cleaned])

        prediction = nb_tfidf.predict(vector)[0]

        probabilities = nb_tfidf.predict_proba(vector)[0]

        confidence = probabilities.max()

    else:

        embedding = embedding_model.encode([cleaned])

        prediction = lr_embedding.predict(embedding)[0]

        probabilities = lr_embedding.predict_proba(embedding)[0]

        confidence = probabilities.max()

    return (
        label_mapping[prediction],
        confidence,
        probabilities,
        cleaned
    )