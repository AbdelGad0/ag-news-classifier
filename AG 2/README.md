# AG News Classification System

A Streamlit web application that classifies English news articles into four categories using three different NLP approaches.

## Categories

- World
- Sports
- Business
- Sci/Tech

## Models

| Model | Vectorization | Algorithm | Accuracy |
|-------|---------------|-----------|----------|
| Naive Bayes + BoW | Bag of Words | Multinomial Naive Bayes | 90.11% |
| Naive Bayes + TF-IDF | TF-IDF | Multinomial Naive Bayes | 89.95% |
| Logistic Regression + Embeddings | Sentence Embeddings | Logistic Regression | 88.89% |

## NLP Techniques

- **Bag of Words**: Counts word frequencies, ignores word order
- **TF-IDF**: Weighs words by importance, penalizes common words
- **Sentence Embeddings**: 384-dimensional vectors using all-MiniLM-L6-v2 (downloaded from Hugging Face at runtime)

## Project Structure

```
AG 2/
├── app.py                      # Streamlit application
├── requirements.txt            # Python dependencies
├── packages.txt                # System dependencies (Streamlit Cloud)
├── .streamlit/config.toml      # Streamlit configuration
├── models/                     # Pre-trained models
│   ├── bow_vectorizer.pkl
│   ├── tfidf_vectorizer.pkl
│   ├── nb_bow.pkl
│   ├── nb_tfidf.pkl
│   ├── lr_embedding.pkl
│   └── label_mapping.pkl
├── src/
│   ├── preprocessing.py        # Text cleaning and preprocessing
│   └── predictor.py            # Model loading and prediction
├── notebooks/
│   └── News_Classification.ipynb
└── data/
    ├── raw/
    └── processed/
```


## Dataset

**AG News** - 127,600 news articles (120,000 train / 7,600 test) from 4 categories.

## Technologies

- Python, Streamlit, Pandas
- NLTK (tokenization, stopwords, lemmatization)
- Scikit-learn (Naive Bayes, Logistic Regression, BoW, TF-IDF)
- Sentence Transformers (all-MiniLM-L6-v2)
- Hugging Face Datasets

## License

Academic use only.
