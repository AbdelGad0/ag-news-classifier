# AG News Classification System

A Streamlit web application that classifies English news articles into four categories using three different NLP approaches.

## Project Link

https://ag-news-classifier-ebrijks9hr5wrdrg38ayuq.streamlit.app/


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
