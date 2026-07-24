import streamlit as st
import pandas as pd
import time

from src.predictor import predict
from src.preprocessing import preprocess_text


# ==========================================================
# Page Configuration
# ==========================================================

st.set_page_config(
    page_title="AG News Classifier",
    page_icon="📰",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================================
# Custom CSS — Dark Mode
# ==========================================================

st.markdown("""
<style>

/* ---- Global ---- */
.stApp {
    background-color: #0E1117;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

/* ---- Headings ---- */
h1 {
    color: #4FC3F7 !important;
    text-align: center;
    font-weight: 700;
}

h2, h3 {
    color: #81D4FA !important;
}

/* ---- Sidebar ---- */
section[data-testid="stSidebar"] {
    background-color: #1A1D24;
    border-right: 1px solid #2A2D35;
}

section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3 {
    color: #4FC3F7 !important;
}

/* ---- Button ---- */
.stButton > button {
    background: linear-gradient(135deg, #0277BD, #4FC3F7);
    color: #FFFFFF;
    border: none;
    border-radius: 12px;
    height: 52px;
    width: 100%;
    font-size: 17px;
    font-weight: 700;
    letter-spacing: 0.5px;
    transition: all 0.3s ease;
    box-shadow: 0 4px 15px rgba(79, 195, 247, 0.3);
}

.stButton > button:hover {
    background: linear-gradient(135deg, #4FC3F7, #0277BD);
    box-shadow: 0 6px 25px rgba(79, 195, 247, 0.5);
    transform: translateY(-1px);
}

/* ---- Text Area ---- */
.stTextArea textarea {
    border-radius: 12px;
    border: 2px solid #2A2D35;
    background-color: #1A1D24;
    color: #FAFAFA;
    font-size: 15px;
    padding: 12px;
}

.stTextArea textarea:focus {
    border-color: #4FC3F7;
    box-shadow: 0 0 0 2px rgba(79, 195, 247, 0.2);
}

/* ---- Result Box ---- */
.result-box {
    background: linear-gradient(135deg, #1A1D24, #252830);
    border-left: 6px solid #4FC3F7;
    border-radius: 16px;
    padding: 30px 35px;
    margin-top: 20px;
    box-shadow: 0 8px 32px rgba(0, 0, 0, 0.4);
}

.result-box h2 {
    color: #4FC3F7 !important;
    font-size: 36px;
    margin-bottom: 10px;
}

.result-box h3 {
    color: #FFFFFF !important;
    font-size: 30px;
    font-weight: 700;
}

/* ---- Expander ---- */
.stExpander {
    background-color: #1A1D24;
    border: 1px solid #2A2D35;
    border-radius: 12px;
}

/* ---- Tabs ---- */
.stTabs [data-baseweb="tab-list"] {
    gap: 8px;
}

.stTabs [data-baseweb="tab"] {
    border-radius: 10px 10px 0 0;
    padding: 10px 20px;
    background-color: #1A1D24;
    color: #90A4AE;
    font-weight: 600;
}

.stTabs [aria-selected="true"] {
    background-color: #0277BD !important;
    color: #FFFFFF !important;
}

/* ---- Divider ---- */
hr {
    border-color: #2A2D35 !important;
}

/* ---- Metrics ---- */
[data-testid="stMetric"] {
    background-color: #1A1D24;
    border: 1px solid #2A2D35;
    border-radius: 12px;
    padding: 15px 20px;
}

/* ---- Select Box ---- */
.stSelectbox div[data-baseweb="select"] {
    border-radius: 10px;
    background-color: #1A1D24;
}

/* ---- Code Block ---- */
.stCode {
    border-radius: 12px;
    background-color: #1A1D24;
}

/* ---- Dataframe ---- */
.stDataFrame {
    border-radius: 12px;
    overflow: hidden;
}

/* ---- Footer ---- */
.footer {
    text-align: center;
    color: #546E7A;
    margin-top: 40px;
    padding: 20px;
    border-top: 1px solid #2A2D35;
}

.footer h4 {
    color: #4FC3F7 !important;
    font-size: 18px;
}

/* ---- Success boxes (tech) ---- */
.stAlert[data-baseweb="alert"] {
    border-radius: 12px;
}

/* ---- Hide default Streamlit padding ---- */
header[data-testid="stHeader"] {
    background-color: transparent;
}

</style>
""", unsafe_allow_html=True)

# ==========================================================
# Cached Data
# ==========================================================

@st.cache_data
def get_model_information():

    return {

        "Naive Bayes + BoW":{

            "accuracy":"90.11%",

            "description":
            "Bag of Words converts each document into word frequencies before classification using Multinomial Naive Bayes.",

            "algorithm":"Multinomial Naive Bayes",

            "vectorizer":"Bag of Words"

        },

        "Naive Bayes + TF-IDF":{

            "accuracy":"89.95%",

            "description":
            "TF-IDF gives higher importance to informative words and lower importance to common words.",

            "algorithm":"Multinomial Naive Bayes",

            "vectorizer":"TF-IDF"

        },

        "Logistic Regression + Embeddings":{

            "accuracy":"88.89%",

            "description":
            "Sentence Embeddings generated using all-MiniLM-L6-v2 from Hugging Face.",

            "algorithm":"Logistic Regression",

            "vectorizer":"Sentence Embeddings"

        }

    }


model_information = get_model_information()

# ==========================================================
# Sidebar
# ==========================================================

with st.sidebar:

    st.image(
        "https://img.icons8.com/color/96/news.png",
        width=80
    )

    st.title("AG News")

    st.caption("AI Tools Course Project")

    st.divider()

    st.subheader("Choose Model")

    model_name = st.selectbox(

        "",

        [

            "Naive Bayes + BoW",

            "Naive Bayes + TF-IDF",

            "Logistic Regression + Embeddings"

        ]

    )

    st.divider()

    st.subheader("Dataset")

    st.write("**Dataset:** AG News")

    st.write("Training Samples : 120,000")

    st.write("Testing Samples : 7,600")

    st.write("Classes : 4")

    st.divider()

    st.subheader("Categories")

    st.write("🌍 World")

    st.write("🏆 Sports")

    st.write("💰 Business")

    st.write("💻 Sci/Tech")

# ==========================================================
# Main Title
# ==========================================================

st.title("📰 AG News Classification System")

st.write(
"""
This application classifies English news articles into one of four categories using three different NLP approaches.

Choose a model from the sidebar, paste an English news article, and click **Predict**.
"""
)

# ==========================================================
# Model Details
# ==========================================================

with st.expander("ℹ Selected Model Details", expanded=True):

    info = model_information[model_name]

    col1, col2 = st.columns(2)

    with col1:

        st.metric(

            "Accuracy",

            info["accuracy"]

        )

        st.write(

            "**Algorithm:**",

            info["algorithm"]

        )

    with col2:

        st.write(

            "**Vectorization:**",

            info["vectorizer"]

        )

        st.write(

            info["description"]

        )


# ==========================================================
# User Input
# ==========================================================

st.subheader("📝 Enter News Article")

news_text = st.text_area(

    "",

    height=220,

    placeholder="Paste any English news article here..."

)

# ==========================================================
# Prediction
# ==========================================================

if st.button("🚀 Predict Category"):

    if news_text.strip() == "":

        st.warning("Please enter a news article.")

    else:

        progress = st.progress(0)

        status = st.empty()

        for i in range(101):

            progress.progress(i)

            status.text(f"Processing... {i}%")

            time.sleep(0.01)

        status.empty()

        category, confidence, probabilities, cleaned = predict(

            news_text,

            model_name

        )

        progress.empty()

        emoji = {

            "World":"🌍",

            "Sports":"🏆",

            "Business":"💰",

            "Sci/Tech":"💻"

        }

        st.markdown(

            f"""

            <div class="result-box">

            <h2>{emoji[category]} Prediction</h2>

            <h3>{category}</h3>

            </div>

            """,

            unsafe_allow_html=True

        )

        st.metric(

            "Prediction Confidence",

            f"{confidence*100:.2f}%"

        )

# ==========================================================
# Preprocessed Text
# ==========================================================

        with st.expander("📝 Preprocessed Text"):

            st.write(cleaned)

# ==========================================================
# Probability Table
# ==========================================================

        st.subheader("📊 Prediction Probabilities")

        labels = [

            "World",

            "Sports",

            "Business",

            "Sci/Tech"

        ]

        probability_df = pd.DataFrame({

            "Category": labels,

            "Probability (%)":

            [

                round(prob*100,2)

                for prob in probabilities

            ]

        })

        st.dataframe(

            probability_df,

            use_container_width=True,

            hide_index=True

        )

# ==========================================================
# Probability Chart
# ==========================================================

        st.bar_chart(

            probability_df.set_index(

                "Category"

            )

        )

# ==========================================================
# Model Comparison
# ==========================================================

st.divider()

st.header("📈 Model Performance Comparison")

comparison_df = pd.DataFrame(
    {
        "Model": [
            "Naive Bayes + BoW",
            "Naive Bayes + TF-IDF",
            "Logistic Regression + Embeddings"
        ],
        "Accuracy": [
            90.11,
            89.95,
            88.89
        ]
    }
)

col1, col2 = st.columns([2,1])

with col1:

    st.bar_chart(
        comparison_df.set_index("Model")
    )

with col2:

    st.dataframe(
        comparison_df,
        use_container_width=True,
        hide_index=True
    )

# ==========================================================
# NLP Techniques
# ==========================================================

st.divider()

st.header("📚 NLP Techniques Used")

tab1, tab2, tab3 = st.tabs(
    [
        "Bag of Words",
        "TF-IDF",
        "Sentence Embeddings"
    ]
)

with tab1:

    st.subheader("Bag of Words")

    st.write("""

Bag of Words converts each document into a vector based on word frequency.

**Characteristics:**

- Counts word occurrences.
- Ignores word order.
- Simple and fast.
- Sparse representation.
- Used with Multinomial Naive Bayes.

""")

with tab2:

    st.subheader("TF-IDF")

    st.write("""

TF-IDF gives higher importance to informative words and lower importance to common words.

**Characteristics:**

- Penalizes common words.
- Highlights important words.
- Better weighting than BoW.
- Sparse representation.
- Used with Multinomial Naive Bayes.

""")

with tab3:

    st.subheader("Sentence Embeddings")

    st.write("""

Sentence Embeddings represent the semantic meaning of the entire sentence.

**Model:** all-MiniLM-L6-v2

**Characteristics:**

- Dense representation.
- 384-dimensional vector.
- Captures semantic meaning.
- Generated using Hugging Face Sentence Transformers.
- Used with Logistic Regression.

""")

# ==========================================================
# Workflow
# ==========================================================

st.divider()

st.header("⚙ Project Workflow")

st.code("""

News Article
      │
      ▼
Text Preprocessing
      │
      ▼
Feature Extraction
      │
      ├────────► Bag of Words
      │
      ├────────► TF-IDF
      │
      └────────► Sentence Embeddings
                    │
                    ▼
          Machine Learning Model
                    │
                    ▼
              Prediction

""")

# ==========================================================
# About Dataset
# ==========================================================

st.divider()

st.header("📰 About AG News Dataset")

col1, col2 = st.columns(2)

with col1:
    st.info("""
**Dataset:** AG News

English news articles from 4 major categories.
    """)

with col2:
    st.info("""
**Statistics:**

- Training Samples: 120,000
- Testing Samples: 7,600
- Classes: 4
    """)

st.write("""
**Categories:**

🌍 World | 🏆 Sports | 💰 Business | 💻 Sci/Tech
""")

# ==========================================================
# Technologies
# ==========================================================

st.divider()

st.header("🛠 Technologies Used")

tech1, tech2, tech3 = st.columns(3)

with tech1:

    st.success("""
**Core**

- Python
- Pandas
- NumPy
- NLTK
""")

with tech2:

    st.success("""
**ML**

- Scikit-Learn
- Joblib
- Streamlit
""")

with tech3:

    st.success("""
**Embeddings**

- SentenceTransformers
- Hugging Face
- MiniLM
""")

# ==========================================================
# Footer
# ==========================================================

st.divider()

st.markdown(
"""
<div class="footer">

<h4>AG News Classification System</h4>

<p>AI Tools Course Project</p>

<p>

Implemented using Bag of Words, TF-IDF, Sentence Embeddings,

Multinomial Naive Bayes, Logistic Regression, Streamlit.

</p>

</div>
""",
unsafe_allow_html=True
)
