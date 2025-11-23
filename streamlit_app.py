import streamlit as st
import pandas as pd
from pathlib import Path
from scipy.sparse import load_npz
import requests

import streamlit as st
import pandas as pd
from pathlib import Path
import numpy as np
import os

# Setup NLTK data on first run
@st.cache_resource
def setup_nltk_data():
    """Download NLTK data once per session"""
    try:
        import nltk
        import ssl
        
        # Handle SSL certificate issues
        try:
            _create_unverified_https_context = ssl._create_unverified_context
        except AttributeError:
            pass
        else:
            ssl._create_default_https_context = _create_unverified_https_context
        
        # Download required data
        nltk.download('stopwords', quiet=True)
        nltk.download('punkt', quiet=True) 
        nltk.download('punkt_tab', quiet=True)
        nltk.download('wordnet', quiet=True)
        nltk.download('omw-1.4', quiet=True)
        return True
    except Exception as e:
        st.warning(f"NLTK setup failed: {e}")
        return False

# Initialize NLTK data
setup_nltk_data()
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from scipy.sparse import csr_matrix
import re
import tqdm
from collections import defaultdict
from collections import Counter
# Try to import NLTK with fallback handling
try:
    import nltk
    from nltk.corpus import stopwords
    from nltk.tokenize import word_tokenize
    from nltk.stem import WordNetLemmatizer
    
    # Download required NLTK data if not already present
    try:
        # Check if stopwords are available
        stopwords.words('english')
    except LookupError:
        # Download stopwords if not available
        nltk.download('stopwords', quiet=True)
        
    try:
        # Check if punkt tokenizer is available
        word_tokenize("test")
    except LookupError:
        # Download punkt if not available
        nltk.download('punkt', quiet=True)
        
    try:
        # Check if wordnet is available
        lemmatizer = WordNetLemmatizer()
        lemmatizer.lemmatize("test")
    except LookupError:
        # Download wordnet if not available
        nltk.download('wordnet', quiet=True)
        
    NLTK_AVAILABLE = True
    
except ImportError:
    # NLTK not available, define fallback functions
    NLTK_AVAILABLE = False
    
    def word_tokenize(text):
        """Fallback tokenizer using regex"""
        import re
        return re.findall(r'\b\w+\b', text.lower())
    
    class WordNetLemmatizer:
        """Fallback lemmatizer that does nothing"""
        def lemmatize(self, word):
            return word.lower()
    
    # Define basic stopwords set as fallback
    basic_stopwords = {
        'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 
        'with', 'by', 'is', 'are', 'was', 'were', 'be', 'been', 'being', 'have', 
        'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could', 'should', 
        'may', 'might', 'must', 'can', 'this', 'that', 'these', 'those', 'i', 
        'you', 'he', 'she', 'it', 'we', 'they', 'me', 'him', 'her', 'us', 'them'
    }
from scipy.sparse import save_npz, load_npz

contraction_map = {
    # Negative contractions
    "ain't": "am not",
    "aren't": "are not",
    "can't": "cannot",
    "couldn't": "could not",
    "didn't": "did not",
    "doesn't": "does not",
    "don't": "do not",
    "hadn't": "had not",
    "hasn't": "has not",
    "haven't": "have not",
    "isn't": "is not",
    "mightn't": "might not",
    "mustn't": "must not",
    "needn't": "need not",
    "shan't": "shall not",
    "shouldn't": "should not",
    "wasn't": "was not",
    "weren't": "were not",
    "won't": "will not",
    "wouldn't": "would not",
    
    # Pronoun contractions
    "i'm": "i am",
    "you're": "you are",
    "he's": "he is",
    "she's": "she is",
    "it's": "it is",
    "we're": "we are",
    "they're": "they are",
    "i've": "i have",
    "you've": "you have",
    "we've": "we have",
    "they've": "they have",
    "i'd": "i would",
    "you'd": "you would",
    "he'd": "he would",
    "she'd": "she would",
    "we'd": "we would",
    "they'd": "they would",
    "i'll": "i will",
    "you'll": "you will",
    "he'll": "he will",
    "she'll": "she will",
    "we'll": "we will",
    "they'll": "they will",
    
    # Misc contractions
    "let's": "let us",
    "who's": "who is",
    "what's": "what is",
    "here's": "here is",
    "there's": "there is",
    "when's": "when is",
    "where's": "where is",
    "why's": "why is",
    "how's": "how is",
    "y'all": "you all",
    "o'clock": "of the clock",
    
    # Informal / common text contractions
    "ma'am": "madam",
    "gonna": "going to",
    "wanna": "want to",
    "gotta": "got to",
    "lemme": "let me",
    "gimme": "give me",
    "kinda": "kind of",
    "ain’t": "am not",
    "y’all": "you all",
    "could’ve": "could have",
    "should’ve": "should have",
    "would’ve": "would have",
    "might’ve": "might have",
    "must’ve": "must have",
    "shan’t": "shall not",
    "let’s": "let us"
}
def expand_contractions(text):
    for contraction, expanded in contraction_map.items():
        text = text.replace(contraction, expanded)
    return text

#Load in data
# tf_idf_matrix = load_npz("Dataset/sparse_matrix.npz")
# df = pd.read_csv("Dataset/cleaned.csv",usecols = ['Id','Score_question','Body_question','Score_answer','Body_answer'])
# word_index_df = pd.read_csv('Dataset/word_to_index.csv', keep_default_na=False)
# unique_words = dict(zip(word_index_df['word'], word_index_df['index']))
# idf = pd.read_csv('Dataset/idf.csv', keep_default_na=False)
# idf = dict(zip(idf['word'], idf['idf_score']))
# df = df.dropna()
# unique_df = df[['Body_question',"Id"]].drop_duplicates()

# Initialize NLTK components or fallbacks
if NLTK_AVAILABLE:
    try:
        stop_words = set(stopwords.words('english')) - {"not", "no", "never"}
        lemmatizer = WordNetLemmatizer()
    except Exception as e:
        # Fallback if NLTK data is still not available
        stop_words = basic_stopwords - {"not", "no", "never"}
        lemmatizer = WordNetLemmatizer()
        st.warning(f"⚠️ NLTK data not fully available, using basic stopwords: {e}")
else:
    stop_words = basic_stopwords - {"not", "no", "never"}
    lemmatizer = WordNetLemmatizer()
    st.info("ℹ️ Using basic text processing (NLTK not available)")
def preprocess_text(text):
    # Expand contractions
    text = expand_contractions(text)
    
    # Tokenization
    tokens = word_tokenize(text)

    # Lowercase and keep only alphabetic words
    tokens = [word for word in tokens if word.isalpha()]

    # Remove stopwords
    tokens = [w for w in tokens if w not in stop_words]

    # Lemmatize
    tokens = [lemmatizer.lemmatize(w) for w in tokens]
    return " ".join(tokens)

def chatbot_reply(user_query):
    # Transform user query into TF-IDF vector using the same steps we did on the dataframe
    user_query = preprocess_text(user_query).split()
    tf = Counter(user_query)
    length = len(user_query)
    data,cols = [],[]
    for word,count in tf.items():
        if word in unique_words:
            data.append((count/length)*idf[word])
            cols.append(unique_words[word])
    query_vec = csr_matrix((data, ([0]*len(cols), cols)), shape=(1, len(unique_words)))

    # Compute cosine similarity across whole df
    similarity = cosine_similarity(query_vec, tf_idf_matrix).flatten()
    
    # Find the most similar question
    idx = similarity.argmax()
    # print(idx)
    Id = unique_df.iloc[idx]['Id']
    best_ans = df[df['Id'] == Id].sort_values('Score_answer',ascending=False).iloc[0]
    # Retrieve the best matching Q&A
    return best_ans["Body_answer"], best_ans["Body_question"], similarity[idx]

# Set the title and favicon that appear in the Browser's tab bar.
st.set_page_config(
    page_title='StackBot',
    page_icon=':earth_americas:', # This is an emoji shortcode. Could be a URL too.
)

# Memory-optimized data loading
@st.cache_data
def download_from_gcs(bucket_name, source_blob_name, destination_file_name):
    """Downloads a file from GCS if it doesn't exist locally."""
    if not Path(destination_file_name).exists():
        gcs_url = f"https://storage.googleapis.com/{bucket_name}/{source_blob_name}"
        st.info(f"Downloading {destination_file_name} from GCS...")
        try:
            response = requests.get(gcs_url, stream=True)
            response.raise_for_status()  # Raise an exception for bad status codes
            with open(destination_file_name, "wb") as f:
                for chunk in response.iter_content(chunk_size=8192):
                    f.write(chunk)
            st.success(f"✅ Downloaded {destination_file_name}.")
            return True
        except requests.exceptions.RequestException as e:
            st.error(f"Failed to download {destination_file_name}: {e}")
            return False
    return True

@st.cache_data
def load_essential_data():
    """Load all necessary data, downloading from GCS if needed."""
    # Define GCS bucket and file names
    bucket = "stackbot"
    files_to_download = {
        "cleaned.csv": "cleaned.csv",
        "sparse_matrix.npz": "Dataset/sparse_matrix.npz",
        "word_to_index.csv": "Dataset/word_to_index.csv",
        "idf.csv": "Dataset/idf.csv",
        "unique_df.csv": "Dataset/unique_df.csv"
    }

    # Ensure Dataset directory exists
    Path("Dataset").mkdir(exist_ok=True)

    # Download all files
    for source, dest in files_to_download.items():
        if not download_from_gcs(bucket, source, dest):
            st.error(f"Could not load {dest}. App may not function correctly.") # Return None for all expected values
            return None, None, None, None, None

    # Load data into memory
    try:
        df = pd.read_csv("cleaned.csv")
        tf_idf_matrix = load_npz("Dataset/sparse_matrix.npz")
        word_index_df = pd.read_csv('Dataset/word_to_index.csv', keep_default_na=False)
        unique_words = dict(zip(word_index_df['word'], word_index_df['index']))
        idf_df = pd.read_csv('Dataset/idf.csv', keep_default_na=False)
        idf = dict(zip(idf_df['word'], idf_df['idf_score']))
        unique_df = pd.read_csv("Dataset/unique_df.csv")
        st.success("✅ All datasets loaded successfully.")
        return df, tf_idf_matrix, unique_words, idf, unique_df
    except Exception as e:
        st.error(f"Error loading dataset: {e}")
        return None, None, None, None, None

# Load essential data
df, tf_idf_matrix, unique_words, idf, unique_df = load_essential_data()
if df is not None:
    df = df.dropna()

def generate_response(query: str):
    """Generate response - searches dataset and provides meaningful output"""
    if not query or query.strip() == "":
        return "Please enter a question to get started!"
    
    answer, question, score = chatbot_reply(query)
    
    try:           
        return f"**Question:** {question}\n\n**Answer (Score: {score}):** {answer}"
        # return f"Found a related question '{best_match.get('Title', 'Unknown')}' but no detailed answer is available."
    except Exception as e:
        return f"Search error occurred: {str(e)}. Falling back to simple response: {query[::-1]}"
    
    # else:
    #     return f"Dataset not available. Echo response: {query[::-1]}"

def thumbs_up():
    st.session_state["feedback_given"] = True
    st.session_state["user_satisfied"] = True

def thumbs_down():
    # Increment bad query counter
    st.session_state["bad_query_count"] += 1
    # Regenerate response
    if st.session_state.user_query:
        st.session_state["response_text"] = generate_response(st.session_state.user_query)
    st.session_state["feedback_given"] = False
    st.session_state["user_satisfied"] = False

def text_update():
    if st.session_state.user_query:
        st.session_state["response_text"] = generate_response(st.session_state.user_query)
        st.session_state["feedback_given"] = False
        st.session_state["user_satisfied"] = False

# Initialize session state
if "response_text" not in st.session_state:
    st.session_state["response_text"] = ""
if "bad_query_count" not in st.session_state:
    st.session_state["bad_query_count"] = 0
if "feedback_given" not in st.session_state:
    st.session_state["feedback_given"] = False
if "user_satisfied" not in st.session_state:
    st.session_state["user_satisfied"] = False

# Display memory usage info and search statistics
st.sidebar.header("📊 System Status")

if df is not None and len(df) > 0:
    memory_usage = df.memory_usage(deep=True).sum() / 1024**2
    st.sidebar.metric("Dataset Memory Usage", f"{memory_usage:.1f} MB")
    st.sidebar.metric("Dataset Size", f"{len(df):,} rows")
    st.sidebar.metric("Available Columns", f"{len(df.columns)}")
    
    # Memory status indicator
    if memory_usage < 10:
        st.sidebar.success(f"🟢 Excellent memory usage")
    elif memory_usage < 50:
        st.sidebar.info(f"🟡 Good memory usage") 
    else:
        st.sidebar.warning(f"🟠 High memory usage")
    
    # Show column info
    with st.sidebar.expander("Dataset Columns"):
        for col in df.columns:
            st.write(f"• {col}")
            
    st.sidebar.success("✅ Dataset loaded successfully")
    
    # Dataset options
    with st.sidebar.expander("📁 Dataset Configuration"):
        st.write("**Currently configured to use:**")
        st.write("• `cleaned.csv`")
        st.info("App is configured to download the full dataset from GCS.")
        
else:
    st.sidebar.error("❌ Dataset not available")
    st.sidebar.write("The system will use fallback responses.")
    
# Main interface
st.title("StackBot - Memory Optimized")

# Add some example queries to help users
st.markdown("**Try asking about:** *python arrays*, *javascript functions*, *error handling*, *data structures*")

user_query = st.text_input("Ask a question", key="user_query", on_change=text_update, placeholder="e.g., 'python list comprehension' or 'javascript async await'")

# Display bad query counter
if st.session_state["bad_query_count"] > 0:
    st.error(f"Bad queries: {st.session_state['bad_query_count']}")

# Display the response with feedback buttons
if st.session_state["response_text"]:
    # Show response in a nice container
    st.subheader("📝 Response")
    
    # Use markdown for better formatting
    st.markdown(st.session_state["response_text"])
    
    # Feedback section
    st.divider()
    col1, col2, col3, col4 = st.columns([3, 1, 1, 2])
    
    with col1:
        st.caption("Was this response helpful?")
    
    # Only show feedback buttons if user hasn't given feedback yet
    if not st.session_state["feedback_given"]:
        with col2:
            st.button("👍 Helpful", key="thumbs_up", on_click=thumbs_up, help="Good response")
        
        with col3:
            st.button("👎 Not helpful", key="thumbs_down", on_click=thumbs_down, help="Bad response - regenerate")
    else:
        if st.session_state["user_satisfied"]:
            with col2:
                st.success("👍 Thanks for the feedback!")
        else:
            with col2:
                st.info("🔄 Regenerated")
            with col4:
                st.caption("Try rephrasing your question for better results")
else:
    # Show helpful message when no query yet
    if not st.session_state.get("user_query", "").strip():
        st.info("👆 Enter a programming question above to get started!")
