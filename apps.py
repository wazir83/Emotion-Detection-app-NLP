import streamlit as st
import pickle
import string
import nltk
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
import pandas as pd

# Download required NLTK data
@st.cache_resource
def download_nltk_data():
    try:
        nltk.data.find('corpora/stopwords')
    except LookupError:
        nltk.download('stopwords')
    try:
        nltk.data.find('tokenizers/punkt')
    except LookupError:
        nltk.download('punkt')

download_nltk_data()

# Load the trained model and vectorizer
@st.cache_resource
def load_model():
    try:
        with open('logistic_model.pkl', 'rb') as file:
            model = pickle.load(file)
        with open('tfidf_vectorizer.pkl', 'rb') as file:
            vectorizer = pickle.load(file)
        return model, vectorizer
    except FileNotFoundError:
        st.error("Model files not found! Please ensure 'logistic_model.pkl' and 'tfidf_vectorizer.pkl' are in the same directory.")
        return None, None

# Text preprocessing functions
def remove_punc(txt):
    return txt.translate(str.maketrans('', '', string.punctuation))

def remove_numbers(txt):
    return ''.join([char for char in txt if not char.isdigit()])

def remove_emojis(txt):
    return ''.join([char for char in txt if char.isascii()])

def remove_stopwords(txt):
    stop_words = set(stopwords.words('english'))
    stop_words.add('i')
    stop_words.add('not')
    words = txt.split()
    cleaned = [word for word in words if word not in stop_words]
    return ' '.join(cleaned)

def preprocess_text(text):
    # Convert to lowercase
    text = text.lower()
    # Remove punctuation
    text = remove_punc(text)
    # Remove numbers
    text = remove_numbers(text)
    # Remove emojis
    text = remove_emojis(text)
    # Remove stopwords
    text = remove_stopwords(text)
    return text

# Emotion label mapping (update this based on your training data)
emotion_labels = {
    0: "Joy",
    1: "Sadness",
    2: "Anger",
    3: "Fear",
    4: "Love",
    5: "Surprise"
}

# Streamlit UI
st.set_page_config(page_title="Emotion Detection App", page_icon="😊", layout="wide")

# Custom CSS for better styling
st.markdown("""
    <style>
    .main {
        padding: 2rem;
    }
    .stButton>button {
        width: 100%;
        background-color: #4CAF50;
        color: white;
        padding: 0.5rem;
        font-size: 1.1rem;
        border-radius: 10px;
    }
    .emotion-result {
        font-size: 2rem;
        font-weight: bold;
        text-align: center;
        padding: 2rem;
        border-radius: 10px;
        margin-top: 1rem;
    }
    </style>
    """, unsafe_allow_html=True)

# Header
st.title("🎭 Emotion Detection App")
st.markdown("### Analyze the emotion behind your text")
st.markdown("---")

# Load model
model, vectorizer = load_model()

if model is not None and vectorizer is not None:
    # Create two columns for layout
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("Enter Your Text")
        user_input = st.text_area(
            "Type or paste your text here:",
            height=200,
            placeholder="E.g., I am so happy today! Everything is going great."
        )
        
        predict_button = st.button("🔍 Detect Emotion")
    
    with col2:
        st.subheader("About")
        st.info("""
        This app uses machine learning to detect emotions in text.
        
        **Supported Emotions:**
        - 😊 Joy
        - 😢 Sadness
        - 😠 Anger
        - 😨 Fear
        - 💕 Love
        - 😲 Surprise
        """)
    
    # Prediction
    if predict_button:
        if user_input.strip():
            with st.spinner("Analyzing emotion..."):
                # Preprocess the input
                processed_text = preprocess_text(user_input)
                
                # Transform using the loaded vectorizer
                text_vectorized = vectorizer.transform([processed_text])
                
                # Predict emotion
                prediction = model.predict(text_vectorized)[0]
                prediction_proba = model.predict_proba(text_vectorized)[0]
                
                # Get emotion label
                detected_emotion = emotion_labels.get(prediction, "Unknown")
                confidence = max(prediction_proba) * 100
                
                # Display results
                st.markdown("---")
                st.subheader("Results")
                
                # Emotion emojis
                emotion_emojis = {
                    "Joy": "😊",
                    "Sadness": "😢",
                    "Anger": "😠",
                    "Fear": "😨",
                    "Love": "💕",
                    "Surprise": "😲"
                }
                
                # Color mapping
                emotion_colors = {
                    "Joy": "#FFD700",
                    "Sadness": "#4169E1",
                    "Anger": "#DC143C",
                    "Fear": "#9370DB",
                    "Love": "#FF69B4",
                    "Surprise": "#FF8C00"
                }
                
                emoji = emotion_emojis.get(detected_emotion, "🎭")
                color = emotion_colors.get(detected_emotion, "#333333")
                
                st.markdown(
                    f'<div class="emotion-result" style="background-color: {color}20; border: 2px solid {color};">'
                    f'{emoji} <span style="color: {color};">{detected_emotion}</span>'
                    f'<br><span style="font-size: 1.2rem;">Confidence: {confidence:.2f}%</span>'
                    f'</div>',
                    unsafe_allow_html=True
                )
                
                # Show probability distribution
                st.subheader("Probability Distribution")
                prob_df = pd.DataFrame({
                    'Emotion': [emotion_labels.get(i, f"Emotion {i}") for i in range(len(prediction_proba))],
                    'Probability': prediction_proba
                }).sort_values('Probability', ascending=False)
                
                st.bar_chart(prob_df.set_index('Emotion'))
                
                # Show processed text
                with st.expander("View Preprocessed Text"):
                    st.write(f"**Original:** {user_input}")
                    st.write(f"**Processed:** {processed_text}")
        else:
            st.warning("⚠️ Please enter some text to analyze!")
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: #666; padding: 1rem;'>
        <p>Built with Streamlit | Powered by Machine Learning</p>
    </div>
    """, unsafe_allow_html=True)
else:
    st.error("Unable to load the model. Please ensure the model files are available.")