import streamlit as st
import joblib
import string
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
import os

# Download NLTK data if not already present
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    nltk.data.find('tokenizers/punkt_tab')
except LookupError:
    nltk.download('punkt_tab')

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

# Streamlit App Configuration
st.set_page_config(page_title="Emotion Predictor", page_icon="🎭", layout="centered")

# Custom CSS for a beautiful UI
st.markdown("""
    <style>
    /* Animations */
    @keyframes gradientBG {
        0% { background-position: 0% 50%; }
        50% { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }
    @keyframes floatOrb {
        0% { transform: translate(0, 0) scale(1); }
        100% { transform: translate(100px, 50px) scale(1.2); }
    }
    @keyframes floatOrb2 {
        0% { transform: translate(0, 0) scale(1); }
        100% { transform: translate(-100px, -50px) scale(1.5); }
    }
    @keyframes dropIn {
        0% { opacity: 0; transform: translateY(-50px) scale(0.9); }
        100% { opacity: 1; transform: translateY(0) scale(1); }
    }
    @keyframes popIn {
        0% { opacity: 0; transform: scale(0.5) translateY(50px) rotateX(-20deg); }
        100% { opacity: 1; transform: scale(1) translateY(0) rotateX(0); }
    }
    @keyframes heartBeat {
        0%, 100% { transform: scale(1) rotate(0deg); }
        10%, 30% { transform: scale(1.2) rotate(10deg); }
        20% { transform: scale(1.05) rotate(-5deg); }
    }
    @keyframes shine {
        to { background-position: 200% center; }
    }
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(10px); }
        to { opacity: 1; transform: translateY(0); }
    }

    /* Global styling & Background */
    .stApp > header {
        background-color: transparent !important;
    }
    .stApp {
        background: linear-gradient(-45deg, #0f0c29, #302b63, #24243e);
        background-size: 400% 400%;
        animation: gradientBG 15s ease infinite;
        color: #ffffff;
        font-family: 'Inter', sans-serif;
        overflow: hidden;
    }
    
    /* Floating Orbs */
    .stApp::before {
        content: '';
        position: fixed;
        width: 40vw;
        height: 40vw;
        border-radius: 50%;
        background: radial-gradient(circle, rgba(255,107,107,0.3) 0%, rgba(255,107,107,0) 70%);
        top: -10%;
        left: -10%;
        filter: blur(60px);
        animation: floatOrb 10s ease-in-out infinite alternate;
        pointer-events: none;
        z-index: 0;
    }
    .stApp::after {
        content: '';
        position: fixed;
        width: 35vw;
        height: 35vw;
        border-radius: 50%;
        background: radial-gradient(circle, rgba(72,219,251,0.25) 0%, rgba(72,219,251,0) 70%);
        bottom: -10%;
        right: -10%;
        filter: blur(60px);
        animation: floatOrb2 12s ease-in-out infinite alternate;
        pointer-events: none;
        z-index: 0;
    }
    
    /* Ensure content stays above the orbs */
    .block-container {
        z-index: 1;
        position: relative;
    }

    /* Header styling */
    .main-header {
        text-align: center;
        font-size: 4rem;
        font-weight: 900;
        background: linear-gradient(to right, #ff6b6b, #feca57, #48dbfb, #1dd1a1, #ff6b6b);
        background-size: 200% auto;
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        animation: shine 5s linear infinite, dropIn 1s cubic-bezier(0.25, 1, 0.5, 1) backwards;
        margin-bottom: 0px;
        padding-bottom: 10px;
    }
    .sub-header {
        text-align: center;
        font-size: 1.3rem;
        color: #dcdde1;
        margin-top: -10px;
        margin-bottom: 50px;
        font-weight: 300;
        animation: fadeIn 1.2s ease-in-out backwards;
        animation-delay: 0.3s;
    }
    
    h3 {
        text-align: center !important;
        font-weight: 300 !important;
        color: #f1f2f6 !important;
        letter-spacing: 1px;
        animation: fadeIn 2s ease backwards;
        animation-delay: 0.5s;
    }

    /* Input bar styling */
    div[data-testid="stTextInput"] > div > div > input {
        background-color: rgba(255, 255, 255, 0.08);
        border: 2px solid rgba(255, 255, 255, 0.2);
        border-radius: 40px;
        color: white;
        font-size: 1.3rem;
        padding: 20px 30px;
        box-shadow: inset 0 2px 4px rgba(0,0,0,0.5), 0 4px 15px rgba(0,0,0,0.2);
        backdrop-filter: blur(10px);
        transition: all 0.4s cubic-bezier(0.175, 0.885, 0.32, 1.275);
    }
    div[data-testid="stTextInput"] > div > div > input:focus {
        border-color: #feca57;
        box-shadow: inset 0 2px 4px rgba(0,0,0,0.5), 0 0 25px rgba(254, 202, 87, 0.6);
        background-color: rgba(255, 255, 255, 0.15);
        transform: scale(1.03);
    }

    /* Button styling */
    div[data-testid="stButton"] > button {
        background: linear-gradient(45deg, #ff6b6b, #ff4757, #ff6b6b);
        background-size: 200% auto;
        color: white;
        border: none;
        border-radius: 40px;
        padding: 12px 35px;
        font-size: 1.3rem;
        font-weight: 800;
        letter-spacing: 1px;
        transition: all 0.5s ease;
        width: 100%;
        margin-top: 15px;
        box-shadow: 0 5px 15px rgba(255, 107, 107, 0.4);
    }
    div[data-testid="stButton"] > button:hover {
        background-position: right center;
        transform: translateY(-5px) scale(1.05);
        box-shadow: 0 15px 30px rgba(255, 107, 107, 0.6);
        color: white;
    }
    div[data-testid="stButton"] > button:active {
        transform: translateY(2px) scale(0.98);
    }

    /* Result Card styling */
    .result-card {
        background: rgba(25, 25, 35, 0.7);
        backdrop-filter: blur(20px);
        -webkit-backdrop-filter: blur(20px);
        border: 1px solid rgba(255, 255, 255, 0.15);
        border-top: 1px solid rgba(255, 255, 255, 0.3);
        border-left: 1px solid rgba(255, 255, 255, 0.3);
        border-radius: 30px;
        padding: 40px;
        text-align: center;
        margin-top: 40px;
        animation: popIn 0.8s cubic-bezier(0.25, 1.5, 0.5, 1) backwards;
        box-shadow: 0 25px 50px rgba(0,0,0,0.5);
    }
    .emoji-display {
        font-size: 6rem;
        margin-bottom: 15px;
        display: inline-block;
        animation: heartBeat 2s infinite;
        filter: drop-shadow(0 10px 15px rgba(0,0,0,0.4));
    }
    .emotion-text {
        font-size: 3rem;
        font-weight: 900;
        text-transform: capitalize;
        margin: 0;
        letter-spacing: 2px;
        text-shadow: 0px 4px 10px rgba(0,0,0,0.5);
    }
    .confidence-text {
        font-size: 1.1rem;
        color: #dcdde1;
        margin-top: 10px;
        font-weight: 300;
    }
    </style>
""", unsafe_allow_html=True)

# Helper function for text cleaning
def clean_text(txt):
    txt = txt.lower()
    txt = txt.translate(str.maketrans('','',string.punctuation))
    txt = ''.join([i for i in txt if not i.isdigit()])
    txt = ''.join([i for i in txt if i.isascii()])
    words = word_tokenize(txt)
    stop_words = set(stopwords.words("english"))
    negation_words = {'not', 'no', 'nor', 'aren', 'couldn', 'didn', 'doesn', 'don', 'hadn', 'hasn', 'haven', 'isn', 'mightn', 'mustn', 'shouldn', 'wasn', 'weren', 'won', 'wouldn'}
    stop_words = stop_words - negation_words
    cleaned = [i for i in words if not i in stop_words]
    
    res = []
    i = 0
    while i < len(cleaned):
        if cleaned[i] in negation_words and i + 1 < len(cleaned):
            res.append(cleaned[i] + '_' + cleaned[i+1])
            i += 2
        else:
            res.append(cleaned[i])
            i += 1
            
    return ' '.join(res)

# Emotion to Emoji Mapping
emotion_dict = {
    'sadness': {'emoji': '😢', 'color': '#54a0ff'},
    'anger': {'emoji': '😡', 'color': '#ff6b6b'},
    'love': {'emoji': '❤️', 'color': '#ff9ff3'},
    'surprise': {'emoji': '😲', 'color': '#feca57'},
    'fear': {'emoji': '😨', 'color': '#5f27cd'},
    'joy': {'emoji': '😊', 'color': '#1dd1a1'}
}

@st.cache_resource
def load_models():
    if os.path.exists('emotion_model.joblib') and os.path.exists('tfidf_vectorizer.joblib'):
        model = joblib.load('emotion_model.joblib')
        vectorizer = joblib.load('tfidf_vectorizer.joblib')
        return model, vectorizer
    return None, None

model, vectorizer = load_models()

# App UI
st.markdown('<h1 class="main-header">🎭 Emotion Predictor</h1>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Express yourself, and we will feel it for you.</p>', unsafe_allow_html=True)

if model is None or vectorizer is None:
    st.warning("Models not found. Please wait while they are being trained or run `train_model.py` manually.")
    st.stop()

# Input section
st.markdown("### ✨ How are you feeling today?")
user_input = st.text_input("", placeholder="Type a sentence here... e.g. 'I am so thrilled to see you!'")

col1, col2, col3 = st.columns([1, 2, 1])
with col2:
    predict_btn = st.button("Predict Emotion 🔮")

# Prediction Logic
if predict_btn and user_input:
    with st.spinner("Analyzing your emotions..."):
        cleaned_input = clean_text(user_input)
        vectorized_input = vectorizer.transform([cleaned_input])
        
        prediction = model.predict(vectorized_input)[0]
        probabilities = model.predict_proba(vectorized_input)[0]
        confidence = max(probabilities) * 100
        
        emo_data = emotion_dict.get(prediction, {'emoji': '🤔', 'color': '#ffffff'})
        
        # Result Display
        st.markdown(f"""
            <div class="result-card">
                <div class="emoji-display">{emo_data['emoji']}</div>
                <p class="emotion-text" style="color: {emo_data['color']};">{prediction}</p>
                <p class="confidence-text">Confidence: {confidence:.2f}%</p>
            </div>
        """, unsafe_allow_html=True)
elif predict_btn and not user_input:
    st.error("Please enter a sentence first! 😅")
