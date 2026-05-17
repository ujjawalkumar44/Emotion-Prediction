# 🎭 Emotion Predictor

A beautiful, modern, and highly interactive Machine Learning web application built with Streamlit that predicts the underlying emotion of a given text sentence. 

The model is trained to recognize 6 different emotions:
- 😊 Joy
- 😢 Sadness
- 😡 Anger
- 😨 Fear
- 😲 Surprise
- ❤️ Love

## ✨ Features
- **Machine Learning Backend**: Powered by Scikit-Learn using a `TfidfVectorizer` (with n-grams) and a `LogisticRegression` model.
- **Natural Language Processing**: Uses `nltk` to tokenize text, remove stop words (intelligently handling negations), and clean the input data.
- **Modern Glassmorphism UI**: A stunning, premium user interface built entirely with custom CSS within Streamlit. It features:
  - Floating animated background orbs
  - Heartbeat emoji animations
  - Dynamic gradient sweeping buttons
  - 3D pop-in result cards
- **Fast & Responsive**: Cached model loading for instantaneous predictions.

## 🚀 How to Run Locally

1. **Clone the repository**
   ```bash
   git clone https://github.com/ujjawalkumar44/Emotion-Prediction.git
   cd Emotion-Prediction
   ```

2. **Install the dependencies**
   Ensure you have Python installed, then run:
   ```bash
   pip install -r requirements.txt
   ```

3. **(Optional) Retrain the Model**
   The pre-trained `.joblib` models are already included in the repository. However, if you wish to modify the data and retrain them using the provided dataset (`train.txt`):
   ```bash
   python train_model.py
   ```

4. **Run the Streamlit App**
   ```bash
   streamlit run app.py
   ```
   *The app will automatically open in your default web browser.*

## 🛠️ Technologies Used
- **Python 3**
- **[Streamlit](https://streamlit.io/)**: Frontend & Web Server
- **[Scikit-Learn](https://scikit-learn.org/)**: Machine Learning Modeling
- **[NLTK](https://www.nltk.org/)**: Natural Language Processing
- **Pandas & Joblib**: Data manipulation and model saving
- **Custom CSS3**: Advanced UI/UX animations
