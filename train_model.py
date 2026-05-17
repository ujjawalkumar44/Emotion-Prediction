import pandas as pd
import string
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import joblib
import warnings
warnings.filterwarnings('ignore')

nltk.download('punkt')
nltk.download('stopwords')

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

if __name__ == "__main__":
    print("Loading data...")
    df = pd.read_csv('train.txt', sep=';', header=None, names=['text', 'emotion'])

    print("Cleaning text...")
    df['text'] = df['text'].apply(clean_text)

    print("Vectorizing...")
    tfidf_vectorizer = TfidfVectorizer(ngram_range=(1, 2))
    X = tfidf_vectorizer.fit_transform(df['text'])
    y = df['emotion']

    print("Training model...")
    logi_model = LogisticRegression(max_iter=1000, class_weight='balanced')
    logi_model.fit(X, y)

    print("Saving model and vectorizer...")
    joblib.dump(logi_model, 'emotion_model.joblib')
    joblib.dump(tfidf_vectorizer, 'tfidf_vectorizer.joblib')

    print("Done!")
