from textblob import TextBlob
import joblib

def predict_sentiment(text):
    polarity = TextBlob(text).sentiment.polarity
    if polarity > 0.2:
        return "Positive"
    elif polarity < -0.2:
        return "Negative"
    else:
        return "Neutral"

joblib.dump(predict_sentiment, "sentiment_model.pkl")
print("Model saved as sentiment_model.pkl")
