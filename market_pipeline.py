import yfinance as yf
import pandas as pd
from ta.trend import MACD
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import requests

# === 1. Download Historical Price Data ===
ticker = 'AAPL'
stock = yf.Ticker(ticker)
hist = stock.history(period="6mo")
hist = hist[['Open', 'High', 'Low', 'Close', 'Volume']]
print("Price data downloaded.\n")

# === 2. Calculate MACD Indicator ===
macd = MACD(close=hist['Close'])
hist['MACD'] = macd.macd()
hist['MACD_signal'] = macd.macd_signal()
hist['MACD_diff'] = macd.macd_diff()
print("MACD calculated.\n")

# === 3. Fetch a News Headline (Manually for Now) ===
headline = "Apple stock soars after impressive earnings report"

# === 4. Sentiment Analysis with VADER ===
analyzer = SentimentIntensityAnalyzer()
sentiment_score = analyzer.polarity_scores(headline)
print(f"Headline: {headline}")
print(f"Sentiment Score: {sentiment_score['compound']:.3f}")

# === 5. Show Final Table Preview ===
print("\nPreview of final data with MACD:")
print(hist.tail(10))


# 6. Fetch News Using NewsAPI
api_key = 'e7039e161c2846138a375bf3d1101b5c'  # Replace with your NewsAPI key
query = 'Apple stock OR "Apple Inc" OR AAPL'
url = (
    f"https://newsapi.org/v2/everything?"
    f"qInTitle=Apple&"
    f"language=en&"
    f"sortBy=publishedAt&"
    f"pageSize=10&"
    f"domains=finance.yahoo.com,cnbc.com,marketwatch.com,wsj.com,bloomberg.com,forbes.com&"
    f"apiKey={api_key}"
)

response = requests.get(url)
data = response.json()

if data["status"] == "ok" and data["articles"]:
    print("🧠 Relevant Headlines with Sentiment:")
    for article in data["articles"]:
        headline = article["title"]
        # Additional keyword filter (optional)
        if any(keyword in headline.lower() for keyword in ['apple', 'aapl', 'earnings', 'stock', 'iphone', 'mac', 'services']):
            sentiment = analyzer.polarity_scores(headline)
            print(f"📰 {headline}")
            print(f"📊 Sentiment Score: {sentiment['compound']:.3f}\n")
else:
    print("⚠️ No relevant headlines found.")
