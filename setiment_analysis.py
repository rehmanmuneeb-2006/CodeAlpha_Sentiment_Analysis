import pandas as pd
from textblob import TextBlob
import matplotlib.pyplot as plt
import seaborn as sns
import re

# 1. Load the dataset
df = pd.read_csv("reviews_data.csv")
print("Dataset Loaded Successfully! Total Reviews:", len(df))

# 2. Function to classify Sentiment (Positive, Negative, Neutral)
def get_sentiment(text):
    analysis = TextBlob(str(text))
    polarity = analysis.sentiment.polarity
    if polarity > 0.1:
        return "Positive"
    elif polarity < -0.1:
        return "Negative"
    else:
        return "Neutral"

# 3. NLP Emotion Lexicon Dictionary & Detection Function
emotion_lexicon = {
    "Joy": ["love", "amazing", "stunning", "smooth", "recommended", "comfortable", "stylish", "compliments", "best", "incredible", "seamlessly", "heartwarming", "inspiring", "hooked", "clear", "great", "happy"],
    "Anger": ["terrible", "frustrating", "worst", "refused", "defective", "never", "broke", "dangerous", "poorly", "stay away", "waste", "bad"],
    "Sadness": ["disappointed", "cheap", "wrong", "slow", "boring", "unhappy", "regret"],
    "Trust": ["okay", "fine", "basic", "on time", "standard", "matches", "description", "reliable", "easy"]
}

def get_emotion(text):
    words = re.findall(r'\b\w+\b', str(text).lower())
    emotion_scores = {emotion: 0 for emotion in emotion_lexicon}
    
    for emotion, keywords in emotion_lexicon.items():
        for word in words:
            if word in keywords:
                emotion_scores[emotion] += 1
                
    best_emotion = max(emotion_scores, key=emotion_scores.get)
    if emotion_scores[best_emotion] > 0:
        return best_emotion
    return "Neutral"

# Apply functions to the dataset
df["Polarity_Score"] = df["Review_Text"].apply(lambda x: round(TextBlob(str(x)).sentiment.polarity, 2))
df["Sentiment"] = df["Review_Text"].apply(get_sentiment)
df["Detected_Emotion"] = df["Review_Text"].apply(get_emotion)

# 4. Save the analyzed results to a new CSV file
df.to_csv("analyzed_sentiments.csv", index=False)
print("\nAnalysis Complete! Results saved to 'analyzed_sentiments.csv'.\n")

# 5. Display Summary & Business Insights
print("--- SENTIMENT DISTRIBUTION ---")
print(df["Sentiment"].value_counts())

print("\n--- TOP DETECTED EMOTIONS ---")
print(df["Detected_Emotion"].value_counts())

print("\n--- CATEGORY-WISE SENTIMENT INSIGHTS ---")
print(pd.crosstab(df["Product_Category"], df["Sentiment"]))

# 6. Generate Visualizations for Trends & Public Opinion
plt.figure(figsize=(12, 5))

# Chart 1: Overall Sentiment Distribution
plt.subplot(1, 2, 1)
sns.countplot(data=df, x="Sentiment", hue="Sentiment", palette={"Positive": "#2ecc71", "Neutral": "#95a5a6", "Negative": "#e74c3c"}, legend=False)
plt.title("Overall Customer Sentiment Distribution")
plt.xlabel("Sentiment")
plt.ylabel("Number of Reviews")

# Chart 2: Sentiment by Product Category
plt.subplot(1, 2, 2)
sns.countplot(data=df, x="Product_Category", hue="Sentiment", palette={"Positive": "#2ecc71", "Neutral": "#95a5a6", "Negative": "#e74c3c"})
plt.title("Sentiment Trends Across Product Categories")
plt.xlabel("Product Category")
plt.ylabel("Count")

plt.tight_layout()
plt.savefig("sentiment_analysis_charts.png")
print("\nCharts saved as 'sentiment_analysis_charts.png'!")
plt.show()