# ==========================================
# ASSIGNMENT 7: TEXT ANALYTICS
# ==========================================

# ------------------------------------------
# STEP 1: INSTALL & IMPORT LIBRARIES
# ------------------------------------------

# Run once if not installed:
# !pip install nltk scikit-learn

import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk import pos_tag

from sklearn.feature_extraction.text import TfidfVectorizer

# Download required resources (run once)
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('averaged_perceptron_tagger')
nltk.download('wordnet')


# ------------------------------------------
# STEP 2: SAMPLE DOCUMENT
# ------------------------------------------

text = """
Data science is an interdisciplinary field that uses scientific methods,
processes, algorithms, and systems to extract knowledge and insights from data.
It involves statistics, machine learning, and data analysis.
"""


print("Original Text:\n", text)


# ------------------------------------------
# STEP 3: TOKENIZATION
# ------------------------------------------

# Split text into words
tokens = word_tokenize(text)

print("\nTokens:")
print(tokens)


# ------------------------------------------
# STEP 4: POS TAGGING
# ------------------------------------------

# Assign part-of-speech tags
pos_tags = pos_tag(tokens)

print("\nPOS Tags:")
print(pos_tags)


# ------------------------------------------
# STEP 5: STOP WORD REMOVAL
# ------------------------------------------

stop_words = set(stopwords.words('english'))

filtered_tokens = [word for word in tokens if word.lower() not in stop_words]

print("\nAfter Stop Word Removal:")
print(filtered_tokens)


# ------------------------------------------
# STEP 6: STEMMING
# ------------------------------------------

stemmer = PorterStemmer()

stemmed_words = [stemmer.stem(word) for word in filtered_tokens]

print("\nStemmed Words:")
print(stemmed_words)


# ------------------------------------------
# STEP 7: LEMMATIZATION
# ------------------------------------------

lemmatizer = WordNetLemmatizer()

lemmatized_words = [lemmatizer.lemmatize(word) for word in filtered_tokens]

print("\nLemmatized Words:")
print(lemmatized_words)


# ------------------------------------------
# STEP 8: TF-IDF REPRESENTATION
# ------------------------------------------

# Create sample documents (you need more than 1 for IDF)
documents = [
    text,
    "Machine learning is a part of data science",
    "Data analysis involves statistics and algorithms"
]

vectorizer = TfidfVectorizer()

tfidf_matrix = vectorizer.fit_transform(documents)

print("\nTF-IDF Matrix:")
print(tfidf_matrix.toarray())

print("\nFeature Names:")
print(vectorizer.get_feature_names_out())