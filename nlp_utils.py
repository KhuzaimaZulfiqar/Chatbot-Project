"""
nlp_utils.py -- NLP Preprocessing Module
=========================================
This module handles all text preprocessing before matching.
It uses NLTK (Natural Language Toolkit) to clean and normalize
user input so the matching engine can work accurately.

Steps:
  1. Convert text to lowercase
  2. Remove punctuation and special characters
  3. Tokenize (split text into individual words)
  4. Remove stop words (common words like "the", "is", "a")
  5. Lemmatize (reduce words to their base form, e.g., "running" to "run")
"""

import re       # Regular expressions for text cleaning
import nltk     # Natural Language Toolkit for NLP tasks

# --- Download required NLTK data (runs only once) ---
# 'punkt_tab'   --> Tokenizer models (splits text into words)
# 'stopwords'   --> List of common stop words (the, is, a, an, etc.)
# 'wordnet'     --> Lexical database used for lemmatization
nltk.download("punkt_tab", quiet=True)
nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer


# --- Initialize NLP tools ---
# Stop words = common words that do not carry meaning (e.g., "the", "is")
STOP_WORDS = set(stopwords.words("english"))

# Lemmatizer = reduces words to their dictionary/root form
# Example: "running" --> "run", "better" --> "good"
lemmatizer = WordNetLemmatizer()


def clean_text(text: str) -> str:
    """
    Full NLP preprocessing pipeline for a single text string.

    How it works (step by step):
    -----------------------------
    Input:  "What are Cypheron's BEST AI products??"

    Step 1 -- Lowercase:
             "what are cypheron's best ai products??"

    Step 2 -- Remove punctuation:
             "what are cypherons best ai products"

    Step 3 -- Tokenize (split into words):
             ["what", "are", "cypherons", "best", "ai", "products"]

    Step 4 -- Remove stop words:
             ["cypherons", "best", "ai", "products"]
             (removed "what" and "are" because they are stop words)

    Step 5 -- Lemmatize (get root form):
             ["cypherons", "best", "ai", "product"]
             ("products" to "product")

    Step 6 -- Join back into a single string:
             "cypherons best ai product"

    Parameters:
        text (str): Raw user input text

    Returns:
        str: Cleaned, preprocessed text ready for matching
    """

    # Step 1: Convert everything to lowercase for consistency
    text = text.lower()

    # Step 2: Remove all punctuation and special characters
    # re.sub replaces anything that is NOT a letter, number, or space
    # with an empty string (effectively deleting it)
    text = re.sub(r"[^a-zA-Z0-9\s]", "", text)

    # Step 3: Tokenize -- split the text into individual words (tokens)
    # Example: "hello world" --> ["hello", "world"]
    tokens = word_tokenize(text)

    # Step 4 & 5: Remove stop words AND lemmatize in one loop
    # We keep a word only if it is NOT in the stop words list,
    # then reduce it to its root/base form using the lemmatizer
    cleaned_tokens = [
        lemmatizer.lemmatize(word)   # Step 5: Get root form
        for word in tokens           # Loop through each word
        if word not in STOP_WORDS    # Step 4: Skip stop words
    ]

    # Step 6: Join the cleaned tokens back into a single string
    # The matching engine expects a string, not a list
    return " ".join(cleaned_tokens)
