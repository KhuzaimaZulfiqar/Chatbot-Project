"""
matching_engine.py -- Intent Matching Engine
=============================================
This module is the "brain" of the chatbot. It uses two key techniques
from Information Retrieval (IR) to find the best answer:

1. TF-IDF (Term Frequency -- Inverse Document Frequency)
2. Cosine Similarity

How TF-IDF Works:
-----------------
TF-IDF converts text into numerical vectors (arrays of numbers).
Each number represents how "important" a word is in a document.

  - TF (Term Frequency) = How often a word appears in ONE document.
    --> More frequent = more important to that document.

  - IDF (Inverse Document Frequency) = How rare a word is across ALL documents.
    --> Rarer words = more meaningful (e.g., "Cypheron" is more informative than "the").

  - TF-IDF Score = TF * IDF
    --> Words that are frequent in one document but rare overall get HIGH scores.

How Cosine Similarity Works:
----------------------------
Once we have TF-IDF vectors for both the user's question and every FAQ
question, we need to measure how "similar" they are.

Cosine Similarity measures the angle between two vectors:
  - cos(angle) = (A . B) / (||A|| * ||B||)

  - Result ranges from 0 to 1:
    --> 1.0 = Identical (vectors point same direction)
    --> 0.0 = Completely different (vectors are perpendicular)

  - We pick the FAQ with the HIGHEST cosine similarity score.
"""

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from nlp_utils import clean_text


class MatchingEngine:
    """
    Matches user input to the most relevant FAQ using TF-IDF + Cosine Similarity.

    Attributes:
        knowledge_base (list): List of FAQ dictionaries from knowledge_base.json
        threshold (float):     Minimum similarity score to accept a match (0.0 - 1.0)
        vectorizer:            Scikit-learn TF-IDF vectorizer (converts text to numbers)
        tfidf_matrix:          Matrix of TF-IDF vectors for all FAQ questions
    """

    def __init__(self, knowledge_base: list, threshold: float = 0.15):
        """
        Initialize the engine with the FAQ knowledge base.

        Parameters:
            knowledge_base (list): FAQ data loaded from JSON
            threshold (float):     Minimum confidence to accept an answer
                                   Default = 0.15 (15% similarity)
        """
        self.knowledge_base = knowledge_base
        self.threshold = threshold

        # These will be set when we build the index
        self.vectorizer = None
        self.tfidf_matrix = None

        # Build the TF-IDF index on initialization
        self._build_index()

    def _build_index(self):
        """
        Build the TF-IDF matrix from all FAQ questions.

        This is like creating a "searchable index" of all questions.
        We preprocess each question and then convert them all into
        TF-IDF vectors so we can quickly compare against user input.

        This method is called:
          - Once at startup
          - Again whenever a new Q&A pair is learned (self-learning)
        """

        # Step 1: Preprocess all FAQ questions using our NLP pipeline
        # Each FAQ's "question" field contains sample phrasings
        cleaned_questions = [
            clean_text(faq["question"])
            for faq in self.knowledge_base
        ]

        # Step 2: Create the TF-IDF vectorizer and transform questions
        # fit_transform() does two things at once:
        #   - fit()      --> Learns the vocabulary from all questions
        #   - transform() --> Converts each question into a TF-IDF vector
        self.vectorizer = TfidfVectorizer()
        self.tfidf_matrix = self.vectorizer.fit_transform(cleaned_questions)

    def find_best_match(self, user_input: str) -> dict:
        """
        Find the FAQ that best matches the user's question.

        Process:
        --------
        1. Preprocess the user's input (same pipeline as FAQ questions)
        2. Convert user input to a TF-IDF vector
        3. Calculate cosine similarity against ALL FAQ vectors
        4. Pick the FAQ with the highest similarity score
        5. If score >= threshold --> return the answer
           If score <  threshold --> return "no match found"

        Parameters:
            user_input (str): The raw question typed by the user

        Returns:
            dict: {
                "matched": True/False,
                "answer": "The bot's response",
                "confidence": 0.85,  (similarity score)
                "tag": "product_nexus"  (which FAQ was matched)
            }
        """

        # Step 1: Clean the user's input with the same NLP pipeline
        cleaned_input = clean_text(user_input)

        # Edge case: if cleaning removes everything, return no match
        if not cleaned_input.strip():
            return {
                "matched": False,
                "answer": None,
                "confidence": 0.0,
                "tag": None,
            }

        # Step 2: Convert user input into a TF-IDF vector
        # transform() (not fit_transform!) uses the EXISTING vocabulary
        # so the vector dimensions match our FAQ matrix
        user_vector = self.vectorizer.transform([cleaned_input])

        # Step 3: Calculate cosine similarity between user input and ALL FAQs
        # Result is a 1xN matrix where N = number of FAQs
        # Each value = similarity score (0.0 to 1.0)
        similarity_scores = cosine_similarity(user_vector, self.tfidf_matrix)

        # Step 4: Find the index of the highest similarity score
        # argmax() returns the position of the maximum value
        best_match_index = similarity_scores.argmax()
        best_score = similarity_scores[0, best_match_index]

        # Step 5: Check if the best score meets our confidence threshold
        if best_score >= self.threshold:
            matched_faq = self.knowledge_base[best_match_index]
            return {
                "matched": True,
                "answer": matched_faq["answer"],
                "confidence": round(float(best_score), 4),
                "tag": matched_faq["tag"],
            }
        else:
            # Score too low -- the bot does not know the answer
            return {
                "matched": False,
                "answer": None,
                "confidence": round(float(best_score), 4),
                "tag": None,
            }

    def rebuild_index(self, updated_knowledge_base: list):
        """
        Rebuild the TF-IDF index after learning a new Q&A pair.

        This is called by the self-learning feature when a user
        teaches the bot a new answer. We update the knowledge base
        and rebuild the index so the new Q&A is searchable.

        Parameters:
            updated_knowledge_base (list): The full updated FAQ list
        """
        self.knowledge_base = updated_knowledge_base
        self._build_index()  # Re-create vectors with new data
