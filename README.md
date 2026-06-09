# Cypheron Technologies -- FAQ Chatbot

> **CodeAlpha Internship Project** -- An intelligent FAQ chatbot built with Python, NLP, and Machine Learning that can learn new answers in real-time.

![Python](https://img.shields.io/badge/Python-3.9+-blue?style=for-the-badge&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.35+-red?style=for-the-badge&logo=streamlit&logoColor=white)
![NLTK](https://img.shields.io/badge/NLTK-NLP-green?style=for-the-badge)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange?style=for-the-badge&logo=scikit-learn&logoColor=white)

---

## Features

| Feature | Description |
|---|---|
| **Natural Language Understanding** | Preprocesses user input using tokenization, stop word removal, and lemmatization (NLTK) |
| **Smart Matching** | Uses TF-IDF vectorization + Cosine Similarity for accurate intent matching |
| **Self-Learning** | Dynamically learns new Q&A pairs from users and saves them persistently |
| **Modern Chat UI** | Polished Streamlit interface with confidence badges, sidebar stats, and quick-question buttons |
| **Confidence Scores** | Shows transparency with color-coded confidence badges on each response |
| **Persistent Memory** | Learned answers are saved to `knowledge_base.json` and survive restarts |

---

## Project Structure

```
chatbot_project/
    app.py                  # Main Streamlit application (UI + chat logic)
    nlp_utils.py            # NLP preprocessing (tokenization, cleaning, lemmatization)
    matching_engine.py      # TF-IDF + Cosine Similarity matching engine
    knowledge_base.json     # FAQ dataset (auto-updated when bot learns)
    requirements.txt        # Python dependencies
    README.md               # Project documentation (this file)
```

---

## Getting Started

### Prerequisites
- Python 3.9 or higher installed on your system
- pip (Python package manager)

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/YOUR_USERNAME/CodeAlpha_ChatbotProject.git
   cd CodeAlpha_ChatbotProject/chatbot_project
   ```

2. **Create a virtual environment** (recommended)
   ```bash
   python -m venv venv
   # Windows
   venv\Scripts\activate
   # macOS/Linux
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Run the chatbot**
   ```bash
   streamlit run app.py
   ```

5. **Open your browser** -- Streamlit will automatically open `http://localhost:8501`

---

## How It Works

### 1. NLP Preprocessing (`nlp_utils.py`)
Every user question goes through a cleaning pipeline:
```
"What are Cypheron's BEST products??"
        | lowercase
"what are cypheron's best products??"
        | remove punctuation
"what are cypherons best products"
        | tokenize
["what", "are", "cypherons", "best", "products"]
        | remove stop words
["cypherons", "best", "products"]
        | lemmatize
["cypherons", "best", "product"]
        | join
"cypherons best product"
```

### 2. Intent Matching (`matching_engine.py`)
- **TF-IDF** converts cleaned text into numerical vectors based on word importance
- **Cosine Similarity** measures the "angle" between the user's vector and each FAQ vector
- The FAQ with the **highest similarity score** is returned as the answer
- If the score is below the **threshold (15%)**, the bot admits it does not know

### 3. Self-Learning Loop (`app.py`)
```
User asks unknown question -> Bot apologizes -> Asks user for the answer
-> User types the answer -> Bot saves new Q&A to JSON -> Rebuilds TF-IDF index
-> Next time, the bot can answer that question
```

---

## Tech Stack

| Technology | Purpose |
|---|---|
| **Python 3.9+** | Core programming language |
| **Streamlit** | Web UI framework for the chat interface |
| **NLTK** | Natural Language Processing (tokenization, lemmatization, stop words) |
| **scikit-learn** | TF-IDF vectorization and Cosine Similarity computation |

---

## License

This project is open source and available under the [MIT License](LICENSE).

---

## Author

**Your Name** -- CodeAlpha AI Internship  
Email: your.email@example.com  
[LinkedIn](https://linkedin.com/in/your-profile) | [GitHub](https://github.com/your-username)

---

<p align="center">
  Built for the CodeAlpha Internship Program
</p>
