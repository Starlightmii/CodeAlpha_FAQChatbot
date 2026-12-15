"""
FAQ Chatbot core — CodeAlpha Task 2.

NLP pipeline (stdlib only, no NLTK dependency):
  1. Lowercase + punctuation cleaning
  2. Tokenization (regex word tokens)          ~ nltk.word_tokenize
  3. Stopword removal (built-in English list)  ~ nltk.corpus.stopwords
  4. Stemming-lite (suffix stripping)          ~ nltk PorterStemmer (simplified)
  5. TF-IDF vectorisation from scratch         ~ sklearn TfidfVectorizer
  6. Cosine similarity matching                ~ sklearn cosine_similarity

Using only the standard library keeps the project runnable anywhere with
`python3 app.py` — no pip install needed. Each step mirrors the NLTK /
scikit-learn equivalent named above, so swapping them in later is easy.
"""
import json
import math
import os
import re
from collections import Counter

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "am", "be", "been", "being",
    "i", "you", "he", "she", "it", "we", "they", "me", "him", "her", "us", "them",
    "my", "your", "his", "its", "our", "their", "this", "that", "these", "those",
    "what", "which", "who", "whom", "when", "where", "why", "how",
    "do", "does", "did", "done", "can", "could", "should", "would", "will", "shall",
    "have", "has", "had", "having", "in", "on", "at", "to", "for", "of", "with",
    "by", "from", "as", "into", "about", "and", "or", "but", "if", "then", "so",
    "than", "too", "very", "just", "please", "tell", "explain", "give", "me",
}

# Suffix rules for stemming-lite, longest first. Intentionally conservative:
# only strip when the remaining stem is at least 3 characters.
_SUFFIXES = [
    ("ational", "ate"), ("iveness", "ive"), ("fulness", "ful"),
    ("isation", "ize"), ("ization", "ize"), ("ising", "ize"), ("izing", "ize"),
    ("ies", "y"), ("ing", ""), ("edly", ""), ("ed", ""), ("ly", ""),
    ("es", ""), ("s", ""),
]


def stem(word: str) -> str:
    """Very small Porter-style stemmer: strip common English suffixes."""
    if len(word) <= 3:
        return word
    for suffix, replacement in _SUFFIXES:
        if word.endswith(suffix) and len(word) - len(suffix) + len(replacement) >= 3:
            stemmed = word[: -len(suffix)] + replacement
            # Undouble final consonant: "running" -> "runn" -> "run"
            if suffix in ("ing", "ed") and len(stemmed) >= 2 and stemmed[-1] == stemmed[-2]:
                stemmed = stemmed[:-1]
            return stemmed
    return word


def preprocess(text: str) -> list:
    """Clean -> tokenize -> remove stopwords -> stem. Returns token list."""
    text = (text or "").lower()
    # Normalise common multi-word variants so paraphrases still match.
    text = text.replace("stop words", "stopword").replace("stop-words", "stopword")
    text = text.replace("machine-learning", "machine learning")
    tokens = re.findall(r"[a-z0-9]+", text)          # tokenize, drop punctuation
    tokens = [t for t in tokens if t not in STOPWORDS and len(t) > 1]
    return [stem(t) for t in tokens]


class FAQChatbot:
    """TF-IDF + cosine similarity FAQ matcher, implemented from scratch."""

    def __init__(self, faqs, threshold=0.18):
        self.faqs = faqs
        self.threshold = threshold
        self.doc_tokens = [preprocess(f["question"]) for f in faqs]
        self.vocabulary = sorted({t for doc in self.doc_tokens for t in doc})
        self.idf = self._compute_idf()
        self.doc_vectors = [self._tfidf_vector(doc) for doc in self.doc_tokens]

    @classmethod
    def from_file(cls, path=None, threshold=0.18):
        if path is None:
            path = os.path.join(os.path.dirname(__file__), "data", "faqs.json")
        with open(path, encoding="utf-8") as fh:
            return cls(json.load(fh), threshold=threshold)

    def _compute_idf(self):
        n_docs = len(self.doc_tokens)
        doc_freq = Counter()
        for doc in self.doc_tokens:
            doc_freq.update(set(doc))
        # Smoothed IDF, same form as scikit-learn's default.
        return {
            term: math.log((1 + n_docs) / (1 + df)) + 1.0
            for term, df in doc_freq.items()
        }

    def _tfidf_vector(self, tokens):
        counts = Counter(tokens)
        vector = {}
        for term, count in counts.items():
            if term in self.idf:
                tf = 1.0 + math.log(count) if count > 0 else 0.0  # sublinear TF
                vector[term] = tf * self.idf[term]
        norm = math.sqrt(sum(v * v for v in vector.values()))
        if norm > 0:
            vector = {term: v / norm for term, v in vector.items()}
        return vector

    @staticmethod
    def cosine_similarity(vec_a, vec_b):
        """Dot product of L2-normalised sparse vectors = cosine similarity."""
        if not vec_a or not vec_b:
            return 0.0
        smaller, larger = (vec_a, vec_b) if len(vec_a) <= len(vec_b) else (vec_b, vec_a)
        return sum(value * larger.get(term, 0.0) for term, value in smaller.items())

    def topics(self):
        return sorted({f.get("category", "General") for f in self.faqs})

    def ask(self, question: str) -> dict:
        query_vector = self._tfidf_vector(preprocess(question))
        best_index, best_score = -1, 0.0
        for i, doc_vector in enumerate(self.doc_vectors):
            score = self.cosine_similarity(query_vector, doc_vector)
            if score > best_score:
                best_index, best_score = i, score

        if best_index == -1 or best_score < self.threshold:
            topics = ", ".join(self.topics())
            return {
                "answer": (
                    "Sorry, I don't have a confident answer for that yet. "
                    f"I can help with: {topics}. "
                    "Try rephrasing, or tap one of the suggested questions."
                ),
                "matched_question": None,
                "confidence": round(best_score, 4),
                "category": None,
                "fallback": True,
                "suggested_topics": self.topics(),
            }

        faq = self.faqs[best_index]
        return {
            "answer": faq["answer"],
            "matched_question": faq["question"],
            "confidence": round(best_score, 4),
            "category": faq.get("category"),
            "fallback": False,
            "suggested_topics": self.topics(),
        }
