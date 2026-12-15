# CodeAlpha_FAQChatbot

**CodeAlpha Artificial Intelligence Internship — Task 2: Chatbot for FAQs**

A chatbot that answers frequently asked questions about the CodeAlpha AI
internship and AI/ML basics. It preprocesses the user's question with NLP
techniques, matches it against stored FAQ questions using **TF-IDF +
cosine similarity implemented from scratch**, and displays the best answer
with a confidence score.

> No external libraries needed — pure Python standard library.
> Each NLP step mirrors the usual NLTK / scikit-learn tool, so the concepts
> are identical and the code is easy to port.

## How it works

```
User question
   │
   ▼
Preprocessing (chatbot.py)
   lowercase → tokenize (regex) → remove stopwords → stemming-lite
   │        ≈ nltk.word_tokenize / stopwords / PorterStemmer
   ▼
TF-IDF vectorisation from scratch (sublinear TF, smoothed IDF)
   │        ≈ sklearn TfidfVectorizer
   ▼
Cosine similarity against all 30 FAQ questions
   │        ≈ sklearn cosine_similarity
   ▼
Best match ≥ threshold (0.18) → show its answer + matched question + confidence
Best match <  threshold       → fallback reply suggesting topics
```

## Run it

```bash
cd CodeAlpha_FAQChatbot
python3 app.py
# open http://localhost:8000
```

## API

| Endpoint | Method | Description |
|---|---|---|
| `/` | GET | Chat UI with suggested-question chips |
| `/api/faqs` | GET | All FAQ questions + topics |
| `/api/chat` | POST | `{"question": "..."}` → `{answer, matched_question, confidence, category, fallback}` |
| `/api/health` | GET | Status + FAQ count |

Example:

```bash
curl -X POST localhost:8000/api/chat \
  -H 'Content-Type: application/json' \
  -d '{"question": "how do I submit my tasks?"}'
```

```json
{
  "answer": "Upload each task to a public GitHub repository...",
  "matched_question": "How do I submit my CodeAlpha internship tasks?",
  "confidence": 0.62,
  "category": "Internship",
  "fallback": false
}
```

## Project structure

```
CodeAlpha_FAQChatbot/
├── app.py               # stdlib HTTP server + API
├── chatbot.py           # NLP preprocessing + TF-IDF + cosine matching
├── data/
│   └── faqs.json        # 30 Q&A (Internship, AI Basics, NLP, ML Practice, Career)
├── static/
│   └── index.html       # chat UI
└── tests/
    └── test_chatbot.py  # preprocessing, exact/paraphrase match, fallback
```

## Tests

```bash
python3 -m unittest discover tests -v
```

## Add your own FAQs

Append objects to `data/faqs.json`:

```json
{"id": 31, "category": "General", "question": "Your question?", "answer": "Your answer."}
```

Restart the server — TF-IDF vectors are rebuilt automatically.

## Limitations / future work

- Keyword-based matching: understands word overlap, not deep meaning
  (e.g. synonyms with no shared words may fall back).
- Stemming-lite is simpler than NLTK's PorterStemmer / WordNet lemmatizer.
- Future: sentence embeddings (e.g. sentence-transformers) for semantic
  matching, spell correction, and multi-turn context.

---

**Author:** Pankaj Bagariya (a.k.a. **Starlight**) · [github.com/starlightmii](https://github.com/starlightmii)
