"""Tests for the FAQ chatbot. Run: python3 -m pytest tests/  (or unittest)."""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from chatbot import FAQChatbot, preprocess, stem


class TestPreprocessing(unittest.TestCase):
    def test_tokenize_clean_stopwords(self):
        tokens = preprocess("What is the TF-IDF, please?!")
        self.assertIn("tf", tokens)
        self.assertIn("idf", tokens)
        self.assertNotIn("what", tokens)   # stopword
        self.assertNotIn("the", tokens)    # stopword

    def test_stemming_lite(self):
        self.assertEqual(stem("running"), "run")
        self.assertEqual(stem("models"), "model")
        self.assertEqual(stem("ai"), "ai")  # short words untouched

    def test_empty_input(self):
        self.assertEqual(preprocess(""), [])
        self.assertEqual(preprocess("?!..."), [])


class TestMatching(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bot = FAQChatbot.from_file()

    def test_faq_count(self):
        self.assertGreaterEqual(len(self.bot.faqs), 25)

    def test_exact_match(self):
        result = self.bot.ask("What is TF-IDF?")
        self.assertFalse(result["fallback"])
        self.assertEqual(result["matched_question"], "What is TF-IDF?")
        self.assertGreater(result["confidence"], 0.9)

    def test_paraphrase_match(self):
        result = self.bot.ask("how do i send my internship tasks for submission?")
        self.assertFalse(result["fallback"])
        self.assertIn("submit", result["matched_question"].lower())

    def test_paraphrase_nlp(self):
        result = self.bot.ask("explain stop words removal in text processing")
        self.assertFalse(result["fallback"])
        self.assertIn("stopword", result["matched_question"].lower())

    def test_fallback_for_unknown(self):
        result = self.bot.ask("what is the weather on mars tomorrow")
        self.assertTrue(result["fallback"])
        self.assertIsNone(result["matched_question"])
        self.assertTrue(result["suggested_topics"])

    def test_confidence_range(self):
        result = self.bot.ask("What is machine learning?")
        self.assertGreaterEqual(result["confidence"], 0.0)
        self.assertLessEqual(result["confidence"], 1.0)


if __name__ == "__main__":
    unittest.main()
