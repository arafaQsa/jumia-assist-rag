import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rag.retrieval import tokenize


def test_mixed_arabic_english_tokenization():
    tokens = tokenize("إزاي أعمل return للمنتج؟ Order #12345!")
    assert "إزاي" in tokens
    assert "return" in tokens
    assert "order" in tokens
    assert "12345" in tokens
