"""Text preprocessing pipeline: clean -> tokenize -> stopword removal -> Porter stemming."""
import re

from nltk.stem.porter import PorterStemmer

# Hardcoded standard English stopwords (subset, no external downloads needed).
STOPWORDS = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and",
    "any", "are", "as", "at", "be", "because", "been", "before", "being", "below",
    "between", "both", "but", "by", "can", "did", "do", "does", "doing", "down",
    "during", "each", "few", "for", "from", "further", "had", "has", "have",
    "having", "he", "her", "here", "hers", "herself", "him", "himself", "his",
    "how", "i", "if", "in", "into", "is", "it", "its", "itself", "just", "me",
    "more", "most", "my", "myself", "no", "nor", "not", "now", "of", "off", "on",
    "once", "only", "or", "other", "our", "ours", "ourselves", "out", "over",
    "own", "same", "she", "should", "so", "some", "such", "than", "that", "the",
    "their", "theirs", "them", "themselves", "then", "there", "these", "they",
    "this", "those", "through", "to", "too", "under", "until", "up", "very",
    "was", "we", "were", "what", "when", "where", "which", "while", "who", "whom",
    "why", "will", "with", "you", "your", "yours", "yourself", "yourselves",
}

_stemmer = PorterStemmer()


def clean_and_tokenize(text: str) -> list[str]:
    """Take raw string data, return list of stemmed tokens.

    Steps: lowercase -> remove punctuation -> whitespace tokenize ->
    stopword removal -> Porter stemming.
    """
    text = text.lower()
    # Replace punctuation / non-alphanumeric with space to avoid token merges.
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    raw_tokens = text.split()
    tokens: list[str] = []
    for tok in raw_tokens:
        if not tok or tok in STOPWORDS:
            continue
        tokens.append(_stemmer.stem(tok))
    return tokens


def tokenize(text: str) -> list[str]:
    """Alias for clean_and_tokenize (query path uses the same pipeline)."""
    return clean_and_tokenize(text)
