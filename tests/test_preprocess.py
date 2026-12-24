from preprocess import clean_and_tokenize


def test_preprocess_example():
    result = clean_and_tokenize("The quick brown foxes jumped over the course syllabi!")
    assert result == ["quick", "brown", "fox", "jump", "cours", "syllabi"], f"got {result}"
