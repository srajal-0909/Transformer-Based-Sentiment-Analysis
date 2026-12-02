from src.preprocessing import clean_text, preprocess_corpus


def test_clean_text_normalizes_urls_mentions_hashtags_and_repeats():
    raw = "Check @JohnDoe's post at https://example.com/a?b=1 #GoodVibes   soooooo good &amp; fast!"
    cleaned = clean_text(raw)
    assert "@user's" in cleaned
    assert "https://example.com" not in cleaned
    assert "http" in cleaned
    assert "#GoodVibes" not in cleaned
    assert "GoodVibes" in cleaned
    assert "sooooo" not in cleaned
    assert "sooo" in cleaned
    assert "&amp;" not in cleaned
    assert "&" in cleaned


def test_clean_text_handles_empty_and_none():
    assert clean_text(None) == ""
    assert clean_text("   ") == ""
    assert preprocess_corpus(["  hi ", None]) == ["hi", ""]
