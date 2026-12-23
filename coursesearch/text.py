"""Tokenizer shared by every retriever, so they all see the same terms.

Lower-case, keep tech tokens whole (node.js, ci/cd, fp&a, az-104,
security+), drop a short stopword list and strip plurals with Harman's
S-stemmer. Using one analyzer for BM25 and TF-IDF keeps the comparison
about the ranking model, not about text cleaning.
"""

import re

TOKEN = re.compile(r"[a-z0-9]+(?:[./&-][a-z0-9]+)*\+?")

STOPWORDS = frozenset(
    """
    a about after an and are as at be before by can do for from get how i if in
    into is it its me my need of on or our so that the their this to up use
    want we what when where which with you your
    """.split()
)


def s_stem(word: str) -> str:
    """Harman (1991) S-stemmer: only removes plural endings."""
    if len(word) <= 3 or not word.isalpha():
        return word
    if word.endswith("ies") and not word.endswith(("eies", "aies")):
        return word[:-3] + "y"
    if word.endswith("es") and not word.endswith(("aes", "ees", "oes")):
        return word[:-1]
    if word.endswith("s") and not word.endswith(("us", "ss")):
        return word[:-1]
    return word


def tokenize(text: str) -> list[str]:
    return [s_stem(t) for t in TOKEN.findall(text.lower()) if t not in STOPWORDS]


def course_text(row) -> str:
    """The text a retriever indexes for one course."""
    return f"{row['title']}. {row['description']}"
