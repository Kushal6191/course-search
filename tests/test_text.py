from coursesearch.text import s_stem, tokenize


def test_s_stemmer_rules():
    assert s_stem("queries") == "query"
    assert s_stem("databases") == "database"
    assert s_stem("dashboards") == "dashboard"
    assert s_stem("business") == "business"  # -ss is kept
    assert s_stem("campus") == "campus"  # -us is kept
    assert s_stem("aws") == "aws"  # three letters or fewer are kept


def test_tokenizer_keeps_tech_terms_and_drops_stopwords():
    toks = tokenize("Deploy Node.js and CI/CD for the FP&A team, AZ-104 and Security+")
    assert toks == ["deploy", "node.js", "ci/cd", "fp&a", "team", "az-104", "security+"]
