from support_agent.retriever import tokenize


def test_single_letters_from_possessives_are_not_tokens():
    assert "s" not in tokenize("What is the CEO's favourite colour?")
