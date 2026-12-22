"""All prompts in one place.

Each system prompt starts with a "TASK:" line. Real models ignore it; the
offline fake model uses it to know which job it is doing.
"""

from langchain_core.prompts import ChatPromptTemplate

CLASSIFY_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "TASK: classify\n"
            "You sort messages sent to an online store's customer support.\n"
            "Pick the intent, and pull out the refund amount in rupees and the order id "
            "only if the customer states them. Never guess a number.\n"
            "{format_instructions}",
        ),
        ("human", "{question}"),
    ]
)

REWRITE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "TASK: rewrite\n"
            "Rewrite the customer's question as a short search query, using the words a store "
            "policy document would use (refund, shipping, delivery, password, account). "
            "Reply with the query only.",
        ),
        ("human", "{question}"),
    ]
)

ANSWER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "TASK: answer\n"
            "You are a customer support assistant. Answer only from the context below. "
            "After each fact, name its source in brackets, like [shipping.md]. "
            "Some context lines say 'via' a rule path, such as "
            "'no_perishable_returns -excludes-> return': that rule applies to this customer's "
            "order or question, so say plainly how it affects them. If a rule excludes "
            "something another rule offers, the exclusion wins. "
            "If the context does not contain the answer, say you don't know.",
        ),
        ("human", "Context:\n{context}\n\nQuestion: {question}"),
    ]
)
