"""How often topic memory finds a stored fact: 30 questions over invented facts about a fictional person.

Needs a downloaded embedding model, so it runs only when one is named::

    AIMU_RECALL_MODEL=hf:BAAI/bge-base-en-v1.5 pytest tests/test_topic_recall.py -v -s
"""

import os
import time

import pytest

import aimu
from aimu.memory import DocumentStore
from aimu.tools.builtin import make_topic_memory_tools

FACTS = {
    "family": (
        "Tobias is married to Ingrid, a marine biologist.",
        "Tobias has a daughter, Maren, born in 2017.",
        "Tobias's brother Anselm runs a bakery in Ghent.",
        "Tobias's mother moved into a care home in Leuven in 2024.",
        "The family dog is a whippet called Pickle.",
    ),
    "food": (
        "Tobias is allergic to walnuts and carries an adrenaline pen.",
        "Tobias dislikes coriander in anything.",
        "Tobias takes his coffee as a flat white with oat milk.",
        "Tobias's favorite restaurant is a Georgian place called Suliko.",
        "Tobias bakes a rye sourdough loaf every Sunday.",
    ),
    "travel": (
        "Tobias prefers night trains to flying within Europe.",
        "Tobias always asks for an aisle seat on a plane.",
        "Tobias's passport expires in March 2029.",
        "Tobias holds a gold loyalty card with the hotel chain Norrland.",
        "Tobias wants to walk the Kungsleden trail in northern Sweden.",
    ),
    "work": (
        "Tobias is a bridge engineer at Calder and Voss.",
        "Tobias's manager is Priyanka Raman.",
        "Tobias keeps Friday afternoons free of meetings.",
        "Tobias is leading the inspection of the Harrow viaduct.",
        "Tobias writes calculation scripts in Julia.",
        "Tobias's staff badge has to be renewed each September.",
    ),
    "health": (
        "Tobias had surgery on his left knee in 2021.",
        "Tobias takes a vitamin D supplement in winter.",
        "Tobias's dentist is Dr. Okafor on Mill Lane.",
        "Tobias gets migraines after too little sleep.",
        "Tobias swims at the lido on Tuesday and Thursday mornings.",
    ),
    "home": (
        "Tobias heats the house with an air-source heat pump.",
        "The spare key is with Mrs. Lindqvist at number 14.",
        "Tobias's wifi router is a Fennel AX3 in the hall cupboard.",
        "The recycling is collected on alternate Wednesdays.",
        "Tobias repainted the kitchen in a color called Sea Glass.",
    ),
    "hobbies": (
        "Tobias plays the cello in an amateur quartet.",
        "Tobias restores mechanical watches in the attic.",
        "Tobias is reading the novels of Halldor Laxness in order.",
        "Tobias supports the football club Union Saint-Gilloise.",
        "Tobias photographs lichens with a macro lens.",
    ),
    "money": (
        "Tobias banks with the Tern Cooperative.",
        "Tobias pays 180 euros a month into Maren's savings account.",
        "Tobias's car insurance renews on 9 June.",
        "Tobias gives to a lifeboat charity every December.",
        "Tobias plans to retire at 62.",
    ),
}

QUESTIONS = (
    ("What does his wife do for a living?", "marine biologist"),
    ("How old is his daughter?", "born in 2017"),
    ("Is there anything he must not eat?", "walnuts"),
    ("How does he like his coffee?", "oat milk"),
    ("Would he rather fly or take the train?", "night trains"),
    ("Which seat should I book for him on a flight?", "aisle seat"),
    ("Who does he report to at the office?", "Priyanka Raman"),
    ("When should I avoid scheduling calls for him?", "Friday afternoons"),
    ("Which programming language does he use?", "Julia"),
    ("Has he ever had an operation?", "left knee"),
    ("What sets off his headaches?", "too little sleep"),
    ("Who can let him in if he is locked out?", "Mrs. Lindqvist"),
    ("What musical instrument does he play?", "cello"),
    ("At what age does he want to stop working?", "retire at 62"),
    ("What exercise does he do during the week?", "swims at the lido"),
    ("brother bakery", "Anselm"),
    ("pet dog name", "Pickle"),
    ("coriander", "coriander"),
    ("favorite restaurant", "Suliko"),
    ("passport expiry", "March 2029"),
    ("hotel loyalty", "Norrland"),
    ("current project viaduct", "Harrow"),
    ("dentist", "Okafor"),
    ("heating system", "heat pump"),
    ("wifi router model", "Fennel AX3"),
    ("recycling day", "alternate Wednesdays"),
    ("kitchen paint color", "Sea Glass"),
    ("football team", "Union Saint-Gilloise"),
    ("car insurance renewal date", "9 June"),
    ("charity donation", "lifeboat"),
)

REQUIRED = 25


def test_each_question_has_one_answer():
    facts = [fact for group in FACTS.values() for fact in group]
    assert len(facts) >= 40 and len(FACTS) == 8 and len(QUESTIONS) == 30
    for question, answer in QUESTIONS:
        assert sum(answer in fact for fact in facts) == 1, question


@pytest.mark.skipif(not os.environ.get("AIMU_RECALL_MODEL"), reason="set AIMU_RECALL_MODEL to an embedding model")
def test_search_topics_finds_the_answers(tmp_path):
    store = DocumentStore(
        persist_path=str(tmp_path / "topics"),
        index_path=str(tmp_path / "index"),
        embedding_client=aimu.embedding_client(os.environ["AIMU_RECALL_MODEL"]),
        extensions=[".md"],
    )
    remember, search_topics, *_ = make_topic_memory_tools(store)
    for topic, facts in FACTS.items():
        for fact in facts:
            assert remember(topic, fact).startswith("Remembered")

    deadline = time.monotonic() + 120
    while not store.index_status().complete:
        assert time.monotonic() < deadline, store.index_status()
        time.sleep(0.2)

    missed = [question for question, answer in QUESTIONS if answer not in search_topics(question, 5)]
    print(f"\nfound {len(QUESTIONS) - len(missed)} of {len(QUESTIONS)}; missed: {missed}")
    assert len(QUESTIONS) - len(missed) >= REQUIRED, missed
