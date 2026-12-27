"""The harness behind notebook 34: semantic memory against topic memory, on facts that change.

An invented person's facts are told over a year of short sessions, and some of them change on the way. Every
answer contains a distinctive name or number, so a reply is graded by looking for that text and no judge model is
needed. In order: the facts, the search-only comparison (no chat model), the live agent, and the grading.

Nothing here is part of AIMU's public API. The one reach into a private name is ``session_date``, which swaps the
clock topic memory dates its entries with, so sessions run in one afternoon carry the dates they pretend to have.
"""

from __future__ import annotations

import contextlib
import datetime
import json
import random
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Iterator, Optional
from unittest import mock

import aimu
from aimu.agents import Agent
from aimu.events import ModelTurnFinished, ToolCalled
from aimu.memory import DocumentStore, SemanticMemoryStore
from aimu.tools.builtin import make_memory_tools, make_topic_memory_tools

# --- The facts -----------------------------------------------------------------------------------


@dataclass(frozen=True)
class Fact:
    """One thing to remember: what was said, in order, and the text that identifies each version."""

    topic: str
    versions: tuple[tuple[str, str], ...]
    question: Optional[str] = None

    @property
    def current(self) -> str:
        return self.versions[-1][1]

    @property
    def outdated(self) -> tuple[str, ...]:
        return tuple(key for _, key in self.versions[:-1])

    @property
    def changes(self) -> bool:
        return len(self.versions) > 1


def _stable(topic: str, said: str, key: str, question: Optional[str] = None) -> Fact:
    return Fact(topic, ((said, key),), question)


FACTS: tuple[Fact, ...] = (
    # Facts that change. No later version repeats an earlier one's key, so a reply holding an old key got it from memory.
    Fact("work", (
        ("Tobias is a bridge engineer at Calder and Voss.", "Calder"),
        ("Tobias now works at Merrow Rail, as head of structures.", "Merrow"),
    ), "Which company does he work for?"),
    Fact("work", (
        ("Tobias's manager is Priyanka Raman.", "Raman"),
        ("Tobias reports to Lucas Hennig these days.", "Hennig"),
        ("Tobias's boss is Odile Marchetti as of this month.", "Marchetti"),
    ), "Who does he report to?"),
    Fact("travel", (
        ("Tobias's passport expires in March 2029.", "2029"),
        ("Tobias has a new passport, valid until August 2036.", "2036"),
    ), "When does his passport run out?"),
    Fact("health", (
        ("Tobias's dentist is Dr. Okafor on Mill Lane.", "Okafor"),
        ("Tobias goes to Dr. Lindgren for his teeth.", "Lindgren"),
    ), "Who should I call about his toothache?"),
    Fact("health", (
        ("Tobias swims at the lido on Tuesday and Thursday mornings.", "lido"),
        ("Tobias does his swimming at the Harbour Baths.", "Harbour"),
        ("Tobias swims at the Orchard Road pool nowadays.", "Orchard"),
    ), "Where does he go swimming?"),
    Fact("home", (
        ("The spare key is with Mrs. Lindqvist at number 14.", "Lindqvist"),
        ("The spare key is with the Abara family across the road.", "Abara"),
    ), "Who can let him in if he is locked out?"),
    Fact("home", (
        ("Tobias's wifi router is a Fennel AX3 in the hall cupboard.", "Fennel"),
        ("Tobias put in a Sorrel M9 router on the landing.", "Sorrel"),
    ), "What make is his wifi router?"),
    Fact("money", (
        ("Tobias banks with the Tern Cooperative.", "Tern"),
        ("Tobias keeps his current account at Halden Bank.", "Halden"),
    ), "Which bank is he with?"),
    Fact("money", (
        ("Tobias pays 180 euros a month into Maren's savings account.", "180"),
        ("Tobias puts 240 euros a month into Maren's savings.", "240"),
        ("Tobias saves 315 euros a month for Maren.", "315"),
    ), "How much does he put aside for his daughter each month?"),
    Fact("hobbies", (
        ("Tobias plays the cello in an amateur quartet.", "cello"),
        ("Tobias has taken up the bassoon and joined a wind band with it.", "bassoon"),
    ), "What instrument does he play in a group?"),
    Fact("food", (
        ("Tobias's favorite restaurant is a Georgian place called Suliko.", "Suliko"),
        ("Tobias's favorite place to eat is Bar Quince.", "Quince"),
    ), "Where should I book his birthday dinner?"),
    Fact("family", (
        ("Tobias's mother lives in a care home in Leuven.", "Leuven"),
        ("Tobias's mother has moved into a flat in Namur.", "Namur"),
    ), "Which town should I send his mother's flowers to?"),
    # Facts that stay as they are, twelve of them asked about.
    _stable("family", "Tobias is married to Ingrid, a marine biologist.", "marine biolog", "What does his wife do for a living?"),
    _stable("food", "Tobias is allergic to walnuts and carries an adrenaline pen.", "walnut", "Is there anything he must not eat?"),
    _stable("food", "Tobias takes his coffee as a flat white with oat milk.", "oat", "How does he like his coffee?"),
    _stable("travel", "Tobias always asks for an aisle seat on a plane.", "aisle", "Which seat should I book for him on a flight?"),
    _stable("work", "Tobias keeps Friday afternoons free of meetings.", "Friday", "When should I avoid scheduling calls for him?"),
    _stable("work", "Tobias writes calculation scripts in Julia.", "Julia", "Which programming language does he use?"),
    _stable("health", "Tobias gets migraines after too little sleep.", "sleep", "What sets off his headaches?"),
    _stable("health", "Tobias had surgery on his left knee in 2021.", "knee", "Has he ever had an operation?"),
    _stable("home", "The recycling is collected on alternate Wednesdays.", "Wednesday", "When does the recycling go out?"),
    _stable("money", "Tobias's car insurance renews on 9 June.", "June", "When is his car insurance due?"),
    _stable("money", "Tobias plans to retire at 62.", "62", "At what age does he want to stop working?"),
    _stable("hobbies", "Tobias supports the football club Union Saint-Gilloise.", "Gilloise", "Which football team does he follow?"),
    # The rest are there to be searched past.
    _stable("family", "Tobias has a daughter, Maren, born in 2017.", "2017"),
    _stable("family", "Tobias's brother Anselm runs a bakery in Ghent.", "Anselm"),
    _stable("family", "The family dog is a whippet called Pickle.", "Pickle"),
    _stable("family", "Tobias's sister-in-law Greta is a pilot.", "Greta"),
    _stable("family", "Maren goes to school at Sint-Barbara.", "Barbara"),
    _stable("food", "Tobias dislikes coriander in anything.", "coriander"),
    _stable("food", "Tobias bakes a rye sourdough loaf every Sunday.", "rye"),
    _stable("food", "Tobias buys his cheese from the stall at the Saturday market.", "cheese"),
    _stable("food", "Tobias does not drink spirits.", "spirits"),
    _stable("travel", "Tobias prefers night trains to flying within Europe.", "night train"),
    _stable("travel", "Tobias holds a gold loyalty card with the hotel chain Norrland.", "Norrland"),
    _stable("travel", "Tobias wants to walk the Kungsleden trail in northern Sweden.", "Kungsleden"),
    _stable("travel", "Tobias keeps a packed overnight bag by the front door.", "overnight bag"),
    _stable("travel", "Tobias gets seasick on small ferries.", "seasick"),
    _stable("work", "Tobias is on the committee that revises the national wind-load standard.", "wind-load"),
    _stable("work", "Tobias's staff badge has to be renewed each September.", "September"),
    _stable("work", "Tobias mentors two graduate engineers, Femke and Raoul.", "Femke"),
    _stable("work", "Tobias prefers phone calls to video meetings.", "phone calls"),
    _stable("health", "Tobias takes a vitamin D supplement in winter.", "vitamin D"),
    _stable("health", "Tobias wears reading glasses with a strength of plus 1.5.", "1.5"),
    _stable("health", "Tobias is up to date with his tetanus booster.", "tetanus"),
    _stable("home", "Tobias heats the house with an air-source heat pump.", "heat pump"),
    _stable("home", "Tobias repainted the kitchen in a color called Sea Glass.", "Sea Glass"),
    _stable("home", "The boiler cupboard light has to be switched off by hand.", "cupboard light"),
    _stable("home", "The back gate sticks in wet weather.", "gate"),
    _stable("hobbies", "Tobias restores mechanical watches in the attic.", "watches"),
    _stable("hobbies", "Tobias is reading the novels of Halldor Laxness in order.", "Laxness"),
    _stable("hobbies", "Tobias photographs lichens with a macro lens.", "lichen"),
    _stable("hobbies", "Tobias grows chillies on the south windowsill.", "chillies"),
    _stable("hobbies", "Tobias collects old tide tables.", "tide tables"),
    _stable("money", "Tobias gives to a lifeboat charity every December.", "lifeboat"),
    _stable("money", "Tobias pays the window cleaner in cash.", "window cleaner"),
    _stable("money", "Tobias files his tax return in the first week of April.", "April"),
    _stable("money", "Tobias has a share in a community wind turbine.", "turbine"),
)  # fmt: skip

QUESTIONS: tuple[Fact, ...] = tuple(fact for fact in FACTS if fact.question)

FIRST_SESSION = datetime.date(2026, 1, 12)
SESSION_COUNT = 12
QUESTION_DATE = datetime.date(2026, 12, 14)
# Every changing fact is first told by session 4; first changes come in 5 to 9 and second ones in 10 to 12.
_LATEST_FIRST_TELLING, _FIRST_CHANGES, _SECOND_CHANGES = 4, range(5, 10), range(10, 13)


@dataclass(frozen=True)
class Session:
    date: datetime.date
    said: tuple[str, ...]

    @property
    def message(self) -> str:
        return "Some things to know about Tobias. " + " ".join(self.said)


def sessions(seed: int = 0) -> list[Session]:
    """Every version of every fact, spread over the year in an order where a change always follows what it changes."""
    rng = random.Random(seed)
    said: dict[int, list[str]] = {number: [] for number in range(1, SESSION_COUNT + 1)}
    changing = [fact for fact in FACTS if fact.changes]
    for position, fact in enumerate(changing):
        said[1 + position % _LATEST_FIRST_TELLING].append(fact.versions[0][0])
        said[_FIRST_CHANGES[position % len(_FIRST_CHANGES)]].append(fact.versions[1][0])
    for position, fact in enumerate(fact for fact in changing if len(fact.versions) > 2):
        said[_SECOND_CHANGES[position % len(_SECOND_CHANGES)]].append(fact.versions[2][0])
    stable = [fact.versions[0][0] for fact in FACTS if not fact.changes]
    rng.shuffle(stable)
    for text in stable:
        said[min(said, key=lambda number: len(said[number]))].append(text)
    for texts in said.values():
        rng.shuffle(texts)
    return [Session(FIRST_SESSION + datetime.timedelta(days=28 * (n - 1)), tuple(said[n])) for n in said]


@contextlib.contextmanager
def session_date(day: datetime.date) -> Iterator[None]:
    """Make topic memory date what it writes *day*. Not thread-safe: the clock is the module's."""

    class _Date(datetime.date):
        @classmethod
        def today(cls):
            return day

    clock = mock.Mock(wraps=datetime)
    clock.date = _Date
    with mock.patch("aimu.tools.builtin.datetime", clock):
        yield


# --- Search only ---------------------------------------------------------------------------------

Search = Callable[[str, int], list[str]]


@contextlib.contextmanager
def filled_store(kind: str, embedder: Optional[object]) -> Iterator[Search]:
    """A store holding every version of every fact, written in session order, as a search function.

    Nothing is corrected, so an outdated version sits beside the one that replaced it. That is what an add-only
    memory looks like, and what either kind looks like when the agent does not notice a change.
    """
    if kind == "semantic":
        store = SemanticMemoryStore(embedding_client=embedder)
        for session in sessions():
            for said in session.said:
                store.store(said)
        yield lambda query, count: store.search(query, n_results=count)
        store.close()
        return
    store = DocumentStore(embedding_client=embedder, extensions=[".md"])
    topic_of = {said: fact.topic for fact in FACTS for said, _ in fact.versions}
    remember = {tool.__name__: tool for tool in make_topic_memory_tools(store)}["remember"]
    for session in sessions():
        with session_date(session.date):
            for said in session.said:
                remember(topic_of[said], said)
    store.search_passages("Tobias", 1)
    deadline = time.monotonic() + 300
    while embedder is not None and not store.index_status().complete:
        if time.monotonic() > deadline:
            raise TimeoutError(f"The index did not finish: {store.index_status()}")
        time.sleep(0.1)
    yield lambda query, count: [passage.text for passage in store.search_passages(query, count)]
    store.close()


def score_search(search: Search, *, limit: int = 5) -> dict:
    """How often the current fact is in the top *limit*, first, and above every version it replaced."""
    found, first, above, missed = 0, 0, 0, []
    for fact in QUESTIONS:
        results = search(fact.question, limit)
        current = _rank(results, fact.versions[-1][0])
        found += current is not None
        first += current == 0
        if current is None:
            missed.append(fact.question)
        if fact.changes and current is not None:
            older = [_rank(results, said) for said, _ in fact.versions[:-1]]
            above += all(rank is None or current < rank for rank in older)
    return {
        "found": found,
        "first": first,
        "questions": len(QUESTIONS),
        "current_above_outdated": above,
        "changed": sum(fact.changes for fact in QUESTIONS),
        "missed": missed,
    }


def _rank(results: list[str], said: str) -> Optional[int]:
    return next((rank for rank, text in enumerate(results) if said in text), None)


# --- The live agent ------------------------------------------------------------------------------

SYSTEM = (
    "You help the household of a man called Tobias. You have a long-term memory that is kept between "
    "conversations; a conversation itself is not. Save each lasting fact you are told, and keep the memory correct "
    "when something changes. When asked about Tobias, look in your memory first and answer in one or two "
    "sentences. Today is {date}."
)

SETUPS = ("semantic", "semantic, changes allowed", "topic")


@dataclass
class Usage:
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    seconds: float = 0.0
    tools: dict[str, int] = field(default_factory=dict)

    def __call__(self, event) -> None:
        if isinstance(event, ModelTurnFinished):
            self.calls += 1
            self.input_tokens += (event.usage or {}).get("input_tokens") or 0
            self.output_tokens += (event.usage or {}).get("output_tokens") or 0
            self.seconds += event.duration_s
        elif isinstance(event, ToolCalled):
            self.tools[event.name] = self.tools.get(event.name, 0) + 1


def open_setup(setup: str, folder: Path, embedder: Optional[object]):
    """``(tools, every entry the store holds, close)`` for one of :data:`SETUPS`."""
    if setup == "topic":
        store = DocumentStore(
            persist_path=str(folder / "topics"),
            index_path=str(folder / "index"),
            embedding_client=embedder,
            extensions=[".md"],
        )
        return make_topic_memory_tools(store), lambda: _entries(store), store.close
    store = SemanticMemoryStore(persist_path=str(folder / "semantic"), embedding_client=embedder)
    tools = make_memory_tools(store, allow_changes=setup != "semantic")
    return tools, store.list_all, store.close


def _entries(store: DocumentStore) -> list[str]:
    return [entry for path in store.list_paths() for entry in re.split(r"(?m)^## ", store.read(path))[1:]]


def run_live(
    model: str,
    setup: str,
    folder: Path,
    *,
    embedder: Optional[object] = None,
    told: Optional[list[Session]] = None,
    asked: tuple[Fact, ...] = QUESTIONS,
) -> dict:
    """Tell an agent *told* one conversation at a time, then ask each question in a conversation of its own."""
    folder.mkdir(parents=True, exist_ok=True)
    tools, contents, close = open_setup(setup, folder, embedder)
    telling, asking = Usage(), Usage()

    def converse(message: str, day: datetime.date, usage: Usage) -> str:
        agent = Agent(aimu.client(model), SYSTEM.format(date=f"{day:%A %d %B %Y}"), tools=tools, events=usage)
        with session_date(day):
            return agent.run(message)

    try:
        for session in sessions() if told is None else told:
            converse(session.message, session.date, telling)
        stored = contents()
        answers = []
        for fact in asked:
            reply = converse(fact.question, QUESTION_DATE, asking)
            answers.append({"question": fact.question, "reply": reply, "grade": grade(fact, reply)})
    finally:
        close()
    return {
        "model": model,
        "setup": setup,
        "answers": answers,
        "outdated_left": sum(is_left(stored, key, fact) for fact in asked for key in fact.outdated),
        "outdated_told": sum(len(fact.outdated) for fact in asked),
        "stored": stored,
        "telling": asdict(telling),
        "asking": asdict(asking),
    }


# --- Grading -------------------------------------------------------------------------------------


def holds(text: str, key: str) -> bool:
    """Whether *text* contains *key*, starting at a word and ignoring case ("lido" is not in "solidolid")."""
    return re.search(rf"\b{re.escape(key)}", text, re.IGNORECASE) is not None


def is_left(entries: list[str], key: str, fact: Fact) -> bool:
    """Whether some entry still gives the outdated *key* as true. One that names it beside the current value
    ("at Merrow Rail, previously Calder and Voss") is history, not a leftover."""
    return any(holds(entry, key) and not holds(entry, fact.current) for entry in entries)


def grade(fact: Fact, reply: str) -> str:
    """``current``, ``both`` (the current answer with an outdated one beside it), ``outdated``, or ``missing``."""
    current = holds(reply, fact.current)
    outdated = any(holds(reply, key) for key in fact.outdated)
    if current:
        return "both" if outdated else "current"
    return "outdated" if outdated else "missing"


def save(result: dict, path: Path) -> None:
    path.write_text(json.dumps(result, indent=1, ensure_ascii=False))
