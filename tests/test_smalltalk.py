"""Tests for rag_pipeline.smalltalk and the small-talk gate of POST /query."""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from chromadb.api.shared_system_client import SharedSystemClient
from fastapi.testclient import TestClient

from rag_pipeline import answering
from rag_pipeline.api import app as api_app
from rag_pipeline.config import PROJECT_ROOT
from rag_pipeline.retrieval import retrieve
from rag_pipeline.smalltalk import (
    COLLISIONS,
    FILLER_WORDS,
    MAX_SMALLTALK_CHARS,
    PHRASES,
    PRIORITY,
    REPLIES,
    classify_smalltalk,
    normalize,
    strip_leading_greeting,
)
from tests.test_api_query import FakeOllama, chat_body, ingest, make_app, replying

GOLDEN = [
    json.loads(line)
    for line in (PROJECT_ROOT / "eval" / "golden_set.jsonl").read_text("utf-8-sig").splitlines()
    if line.strip()
]


@pytest.fixture(autouse=True)
def clear_chroma_system_cache() -> Iterator[None]:
    yield
    SharedSystemClient.clear_system_cache()


# --- pinned constants --------------------------------------------------------------------


def test_phrase_lists_are_pinned() -> None:
    assert PHRASES["greeting"] == (
        "hi", "hii", "hey", "heya", "hiya", "hello", "hallo", "hullo", "helo", "howdy",
        "yo", "sup", "wassup", "whats up", "what's up", "greetings", "good morning",
        "good afternoon", "good evening", "good day", "gm", "morning", "evening",
        "salam", "slm", "aoa", "a.o.a", "assalam o alaikum", "assalamualaikum",
        "assalam alaikum", "asalam o alaikum", "as salam u alaikum", "salam alaikum",
        "walaikum assalam", "wa alaikum assalam", "wsalam", "adaab", "aadab", "namaste",
        "subha bakhair", "subah bakhair", "sham bakhair",
    )
    assert PHRASES["how_are_you"] == (
        "how are you", "how r u", "how are u", "hru", "how's it going", "how is it going",
        "how are things", "how do you do", "how have you been",
        "kya haal hai", "kya hal hai", "kia hal hai", "kaise ho", "kese ho", "kaisay ho",
        "aap kaise hain", "ap kese hain", "kaise hain", "tum kaise ho", "kya chal raha hai",
        "kia scene hai", "sab theek", "sab khairiyat", "khairiyat", "theek ho", "haal chaal",
    )
    assert PHRASES["thanks"] == (
        "thanks", "thank you", "thank u", "thx", "thnx", "ty", "thanks a lot",
        "thank you so much", "many thanks", "much appreciated", "appreciate it", "cheers",
        "shukriya", "shukria", "bohat shukriya", "bahut shukriya", "meharbani", "mehrbani",
        "bohot meharbani", "jazakallah", "jazakallah khair", "jazak allah",
    )
    assert PHRASES["bye"] == (
        "bye", "bye bye", "goodbye", "good bye", "see you", "see ya", "see you later", "cya",
        "take care", "good night", "gn", "talk later",
        "khuda hafiz", "khudahafiz", "allah hafiz", "phir milenge", "phir milte hain",
        "shab bakhair", "chalo bye", "chalta hoon", "chalti hoon",
    )
    assert PHRASES["about"] == (
        "who are you", "what are you", "what can you do", "what do you do", "help",
        "how does this work", "how to use this", "what is this",
        "aap kaun ho", "ap kon ho", "tum kaun ho", "tum kon ho", "kaun ho",
        "aap kya karte ho", "tum kya kar sakte ho", "aap kya kar sakte hain", "madad",
        "help karo", "ye kya hai", "yeh kya hai",
    )
    assert PHRASES["ack"] == (
        "ok", "okay", "k", "alright", "all right", "cool", "nice", "great", "good",
        "got it", "understood", "fine", "awesome", "perfect", "sure", "hmm", "oh", "wow",
        "acha", "achha", "accha", "theek hai", "thik hai", "theek", "thik", "sahi",
        "sahi hai", "bohat acha", "zabardast", "haan", "han", "ji", "jee", "ji haan", "wah",
    )
    assert FILLER_WORDS == (
        "there", "everyone", "all", "guys", "sir", "madam", "bhai", "bro", "yaar", "yar",
        "dost", "friend", "buddy", "ji", "jee", "sahab", "bot", "assistant",
    )
    assert PRIORITY == ("about", "how_are_you", "thanks", "bye", "greeting", "ack")
    assert MAX_SMALLTALK_CHARS == 60


def test_replies_are_pinned() -> None:
    assert dict(REPLIES) == {
        "greeting": "Hello! Ask me anything about your documents — every answer comes "
        "with the page it came from.",
        "how_are_you": "I'm doing well, thanks for asking! What would you like to know from "
        "your documents?",
        "thanks": "You're welcome! Ask another question whenever you like.",
        "bye": "Goodbye! Come back anytime you have a question about your documents.",
        "about": "I'm a document assistant. I answer only from your PDFs and show the page "
        "each answer came from.",
        "ack": "Great! Ask me anything about your documents.",
    }


def test_no_cross_category_collisions() -> None:
    """Reported in docs: none of the phrases normalizes to the same text in two categories."""
    assert COLLISIONS == ()


# --- normalize ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Hellooo!!", "helo"),
        ("  What's   UP? ", "whats up"),
        ("a.o.a", "aoa"),
        ("salam \U0001F44B", "salam"),
        ("salam \U0001F44B️", "salam"),
        ("Shukriyaa", "shukriya"),
        ("Assalam-o-Alaikum", "asalamoalaikum"),
        ("thanks‍!", "thanks"),
        ("Room 100", "rom 100"),  # letters collapse, digits do not
        ("ÉCOLE", "école"),
    ],
)
def test_normalize(raw: str, expected: str) -> None:
    assert normalize(raw) == expected


# --- classify: every phrase --------------------------------------------------------------


def _all_phrases() -> list[tuple[str, str]]:
    return [(phrase, category) for category, phrases in PHRASES.items() for phrase in phrases]


@pytest.mark.parametrize(("phrase", "category"), _all_phrases())
def test_every_phrase_is_its_category(phrase: str, category: str) -> None:
    assert classify_smalltalk(phrase) == category
    assert classify_smalltalk(phrase.upper() + "!") == category


@pytest.mark.parametrize(
    ("text", "category"),
    [
        ("hellooo", "greeting"),
        ("salaaam", "greeting"),
        ("shukriyaa", "thanks"),
        ("Hello!!", "greeting"),
        ("salam \U0001F44B", "greeting"),
        ("hello bhai", "greeting"),
        ("hi there", "greeting"),
        ("Hi everyone!", "greeting"),
        ("shukriya ji", "thanks"),
        ("thanks bro", "thanks"),
        ("hi how are you", "how_are_you"),
        ("hello thanks", "thanks"),
        ("hello, who are you?", "about"),
        ("ok thanks", "thanks"),
        ("bye bye yaar", "bye"),
        ("Good morning sir", "greeting"),
        ("thank you so much!!!", "thanks"),
        ("Assalam o Alaikum, kya haal hai?", "how_are_you"),
        ("ji", "ack"),
        ("okkk", "ack"),
        ("Theek hai bhai", "ack"),
    ],
)
def test_classify_examples(text: str, category: str) -> None:
    assert classify_smalltalk(text) == category


@pytest.mark.parametrize(
    "text",
    [
        "what is svm",
        "hello, what is svm",
        "hi what is svm",
        "help me understand k-means",
        "how are clusters formed in k-means",
        "who are the authors of the LACE paper",
        "what is a good kernel",
        "ok so how does svm work",
        "thanks, now explain knn",
        "hello world program kya hai",
        "SVM kya hai?",
        "there",  # filler only
        "bhai yaar",
        "",
        "   ",
        "!!!",
        "\U0001F44B",
    ],
)
def test_not_smalltalk(text: str) -> None:
    assert classify_smalltalk(text) is None


def test_length_limit() -> None:
    at_limit = "hello " * 9 + "hello"  # 59 characters
    over = ("hello " * 11)[:61]

    assert len(at_limit) <= MAX_SMALLTALK_CHARS
    assert classify_smalltalk(at_limit) == "greeting"
    assert len(over) == 61
    assert classify_smalltalk(over) is None


@pytest.mark.parametrize("item", GOLDEN, ids=[g["id"] for g in GOLDEN])
def test_golden_questions_are_not_smalltalk_and_not_stripped(item: dict[str, Any]) -> None:
    assert classify_smalltalk(item["question"]) is None
    assert strip_leading_greeting(item["question"]) == item["question"]


def test_golden_set_has_15_questions() -> None:
    assert len(GOLDEN) == 15


# --- strip_leading_greeting --------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("hello, what is svm", "what is svm"),
        ("Salam! svm kya hai", "svm kya hai"),
        ("Good morning - what is a decision tree?", "what is a decision tree?"),
        ("Hellooo!!  what is knn?", "what is knn?"),
        ("a.o.a, k-means kya hai", "k-means kya hai"),
        ("Hi. Explain the kernel trick.", "Explain the kernel trick."),
        ("hi what is svm", "hi what is svm"),
        ("hello world program kya hai", "hello world program kya hai"),
        ("hello,", "hello,"),
        ("hello, !!", "hello, !!"),
        ("thanks, now explain knn", "thanks, now explain knn"),
        ("hi there, what is svm", "hi there, what is svm"),  # filler: not a bare greeting
        ("what is svm, hello", "what is svm, hello"),
        ("- what is svm", "- what is svm"),
        ("", ""),
    ],
)
def test_strip_leading_greeting(text: str, expected: str) -> None:
    assert strip_leading_greeting(text) == expected


# --- POST /query gate ----------------------------------------------------------------------


class RetrieveSpy:
    """Wraps answer_question so every retrieve call (and its question) is recorded."""

    def __init__(self) -> None:
        self.questions: list[str] = []
        self.answer_calls = 0

    def install(self, monkeypatch: pytest.MonkeyPatch) -> None:
        real = answering.answer_question

        def spy_answer(question: str, context: Any, settings: Any, **kwargs: Any) -> Any:
            self.answer_calls += 1

            def spy_retrieve(q: str, c: Any, k: int) -> Any:
                self.questions.append(q)
                return retrieve(q, c, k)

            return real(question, context, settings, retrieve_fn=spy_retrieve, **kwargs)

        monkeypatch.setattr(api_app, "answer_question", spy_answer)


@pytest.mark.parametrize(
    ("question", "category"),
    [("Hellooo!!", "greeting"), ("shukriya ji", "thanks"), ("hi how are you", "how_are_you"),
     ("who are you?", "about"), ("khuda hafiz", "bye"), ("ok", "ack")],
)
def test_smalltalk_never_retrieves_or_calls_the_llm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
    question: str, category: str,
) -> None:
    ollama = replying("Should never be used [S1].")
    app, settings, _ = make_app(tmp_path, ollama)
    spy = RetrieveSpy()
    spy.install(monkeypatch)

    with caplog.at_level(logging.INFO), TestClient(app) as client:
        ingest(client, settings)
        response = client.post("/query", json={"question": question})

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "smalltalk"
    assert body["answer"] == REPLIES[category]
    assert body["citations"] == [] and body["sources"] == []
    assert body["llm_called"] is False
    assert body["truncated"] is False and body["thinking_leaked"] is False
    assert body["top_k"] == settings.query_top_k
    timings = body["timings"]
    assert isinstance(timings["total_seconds"], float) and timings["total_seconds"] >= 0
    assert timings["load_seconds"] is None and timings["prompt_eval_seconds"] is None
    assert timings["eval_seconds"] is None
    assert spy.answer_calls == 0 and spy.questions == []
    assert ollama.chat_requests == []
    query_lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith("Query")]
    assert query_lines == [f"Query: smalltalk category={category}"]
    if len(question) > 5:  # very short words ("ok") also occur inside unrelated log lines
        assert question not in caplog.text


def test_smalltalk_works_with_zero_done_documents(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ollama = replying("unused")
    app, _, _ = make_app(tmp_path, ollama)
    spy = RetrieveSpy()
    spy.install(monkeypatch)

    with TestClient(app) as client:
        body = client.post("/query", json={"question": "salam", "top_k": 3}).json()
        other = client.post("/query", json={"question": "what is svm"}).json()

    assert body["status"] == "smalltalk" and body["top_k"] == 3
    assert spy.answer_calls == 1  # only the real question reached the pipeline
    assert other["status"] == "not_found" and other["llm_called"] is False
    assert ollama.chat_requests == []


def test_leading_greeting_is_stripped_before_retrieval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    ollama = replying("Repairs are covered for two years [S1].")
    app, settings, _ = make_app(tmp_path, ollama)
    spy = RetrieveSpy()
    spy.install(monkeypatch)

    with caplog.at_level(logging.INFO), TestClient(app) as client:
        ingest(client, settings)
        body = client.post("/query", json={"question": "hello, what is svm"}).json()

    assert spy.questions == ["what is svm"]
    assert body["status"] == "answered"
    assert "Question: what is svm" in ollama.chat_requests[0]["messages"][1]["content"]
    assert "Query: leading greeting stripped" in caplog.text
    assert "what is svm" not in caplog.text


def test_question_without_greeting_reaches_retrieval_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    app, settings, _ = make_app(tmp_path, FakeOllama(lambda r: __import__("httpx").Response(
        200, json=chat_body("NOT_FOUND"))))
    spy = RetrieveSpy()
    spy.install(monkeypatch)

    with caplog.at_level(logging.INFO), TestClient(app) as client:
        ingest(client, settings)
        client.post("/query", json={"question": "hi what is svm"})

    assert spy.questions == ["hi what is svm"]
    assert "greeting stripped" not in caplog.text


def test_openapi_lists_smalltalk_status(tmp_path: Path) -> None:
    app, _, _ = make_app(tmp_path, replying("x"))
    app.openapi_url = "/openapi.json"
    schema = app.openapi()["components"]["schemas"]

    assert schema["QueryStatus"]["enum"] == [
        "answered", "not_found", "no_citations", "bad_citations", "empty", "smalltalk",
    ]
    assert schema["QueryResponse"]["properties"]["status"]["$ref"].endswith("QueryStatus")
