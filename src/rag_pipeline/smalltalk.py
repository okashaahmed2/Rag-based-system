"""Rule-based small-talk gate for ``POST /query`` (no retrieval, no LLM).

:func:`classify_smalltalk` decides whether a whole message is only small talk
(greeting, how-are-you, thanks, bye, about, acknowledgement) in English or
Roman Urdu; :data:`REPLIES` holds the fixed English reply per category.
:func:`strip_leading_greeting` removes a greeting that opens a real question
("Hello, what is svm?" -> "what is svm?").

Matching works on :func:`normalize`-d text (NFC, casefold, punctuation /
emoji / symbols removed, whitespace collapsed, every run of one letter
collapsed to one letter, so "hellooo" == "hello" == "helo"). Every phrase is
normalized the same way, so the comparison is normalized vs normalized.

Classification (all must hold): the raw text has at most
:data:`MAX_SMALLTALK_CHARS` characters; reading the normalized tokens left to
right, each position is covered by the longest known phrase starting there
(any category) or is a filler word; at least one phrase matched. The
category is the highest-priority category among the matched phrases
(:data:`PRIORITY`). A phrase that normalizes to the same text in two
categories is assigned to the higher-priority one (:data:`COLLISIONS`
lists them). Pure functions; nothing is logged.
"""

from __future__ import annotations

import re
import unicodedata
from types import MappingProxyType
from typing import Final, Literal

Category = Literal["about", "how_are_you", "thanks", "bye", "greeting", "ack"]

#: Highest priority first.
PRIORITY: Final[tuple[Category, ...]] = (
    "about", "how_are_you", "thanks", "bye", "greeting", "ack",
)

#: Longer messages are never small talk (raw text, before normalization).
MAX_SMALLTALK_CHARS: Final = 60

PHRASES: Final[MappingProxyType[str, tuple[str, ...]]] = MappingProxyType({
    "greeting": (
        # English
        "hi", "hii", "hey", "heya", "hiya", "hello", "hallo", "hullo", "helo", "howdy",
        "yo", "sup", "wassup", "whats up", "what's up", "greetings", "good morning",
        "good afternoon", "good evening", "good day", "gm", "morning", "evening",
        # Roman Urdu
        "salam", "slm", "aoa", "a.o.a", "assalam o alaikum", "assalamualaikum",
        "assalam alaikum", "asalam o alaikum", "as salam u alaikum", "salam alaikum",
        "walaikum assalam", "wa alaikum assalam", "wsalam", "adaab", "aadab", "namaste",
        "subha bakhair", "subah bakhair", "sham bakhair",
    ),
    "how_are_you": (
        "how are you", "how r u", "how are u", "hru", "how's it going", "how is it going",
        "how are things", "how do you do", "how have you been",
        "kya haal hai", "kya hal hai", "kia hal hai", "kaise ho", "kese ho", "kaisay ho",
        "aap kaise hain", "ap kese hain", "kaise hain", "tum kaise ho", "kya chal raha hai",
        "kia scene hai", "sab theek", "sab khairiyat", "khairiyat", "theek ho", "haal chaal",
    ),
    "thanks": (
        "thanks", "thank you", "thank u", "thx", "thnx", "ty", "thanks a lot",
        "thank you so much", "many thanks", "much appreciated", "appreciate it", "cheers",
        "shukriya", "shukria", "bohat shukriya", "bahut shukriya", "meharbani", "mehrbani",
        "bohot meharbani", "jazakallah", "jazakallah khair", "jazak allah",
    ),
    "bye": (
        "bye", "bye bye", "goodbye", "good bye", "see you", "see ya", "see you later", "cya",
        "take care", "good night", "gn", "talk later",
        "khuda hafiz", "khudahafiz", "allah hafiz", "phir milenge", "phir milte hain",
        "shab bakhair", "chalo bye", "chalta hoon", "chalti hoon",
    ),
    "about": (
        "who are you", "what are you", "what can you do", "what do you do", "help",
        "how does this work", "how to use this", "what is this",
        "aap kaun ho", "ap kon ho", "tum kaun ho", "tum kon ho", "kaun ho",
        "aap kya karte ho", "tum kya kar sakte ho", "aap kya kar sakte hain", "madad",
        "help karo", "ye kya hai", "yeh kya hai",
    ),
    "ack": (
        "ok", "okay", "k", "alright", "all right", "cool", "nice", "great", "good",
        "got it", "understood", "fine", "awesome", "perfect", "sure", "hmm", "oh", "wow",
        "acha", "achha", "accha", "theek hai", "thik hai", "theek", "thik", "sahi",
        "sahi hai", "bohat acha", "zabardast", "haan", "han", "ji", "jee", "ji haan", "wah",
    ),
})

#: Words ignored when checking (they never match on their own).
FILLER_WORDS: Final[tuple[str, ...]] = (
    "there", "everyone", "all", "guys", "sir", "madam", "bhai", "bro", "yaar", "yar",
    "dost", "friend", "buddy", "ji", "jee", "sahab", "bot", "assistant",
)

REPLIES: Final[MappingProxyType[str, str]] = MappingProxyType({
    "greeting": (
        "Hello! Ask me anything about your documents — every answer comes with "
        "the page it came from."
    ),
    "how_are_you": (
        "I'm doing well, thanks for asking! What would you like to know from your documents?"
    ),
    "thanks": "You're welcome! Ask another question whenever you like.",
    "bye": "Goodbye! Come back anytime you have a question about your documents.",
    "about": (
        "I'm a document assistant. I answer only from your PDFs and show the page each "
        "answer came from."
    ),
    "ack": "Great! Ask me anything about your documents.",
})

#: Separators allowed between a leading greeting and the real question.
_GREETING_SEPARATORS: Final = ",!.-"
_SEPARATOR_RUN = re.compile(r"^[\s,!.\-]+")
#: A run of the same LETTER (digits and "_" are not letters: "100" stays "100").
_SAME_LETTER_RUN = re.compile(r"([^\W\d_])\1+")
_WHITESPACE = re.compile(r"\s+")


def normalize(text: str) -> str:
    """NFC, casefold, drop punctuation / symbols / emoji, collapse spaces and letter runs.

    Removed: Unicode categories P* (punctuation), S* (symbols, incl. emoji),
    C* (controls, format chars such as ZWJ) and Mn (non-spacing marks such as
    the emoji variation selector U+FE0F). Removed characters are deleted,
    not replaced by a space ("a.o.a" -> "aoa", "what's" -> "whats").
    """
    folded = unicodedata.normalize("NFC", text).casefold()
    kept = []
    for char in folded:
        if char.isspace():
            kept.append(" ")
        elif unicodedata.category(char)[0] in "PSC" or unicodedata.category(char) == "Mn":
            continue  # punctuation, symbols (incl. emoji), controls / format, marks
        else:
            kept.append(char)
    collapsed = _WHITESPACE.sub(" ", "".join(kept)).strip()
    return _SAME_LETTER_RUN.sub(r"\1", collapsed)


def _build_index() -> tuple[dict[tuple[str, ...], Category], tuple[tuple[str, str, str], ...]]:
    """Normalized phrase tokens -> category (priority wins), and every collision found."""
    index: dict[tuple[str, ...], Category] = {}
    collisions: list[tuple[str, str, str]] = []
    for category in PRIORITY:  # higher priority first: it keeps a colliding phrase
        for phrase in PHRASES[category]:
            key = tuple(normalize(phrase).split())
            owner = index.get(key)
            if owner is None:
                index[key] = category
            elif owner != category:
                collisions.append((" ".join(key), owner, category))
    return index, tuple(collisions)


#: _INDEX: normalized phrase tokens -> category. COLLISIONS: (normalized text,
#: category kept, category that lost) for every cross-category collision.
_INDEX, COLLISIONS = _build_index()
_MAX_PHRASE_TOKENS: Final = max(len(key) for key in _INDEX)
_FILLERS: Final[frozenset[str]] = frozenset(normalize(word) for word in FILLER_WORDS)
_GREETINGS: Final[frozenset[str]] = frozenset(
    " ".join(key) for key, category in _INDEX.items() if category == "greeting"
)


def classify_smalltalk(text: str) -> Category | None:
    """The small-talk category of the whole message, or ``None`` (see module docs)."""
    if not isinstance(text, str) or len(text) > MAX_SMALLTALK_CHARS:
        return None
    tokens = normalize(text).split()
    matched: set[Category] = set()
    position = 0
    while position < len(tokens):
        for size in range(min(_MAX_PHRASE_TOKENS, len(tokens) - position), 0, -1):
            category = _INDEX.get(tuple(tokens[position : position + size]))
            if category is not None:
                matched.add(category)
                position += size
                break
        else:
            if tokens[position] in _FILLERS:
                position += 1
                continue
            return None
    if not matched:
        return None
    return next(category for category in PRIORITY if category in matched)


def strip_leading_greeting(text: str) -> str:
    """Drop an opening greeting followed by ``, ! . -`` when a question follows.

    The part before the separator must normalize to exactly one greeting
    phrase; separators and spaces after it are skipped; the rest (stripped)
    must be non-empty. Otherwise ``text`` is returned unchanged.
    """
    if not isinstance(text, str):
        return text
    for index, char in enumerate(text):
        if char not in _GREETING_SEPARATORS:
            continue
        head = text[:index]
        if not head.strip() or normalize(head) not in _GREETINGS:
            continue
        rest = _SEPARATOR_RUN.sub("", text[index:]).strip()
        if rest:
            return rest
        return text
    return text
