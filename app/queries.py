"""The 20 assignment queries, as templates filled in at runtime.

Nothing here mentions any particular person. ``{person}`` is the only
placeholder, and :func:`render_queries` is the one place it is substituted, so
swapping the subject is a single argument rather than an edit.

Each query carries two extra things:

* a ``section``, which lets the woven story follow a life's arc rather than the
  order of the question list;
* ``probes``, a few generic synonyms for the concept being asked about.
  Biographies do not announce "a funny anecdote" or "a dangerous moment", they
  just tell the story, so asking in the question's own words finds nothing.
  The probes are ordinary English words for the concept and name no person, so
  they work for whichever subject and corpus are loaded.
"""

from __future__ import annotations

import re
import string
from dataclasses import dataclass, field

__all__ = [
    "Query",
    "QUERY_TEMPLATES",
    "SECTION_ORDER",
    "render_queries",
    "render_one",
    "fill_person",
    "InvalidPersonError",
]


class InvalidPersonError(ValueError):
    """Raised when a person name cannot be substituted safely."""


@dataclass(frozen=True)
class Query:
    """One rendered query, ready to retrieve against."""

    id: str
    section: str
    text: str
    template: str
    probes: tuple[str, ...] = field(default_factory=tuple)


# (id, section, template, probes) -- the 20 queries, verbatim from the brief.
QUERY_TEMPLATES: tuple[tuple[str, str, str, tuple[str, ...]], ...] = (
    (
        "q01", "Origins", "Where and when was {person} born?",
        ("born birth birthplace native of", "year of birth early life began"),
    ),
    (
        "q02", "Origins", "Where were {person}'s parents from, and what did they do?",
        ("father mother parents family", "trade occupation farmer merchant emigrated"),
    ),
    (
        "q03", "Childhood", "What was {person}'s childhood like?",
        ("childhood boyhood girlhood youth", "grew up as a child young years"),
    ),
    (
        "q04", "Childhood", "Who were {person}'s siblings?",
        ("brother sister siblings", "eldest youngest of children in the family"),
    ),
    (
        "q05", "Education and training", "What schooling or training did {person} have?",
        ("school education studied taught", "apprentice apprenticeship tutor self taught"),
    ),
    (
        "q06", "Education and training", "What was {person}'s first job?",
        ("first job began work employed", "early career started out wages"),
    ),
    (
        "q07", "Adventures and close calls", "An adventurous story from {person}'s life.",
        ("voyage journey expedition adventure", "daring exploit escape set out across"),
    ),
    (
        "q08", "Adventures and close calls", "A scary or dangerous moment {person} faced.",
        ("danger dangerous nearly killed", "storm gale wreck accident wounded survived rescue"),
    ),
    (
        "q09", "Adventures and close calls", "A funny anecdote about {person}.",
        ("joke humour amusing laughed witty", "prank teased comic absurd eccentric story"),
    ),
    (
        "q10", "Failures and hardship", "A time {person} failed or made a serious mistake.",
        ("failure mistake error blunder failed", "lost ruined debt blamed regret admitted fault"),
    ),
    (
        "q11", "Failures and hardship", "The hardest thing {person} went through.",
        ("grief loss death of illness", "suffered hardship ordeal mourned bereaved"),
    ),
    (
        "q12", "Marriage and family", "Who did {person} marry, and what was that relationship like?",
        ("married wife husband marriage", "wedding courtship spouse widow widower"),
    ),
    (
        "q13", "Marriage and family", "What about {person}'s children?",
        ("children son daughter", "sons daughters born to them infancy"),
    ),
    (
        "q14", "Friends and rivals", "Who were {person}'s closest friends or mentors?",
        ("friend friendship mentor patron", "correspondence wrote to ally companion circle"),
    ),
    (
        "q15", "Friends and rivals", "Who were {person}'s rivals or enemies?",
        ("rival enemy opponent dispute", "quarrel feud conflict accused attacked publicly"),
    ),
    (
        "q16", "Work and achievements", "What is {person} best known for?",
        ("best known famous renowned celebrated", "chiefly remembered for achievement reputation"),
    ),
    (
        "q17", "Work and achievements", "Something {person} made, invented or discovered.",
        ("invented invention discovered designed", "built created device method published work"),
    ),
    (
        "q18", "Places", "Where did {person} travel or live?",
        ("travelled visited voyage abroad", "lived moved settled residence home in"),
    ),
    (
        "q19", "Character", "A habit, hobby or quirk of {person}.",
        ("habit hobby daily routine", "fond of collected refused always kept never missed"),
    ),
    (
        "q20", "Death and memory", "How did {person} die, and how is {person} remembered?",
        ("died death buried grave funeral", "memorial legacy remembered monument biography"),
    ),
)

# The order sections appear in the woven story.
SECTION_ORDER: tuple[str, ...] = (
    "Origins",
    "Childhood",
    "Education and training",
    "Work and achievements",
    "Marriage and family",
    "Friends and rivals",
    "Adventures and close calls",
    "Failures and hardship",
    "Places",
    "Character",
    "Death and memory",
)

_ALLOWED_PERSON = re.compile(r"^[^\{\}\[\]<>\\\n\r\t]{2,120}$")


def fill_person(template: str, person: str) -> str:
    """Substitute ``{person}`` and nothing else.

    Raises:
        InvalidPersonError: if the name is empty, implausibly long, or contains
            characters that would corrupt a prompt or a citation marker.
        KeyError: if the template contains a placeholder other than
            ``{person}``, which would otherwise fail silently at runtime.
    """
    person = (person or "").strip()
    if not _ALLOWED_PERSON.match(person):
        raise InvalidPersonError(
            "person must be 2-120 characters and must not contain braces, "
            "brackets, angle brackets or newlines"
        )
    fields = {
        name for _, name, _, _ in string.Formatter().parse(template) if name is not None
    }
    unknown = fields - {"person"}
    if unknown:
        raise KeyError(f"template has unsupported placeholders: {sorted(unknown)}")
    return template.format(person=person)


def render_queries(person: str) -> list[Query]:
    """All 20 queries with the person's name filled in."""
    return [
        Query(
            id=qid,
            section=section,
            text=fill_person(template, person),
            template=template,
            probes=probes,
        )
        for qid, section, template, probes in QUERY_TEMPLATES
    ]


def render_one(query_id: str, person: str) -> Query:
    """A single query by ID, e.g. ``"q07"``."""
    for qid, section, template, probes in QUERY_TEMPLATES:
        if qid == query_id:
            return Query(
                id=qid,
                section=section,
                text=fill_person(template, person),
                template=template,
                probes=probes,
            )
    raise KeyError(f"no such query id: {query_id!r}")
