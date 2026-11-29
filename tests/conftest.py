"""Shared fixtures.

The fixture corpus is about a person who does not exist. That is deliberate:
if a test passed because a model (or a developer) already knew the answer, the
test would be worthless. Edda Marlowe has no training data.

The corpus also deliberately says nothing about some of the 20 topics, so the
"not in the sources" path is exercised by real absence rather than by mocking.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.config import Settings
from app.embeddings import HashEmbedder
from app.llm import ScriptedLLM
from app.pipeline import build_retriever, ingest
from app.store import ChunkStore

PERSON = "Edda Marlowe"

# -- the corpus ------------------------------------------------------------

MAIN_BIO = """\
Edda Marlowe was born on 2 March 1838 in the fishing town of Brackwater, on the
cold northern coast of Thornhaven. She was the second of four children in a
family that had kept boats for three generations.

Marlowe is best known as the keeper of the Kestrel Rock light and as the
cartographer who charted the Brackwater shoals. Her charts of the shoals stayed
in official use for forty years after her death.

She died on 14 November 1902 at her cottage above the harbour, of pneumonia
contracted during a winter inspection of the light. The town closed its
shutters on the day of her funeral.
"""

EARLY_LIFE = """\
The childhood of Edda Marlowe was spent almost entirely on the water. Her
father, Tobias Marlowe, was a boat builder who had come to Brackwater from the
inland town of Hesk. Her mother, Ann Marlowe, was a net mender born in
Brackwater itself, and she kept the family accounts.

Marlowe had three siblings. Her elder brother Caleb drowned at nineteen when a
squall took his boat off the shoals. Her younger sisters, Ruth and Hannah, both
left Brackwater for the capital and worked as seamstresses.

Marlowe had no formal schooling past the age of eleven. She was taught
arithmetic and the rudiments of surveying by the parish curate, who lent her a
theodolite and a set of mathematical tables. She later described those borrowed
tables as the whole of her education.

Her first paid work was at thirteen, keeping the tide register at the Brackwater
harbour office for two shillings a week.
"""

KESTREL_ROCK = """\
The Kestrel Rock light stands two miles off Brackwater on a bare basalt stack.
Edda Marlowe was appointed assistant keeper in 1859 and principal keeper in
1864, the first woman to hold the post.

In 1867 Marlowe rebuilt the lamp's reflector array after a winter of poor
visibility. Her design set nine small mirrors on an adjustable brass frame so
that the beam could be trimmed to the weather rather than left fixed. The
Thornhaven Light Board adopted the arrangement at four other stations and it
became known as the Marlowe frame.

The most dangerous night of her career came in February 1871. A gale tore the
outer door from its hinges and flooded the lower chamber. Marlowe spent eleven
hours on the gallery with a hand lamp, keeping a light showing while seawater
rose in the tower below her. Two vessels later reported that they had steered
clear by that lamp alone.
"""

ADMIRALTY = """\
Marlowe's survey of the Brackwater shoals occupied her from 1872 to 1879. She
worked from a small open boat with a lead line, a theodolite and a notebook,
and she insisted on taking every sounding twice.

Her charts brought her into a long dispute with Captain Reginald Voss of the
Thornhaven Admiralty office, who had published his own survey of the same water
in 1869. Voss argued publicly that a keeper without a commission had no business
correcting a naval chart. Marlowe replied in print that the shoals had moved
since 1869 and that the sea did not consult the Admiralty.

The quarrel lasted eleven years. In 1883 a merchant ship grounded on a bank that
appeared on Marlowe's chart and not on Voss's. The Light Board adopted her
survey the following spring, and Voss was quietly reassigned.
"""

LETTERS = """\
Edda Marlowe married Samuel Hale, a cooper from Brackwater, in 1861. Their
letters show an affectionate and practical partnership; Hale carried her
instruments out to the rock in his own boat for twenty years and kept the tide
register when she could not. He died in 1888, and she did not remarry.

They had two children. Their daughter Mercy Hale trained as a schoolmistress and
later edited her mother's letters for publication. Their son Tobias died in
infancy in 1866.

Marlowe's closest friend was the parish curate, Josiah Penn, who had taught her
surveying and who corresponded with her weekly for thirty years. Her letters to
Penn record a lifelong habit: she kept a daily weather notebook, without a
single missed entry, from 1855 until the week she died. She also disliked tea
and drank hot water with salt instead, a quirk her daughter found mortifying
when visitors came.
"""

JUNIPER = """\
The wreck of the Juniper on 9 October 1869 was the failure Edda Marlowe spoke of
most often. The brig struck the eastern bank of the Brackwater shoals in clear
weather and broke up within an hour, with the loss of six of her nine crew.

Marlowe had recorded a shoaling on that bank in her notebook three weeks
earlier and had not reported it, intending to confirm the sounding first. She
testified to that omission at the inquiry and asked to be dismissed. The Light
Board declined and instead ordered the survey that became her life's work.

She wrote to Josiah Penn that she had traded six men for a lesson in reporting
before certainty, and that it was not a fair trade.
"""

TRAVELS = """\
Edda Marlowe lived her whole life within nine miles of Brackwater, apart from
three journeys. In 1866 she travelled to the capital to give evidence to a
select committee on coastal lights. In 1874 she visited the lighthouse works at
Pell Harbour to inspect a new burner, and stayed three weeks.

Her only voyage abroad came in 1881, when the Light Board sent her to the
Faroese stations for two months to compare reflector designs in high latitudes.
She was seasick for most of the outward passage and wrote that she had never
been so pleased to see a rock.
"""

MEMORIALS = """\
A granite memorial to Edda Marlowe was raised on the Brackwater harbour wall in
1904, paid for by subscription from the town and from the crews of nineteen
merchant vessels.

Marlowe is remembered chiefly for the Marlowe frame and for the shoals survey,
but in Brackwater she is remembered for the weather notebooks, forty-seven
volumes of which survive in the town museum. The Kestrel Rock light was
automated in 1961 and the keeper's quarters are now a small museum to her work.

A biography by her daughter, The Keeper of Kestrel Rock, appeared in 1911 and
has been reprinted four times.
"""

JSON_PAGES = [
    ("marlowe-main.json", "Edda Marlowe", "https://example.test/marlowe", MAIN_BIO),
    ("marlowe-early-life.json", "Early life of Edda Marlowe", "https://example.test/early", EARLY_LIFE),
    ("kestrel-rock.json", "Kestrel Rock light", "https://example.test/kestrel", KESTREL_ROCK),
    ("admiralty.json", "Marlowe and the Admiralty charts", "https://example.test/charts", ADMIRALTY),
    ("letters.json", "Letters of Edda Marlowe", "https://example.test/letters", LETTERS),
]


def write_corpus(directory: Path) -> Path:
    """Write the fixture corpus, exercising every supported loader format."""
    directory.mkdir(parents=True, exist_ok=True)
    for name, title, url, text in JSON_PAGES:
        (directory / name).write_text(
            json.dumps({"title": title, "url": url, "text": text}), encoding="utf-8"
        )
    # A plain text page.
    (directory / "the-wreck-of-the-juniper.txt").write_text(JUNIPER, encoding="utf-8")
    # An HTML page, to prove tag stripping.
    (directory / "travels.html").write_text(
        "<html><head><style>p{color:red}</style></head><body>"
        f"<h1>Travels</h1><p>{TRAVELS.replace(chr(10), '</p><p>')}</p>"
        "<script>alert('x')</script></body></html>",
        encoding="utf-8",
    )
    # A JSON Lines file with one page per line.
    (directory / "memorials.jsonl").write_text(
        json.dumps({"title": "Memorials to Edda Marlowe", "url": "https://example.test/memorial",
                    "text": MEMORIALS}) + "\n",
        encoding="utf-8",
    )
    return directory


# -- fixtures --------------------------------------------------------------


@pytest.fixture
def person() -> str:
    return PERSON


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    """Offline settings with small chunks, so fixtures produce many chunks."""
    config = Settings(
        embed_provider="hash",
        embed_dim=256,
        llm_provider="extractive",
        chunk_target_words=80,
        chunk_overlap_words=15,
        top_k=4,
        min_dense_score=0.18,
        min_coverage=0.4,
        dense_z=3.0,
        data_dir=tmp_path / "data",
        # Never seed from the repo's demo/ during tests.
        demo_index=None,
    )
    config.ensure_dirs()
    return config


@pytest.fixture
def corpus_dir(settings: Settings) -> Path:
    return write_corpus(settings.corpus_dir)


@pytest.fixture
def embedder(settings: Settings) -> HashEmbedder:
    """The embedder the settings ask for, so the server and the tests agree."""
    return HashEmbedder(dim=settings.embed_dim)


@pytest.fixture
def empty_store(settings: Settings):
    with ChunkStore(settings.index_path) as store:
        yield store


@pytest.fixture
def store(settings: Settings, corpus_dir: Path, embedder: HashEmbedder):
    """An ingested index over the fixture corpus."""
    with ChunkStore(settings.index_path) as handle:
        ingest(handle, embedder, [corpus_dir], settings=settings)
        yield handle


@pytest.fixture
def retriever(store, embedder, settings: Settings):
    """A retriever configured the way the pipeline configures it for a run."""
    return build_retriever(store, embedder, settings, subject=PERSON)


@pytest.fixture
def scripted() -> ScriptedLLM:
    """A stand-in model that behaves itself.

    It paraphrases the first snippet it was given and cites it, so a
    happy-path test exercises the full audit (including support scoring)
    rather than tripping over a stub that cites a chunk it did not use.
    """

    def respond(prompt):
        from app.prompts import parse_snippets

        from app.textutil import split_sentences

        snippets = parse_snippets(prompt.user)
        if not snippets:
            return "not in the sources"
        chunk_id, body = next(iter(snippets.items()))
        sentences = split_sentences(body) or [body]
        words = " ".join(sentences[0].split()[:18]).rstrip(".,;:")
        return f"{words}. [{chunk_id}]"

    return ScriptedLLM(responses=respond)
