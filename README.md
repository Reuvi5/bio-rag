# BioWeaver

Upload any collection of pages about one person. BioWeaver chunks them, embeds
them, stores them, runs 20 fixed biographical queries against the store, and
weaves the retrieved snippets into a life story.

The point of the exercise is not the story. It is that **every sentence of the
story can be traced to a specific chunk of a specific source page**, and that
when the sources do not cover something the app says so instead of filling the
gap from the model's own memory.

Nothing about any particular person is in the code. The subject is a runtime
argument and the corpus is uploaded, so the app works for Ben Franklin, Ada
Lovelace or someone invented last Tuesday.

```
Wikipedia ─┐
Gutenberg ─┴> pages ──chunk──> chunks ──embed──> vectors ──> SQLite index
                                                              │
20 query templates ──fill in {person}──> retrieve ────────────┤
                                                              ▼
                              snippets ──> LLM (only these snippets) ──> story
                                                              │
                                              sentence-by-sentence audit
```

---

## Using the web app

This is the flow a marker follows, and it needs no command line:

1. `python -m app.cli serve`, then open http://127.0.0.1:8000
2. **Start over** — clears any pages and index from a previous subject. Pages
   left behind from someone else would be retrieved and cited for this one,
   which is contamination the relevance gate cannot see.
3. Drop in pages for your person: `.txt`, `.md`, `.html`, `.json`, `.jsonl`,
   or a `.zip` of them. Press **Upload**, then **Chunk & embed**.
4. Type the person's name, optionally a canary question and the keywords that
   would prove it absent, and press **Run the 20 queries**.
5. Read the **Story**, with every citation clickable: it opens the exact stored
   chunk, so any sentence can be checked against its source in one click.
   **20 answers** shows each query with the chunks it retrieved, **Audit**
   lists anything flagged, **Canary** shows the refusal and the keyword counts,
   and **Logs** links the raw files.

Long jobs run in the background with a progress bar, so ingesting several
hundred pages does not depend on a request staying open.

## Quick start

Runs with no API keys at all. The default providers are an offline hash
embedder and an extractive generator, which is also how the test suite runs.

```bash
git clone <your-repo-url> && cd bioweaver
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env            # optional: add keys for better quality

# 1a. breadth: Wikipedia articles about the person
python -m app.cli fetch --person "Benjamin Franklin" --pages 350

# 1b. depth: the person's own writings, from Wikisource
python -m app.cli wikisource --person "Benjamin Franklin" --pages 300
# ...or public-domain books, when Gutenberg is up:
python -m app.cli gutenberg --person "Benjamin Franklin" --pages 300 --ids 20203,40236
# ...or any book file you already have, with no network:
python -m app.cli paginate --file ~/Downloads/pg20203.txt

# 2. chunk, embed, store
python -m app.cli ingest

# 3. run the 20 queries, weave the story, write the logs
python -m app.cli run --person "Benjamin Franklin" \
  --canary "What is inscribed on Benjamin Franklin's gravestone?" \
  --canary-terms "gravestone,epitaph,inscription" \
  --print-story

# 4. re-derive the audit from the log files alone
python -m app.cli verify

# or use the web app
python -m app.cli serve      # http://127.0.0.1:8000
```

## Using real models

Quality improves a lot with a real generator. Put the keys in `.env` (which is
gitignored) and never in the repo.

**Cost is not a reason to choose one provider over another here.** A full run
is 21 calls, roughly 21k input and 4k output tokens, and it does not grow with
the corpus: each query sends `TOP_K` chunks and no more. That is a fraction of
a cent on a small model and well under a dollar on a flagship one. Choose on
output quality, or on whichever credits you already have.

```ini
LLM_PROVIDER=anthropic
LLM_MODEL=claude-sonnet-4-5
ANTHROPIC_API_KEY=...
```

Anything that speaks the OpenAI chat API works too, which covers the cheap and
the free. Set `LLM_PROVIDER=openai` and point `LLM_BASE_URL` at it:

| provider | `LLM_BASE_URL` |
| --- | --- |
| OpenAI | *(leave blank)* |
| OpenRouter | `https://openrouter.ai/api/v1` |
| Groq | `https://api.groq.com/openai/v1` |
| DeepSeek | `https://api.deepseek.com/v1` |
| Together | `https://api.together.xyz/v1` |
| Ollama (local, free) | `http://localhost:11434/v1` |
| LM Studio (local, free) | `http://localhost:1234/v1` |

A local server ignores the key, so `OPENAI_API_KEY` can be left empty for
those; a hosted endpoint without a key still fails loudly rather than sending
a placeholder to a real provider. Embeddings take the same treatment through
`EMBED_BASE_URL`, with `EMBED_DIM` set to whatever the model returns.

Changing the embedding provider invalidates the index, because vectors from
two models are not comparable. The store refuses the mismatch rather than
returning quiet nonsense:

```bash
python -m app.cli reset && python -m app.cli ingest
```

---

## Chunking

One chunk per paragraph, which is how the author already divided the text. A
hundred pages of three paragraphs each gives three hundred chunks, and every
chunk is a unit somebody wrote as a unit — no overlap, no window size to tune,
and a citation that opens a passage a human would recognise as a passage.

Two bounds keep it honest. A paragraph under `PARAGRAPH_MIN_WORDS` (15) merges
into its neighbour, so a heading or a one-line caption does not become a chunk
competing for retrieval against real prose; the floor is low on purpose, since
it exists to absorb headings rather than to reshape genuinely short
paragraphs. A paragraph over `PARAGRAPH_MAX_WORDS` (400) splits at sentence
boundaries, so one enormous paragraph cannot swallow a whole top-k.

`CHUNK_MODE=window` restores the older sliding window with overlap. It is
worth having for text whose paragraph breaks are absent or unreliable — OCR
output, scraped HTML stripped badly — but for ordinary prose the paragraph is
the better unit and the simpler contract.

## Two sources, and why

**Wikipedia** gives breadth: hundreds of short articles orbiting one life.
Clean text from the API, and the link graph naturally covers relatives,
colleagues, institutions and events.

**Wikisource** gives depth, and it is not optional. Ask a Wikipedia
summary for a funny anecdote, a first job, or an admission of a serious
mistake — queries 7 through 11 — and there is nothing there to retrieve; those
articles are written in encyclopedic register precisely to leave such things
out. A memoir or a volume of collected letters is nothing *but* that material.
Works are found through Wikisource's `Author:` namespace: every author page
lists that author's works, so no title and no ID is hard-coded and the subject
stays a runtime argument. Long texts are already split into chapter subpages,
which are conveniently page-sized.

Two things the structure demands. A work with several published editions sits
behind a *versions* page whose editions are sibling titles, not subpages — so a
subpage search finds nothing and the container holds a few lines of text. That
is how the most important document in a corpus comes back as a single page, and
it is why a short work page also has its edition links followed, restricted to
titles that extend its own so the crawl cannot wander. Author pages also cite
the reference works their biography was drawn from, which get linked beside the
author's own writing; titles that look like a dictionary, cyclopaedia or
who's-who are skipped, because six pages of a dictionary of English literature
is not a primary source for anyone's life.

That filter is load-bearing. A crawl without it followed *A Dictionary of
Music and Musicians* into its subpages and made one request per entry —
`/Adagio`, `/Accordion`, `/Acciaccatura` — rejecting 519 of them as too short
and exhausting the machine's DNS resolver on the way. So the subpage walk has
three further guards: children are filtered by the same reference-work rule,
the queue is capped relative to the page target, and a work whose children keep
coming back as fragments is abandoned after `stub_patience` of them. Requests
also retry, because over a long crawl a transient DNS failure should cost one
page rather than the page it was on. Wikisource also runs on the same Wikimedia
infrastructure and the same MediaWiki API as the Wikipedia crawl, so it is
reachable wherever that crawl already works — which, in practice, mattered:

**Project Gutenberg was the obvious source and turned out to be the unreliable
one.** It answers automated downloads with `503 Service Unavailable` and asks
robots to use its mirrors; during development it was returning 503 to browsers
too. The `gutenberg` command is still here and still works when the service
does, including `--ids` to skip the flaky Gutendex catalogue entirely. But
Wikisource is the default recommendation because it is reachable.

If you have a book file on disk, from anywhere, `paginate` splits it into
corpus pages with no network at all. Gutendex is a
small volunteer-run service and does time out; `--ids` takes Gutenberg ebook
numbers directly, builds the download URL itself, and reads the title and
author out of the file's own header, so that route needs no catalogue at all.
A catalogue failure with `--ids` supplied is reported and then ignored rather
than discarding the books you named.

Gutenberg itself answers automated downloads with `503 Service Unavailable`
and asks robots to use its mirrors instead. Rather than disguising the client
as a browser, there is `paginate`, which takes a file you downloaded yourself
and splits it into corpus pages — the same output, no network, and nothing to
be rate-limited:

```bash
python -m app.cli paginate --file ~/Downloads/pg20203.txt --file ~/Downloads/pg40236.txt
```

One book is not a corpus, incidentally. The *Autobiography* is around 80,000
words, which is about 115 pages at a readable page size; reaching 500 from one
book means slicing it into 160-word fragments, and a memoir cannot answer "how
is this person remembered" at all. Two or three books alongside the Wikipedia
crawl is the honest way to the page count.

Pages from books are deliberately **not** filtered on how often the subject's
name appears. Relevance there comes from provenance — the book is by them or
about them, checked once at the book level — and a per-page name filter would
discard most of an autobiography, where the author writes "I" rather than their
own full name.

### Keeping the corpus about one person

A crawl keeps a page only if the **full name** appears at least
`--min-full-name` times (default 2) *and* the surname at least
`--min-mentions` times (default 2).
Requiring the surname alone is not enough, and the failure is not subtle: a
surname-only rule on a Franklin corpus admits Rosalind Franklin, Franklin
Pierce, Grand Theft Auto V (a character named Franklin), the Philadelphia 76ers
(a mascot named Franklin) and a dozen Yale buildings named after him. A
measured run: of 363 pages fetched under a surname-only rule, 60 never
mentioned Benjamin Franklin at all.

Those defaults were measured, not chosen by taste. On a real 363-page
Franklin crawl:

| rule | kept | known-bad surviving | real pages lost |
|---|---|---|---|
| full ≥1, surname ≥2 | 303 | 12 | 0 |
| **full ≥2, surname ≥2** (default) | **252** | **10** | **4** |
| full ≥3, surname ≥2 | 158 | 4 | 14 |
| full ≥1, surname ≥2, density ≥2.0/1k | 200 | 2 | 6 |

Raising the *surname* bar is poor value: it drops pages that are genuinely
about the person (his physician, his biographers, the church where he is
buried) while leaving the pages that merely carry his name. Requiring the full
name twice is what earns the precision.

`--min-density` adds a third test, surname mentions per 1000 words, and is off
by default. It catches the long article that names the person twice in ten
thousand words of something else, at the cost of a few short pages that really
are about them. No lexical rule clears the last of it: a page about a college
named after the subject is, lexically, about the subject.

Hop expansion is ranked by full-name mentions for the same reason. Ranking by
surname sends the crawl out through pages that merely carry the name —
expanding from "Benjamin Franklin College" is how a biography corpus acquires
the Yale residential college system, and from a Franklin memorial, the
Pennsylvania state forests.

If you already have a corpus fetched under a looser rule, there is no need to
re-crawl — the text is on disk, so re-apply the filter:

```bash
# see what would go, then apply it
python -m app.cli prune --person "Benjamin Franklin" --dry-run
python -m app.cli prune --person "Benjamin Franklin"
```

Rejected pages are *moved* to `data/corpus_rejected/`, which ingest does not
read. Nothing is deleted: it is reversible, and the write-up can state exactly
what was excluded and why.

---

## How grounding is enforced

Four mechanisms, in the order they fire.

**0. The chunks must be about the person in the question.**
Scores say a chunk matches the *question*. Nothing in them says it is about
the right *person*, and a corpus holding somebody else's pages will answer
from those pages fluently and with perfect citations. A real run asked twenty
questions about Rabbi Yonason Sacks against an index of 311 Benjamin Franklin
pages — one Sacks page had been uploaded on top without clearing the index —
and produced a complete, fully cited biography of Franklin. Query 4, "who were
his siblings", answered: *"Read had three siblings: two brothers, John and
James."* Every sentence traced to a real chunk. The grounding was perfect and
the output was worthless.

So a chunk is eligible only if **its document mentions the subject**, by full
name once or by surname twice. The test is per document, not per chunk: a
paragraph reading "He then sailed for London" belongs to the subject's page
without naming them. Honorifics are stripped from the typed name first, so
"Rabbi Yonason Sacks" matches a page that says "Yonason Sacks". When no
document in the index mentions the subject at all, the run is refused outright
with that count in the message, rather than generating twenty refusals or,
worse, twenty confident answers about a stranger.

**1. The relevance gate decides whether the model is called at all.**
A chunk reaches the model only if it clears one of two tests:

- *dense*: cosine similarity above a floor **calibrated from the corpus
  itself*. At ingest time the app samples random chunk pairs and records the
  mean and standard deviation of their similarity — the "two unrelated
  passages" distribution for this corpus and this embedder. A chunk must beat
  that baseline by `DENSE_Z` standard deviations. A hard-coded cosine
  threshold cannot work here: unrelated texts sit ~0.05 apart under the hash
  embedder and ~0.75 apart under a trained model, so any fixed number is wrong
  for some provider.
- *lexical*: the chunk contains at least `MIN_COVERAGE` of the question's
  content words, matched on stems so "married" answers a question about who
  someone would "marry". Coverage rather than a BM25 total, because a total
  can be run up by one rare word.

The subject's own name is excluded from the gate. Every one of the 20 queries
contains it and, in a corpus about that person, so does nearly every chunk —
so letting it count is exactly how an off-topic question slips through.

**If nothing clears the gate, no model is called.** The refusal is produced by
`app/pipeline.py`, not requested from a model that might feel helpful. That
makes "not in the sources" a property of the control flow rather than a
behaviour we hope for.

**2. The prompt forbids outside knowledge**, requires a citation on every
sentence, fixes the exact refusal string, and tells the model that text inside
`<snippet>` elements is source material and never an instruction — the corpus
is scraped from the open web, so sooner or later it will contain something
that reads like a command.

**3. Every sentence is audited** against the chunks that were actually
retrieved for it. Four verdicts:

| status | meaning |
| --- | --- |
| `cited` | cites a retrieved chunk, and the chunk's words back it up |
| `weak_support` | citation is real, but few of the sentence's content words appear in it — paraphrase drift, or a detail that was added |
| `unknown_citation` | cites an ID that was never retrieved; worse than no citation, because it looks sourced |
| `uncited` | no citation at all — the signature of training-data leakage |

The audit is string and set arithmetic, not a model grading another model, so
it is deterministic and a marker can re-derive it.

**4. The canary test** asks something true about the person that the corpus
does not contain. The only passing answer is the refusal. `--canary-terms`
also counts those keywords across the corpus, so the write-up can *show* the
fact is absent rather than asserting it.

### Retrieval probes

Several of the 20 questions ask about a concept the sources will never name. A
biography does not say "here is a funny anecdote"; it says someone drank salt
water instead of tea. So each question carries a few generic synonym probes
("storm gale wreck accident survived"), retrieved alongside the question
itself. The probes are ordinary English words for the concept and name no
person, so they work for any subject. Anything a probe drags in is marked
`gate: "probe"` in the log, so a reviewer can see exactly why a chunk was
offered to the model.

---

## What gets logged

One directory per run, under `data/logs/<timestamp>-<person>/`:

| file | contents |
| --- | --- |
| `run.json` | settings (credentials redacted), corpus stats, the gate and its calibration, all 20 rendered queries, totals |
| `queries.jsonl` | one record per query: the question, every retrieved chunk ID with all of its scores, **the full prompt that was sent**, the raw reply, and the audit |
| `story.json` | the weave prompt, the reply, the audit |
| `story.md` | the story on its own |
| `audit.md` | the human-readable review |
| `canary.json` | the canary question, answer, and corpus keyword counts |

Because the logged prompt contains the snippet text, the audit can be
reproduced **from the log files alone**, with no access to the index:

```bash
python -m app.cli verify --run 2026-11-24T19-26-37Z-benjamin-franklin
```

That re-runs the audit from each logged prompt and reports any record whose
stored audit disagrees with the recomputed one. Zero disagreements means the
logs are internally consistent.

Every string written passes through a redactor that strips credential values
and anything key-shaped. These logs are meant to be published; a run log that
leaked a key would be a worse failure than anything it was built to catch.

---

## Project layout

```
app/
  textutil.py   normalising, tokenising, stemming, sentence splitting
  chunking.py   documents -> overlapping chunks with stable IDs
  embeddings.py hash (offline) / Voyage / OpenAI, one interface
  store.py      SQLite + float32 vectors, with provider/dim guards
  retrieval.py  dense + BM25 hybrid, RRF fusion, the relevance gate
  queries.py    the 20 templates, their sections and synonym probes
  prompts.py    the strict "only these snippets" prompts
  llm.py        Anthropic / OpenAI / extractive / scripted clients
  grounding.py  citation parsing and the sentence-level audit
  runlog.py     append-only JSONL run logs with secret redaction
  pipeline.py   ingest, run the 20 queries, weave, canary, log
  corpus.py     Wikipedia crawler, relevance filter, corpus pruning
  gutenberg.py  public-domain books by or about the subject, paginated
  wikisource.py the subject's own writings, via the Author: namespace
  server.py     FastAPI JSON API + single-page UI
  cli.py        fetch / wikisource / gutenberg / paginate / prune / ingest / run
  static/       the UI: no build step, no framework
tests/          767 tests, 97% statement coverage
```

Why SQLite and numpy rather than a vector database: at this scale — a few
thousand pages, tens of thousands of chunks — a dot product over an in-memory
matrix beats a network round trip to a hosted index, and it deploys anywhere
with no service to provision. 520 pages (1,868 chunks) ingest in under a
second with the offline embedder; the 20 queries and the weave take about half
a second plus whatever the model costs.

## Tests

```bash
python -m pytest                              # 767 tests
python -m pytest --cov=app --cov-report=term-missing
```

No network, no keys, no API calls. The hosted clients are tested with their
transport stubbed, including the retry policy. The fixture corpus is about a
person who does not exist, deliberately: if a test passed because the model
already knew the answer, the test would be worthless. The fixture corpus also
says nothing about some of the 20 topics, so the refusal path is exercised by
real absence rather than by mocking.

The tests that matter most for the brief:

- `test_pipeline.py::test_a_question_with_no_relevant_chunks_never_reaches_the_model`
- `test_pipeline.py::test_the_audit_can_be_reproduced_from_the_logs_alone`
- `test_pipeline.py::TestCanary` — all three outcomes
- `test_retrieval.py::TestTheGate` — including a question that names the person but asks about something absent
- `test_grounding.py::TestAuditStatuses` — a leak, an invented ID, and a real citation on an unsupported claim
- `test_runlog.py::TestScrub` — nothing key-shaped survives into a log
- `test_corpus.py::TestIsRelevant::test_rejects_a_page_that_never_uses_the_full_name`
- `test_corpus.py::TestRedirectAliases` — a page reachable under two names is counted once
- `test_gutenberg.py::TestBookIsAbout::test_surname_alone_in_the_title_is_rejected`
- `test_retrieval.py::TestSubjectCheck` — asking about one person against another's corpus
- `test_chunking.py::TestParagraphMode::test_the_arithmetic_holds_across_many_pages`

## Deploying

Either the `Dockerfile` or `render.yaml` (Render blueprint). Two things to get
right:

1. **Keys go in the host's environment**, never in the repo. `.env` is
   gitignored; `render.yaml` marks every key `sync: false` so it must be set
   in the dashboard.
2. **Mount a disk at `BIOWEAVER_DATA`.** On an ephemeral filesystem a restart
   loses the index and the run logs, and you re-ingest from scratch.

Long jobs run in the background and the browser polls `/api/jobs/{id}`,
because ingesting 500 pages takes longer than a hosting proxy will hold a
request open.

## Known limits

- The offline extractive generator *selects* sentences, it does not write
  prose. It is there so the app works with no keys; use a real model for the
  story you hand in.
- The offline hash embedder matches vocabulary, not meaning. Paraphrase recall
  is noticeably worse than with a trained embedder, which the synonym probes
  only partly compensate for.
- `MIN_COVERAGE` trades recall against honesty. Raise it and more questions
  get an honest "not in the sources"; lower it and more weakly-related chunks
  reach the model, where the audit's `weak_support` flag is your backstop.
- The crawler's relevance rule is lexical, so it still admits a page that
  mentions the person by name without being substantially about them — a
  treaty article that names them once in passing, say. Raise
  `--min-full-name` for a tighter corpus, at the cost of pages, and use
  `prune --dry-run` to see the effect before committing to it.
- Gutenberg page counts depend on what is in the public domain for your
  subject. A well-documented historical figure has volumes; someone who died
  recently may have none, and the command says so rather than inventing
  pages.
- The stemmer is approximate by design; it exists so "marry" meets "married",
  not to be linguistically correct.
