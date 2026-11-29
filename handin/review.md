# Log review

Run `2026-11-29T02-32-15Z-benjamin-franklin`.

Corpus: W. C. Bruce, *Benjamin Franklin, Self-Revealed*, vol. I (1917), public
domain — 633 pages, 1,120 chunks, 185,086 words, one source.
Embeddings `openai/text-embedding-3-small` (1536d); generation `openai/gpt-4o-mini`.

Everything below is re-derivable with `python -m app.cli verify`, which reads
only the files in `logs/` and never touches the index. On this run it reported
**0 records disagreeing with the stored audit**.

## How a sentence is judged

The audit is string and set arithmetic, not a second model grading the first.
Each sentence of each answer gets exactly one of:

| status | meaning |
| --- | --- |
| `cited` | carries a chunk ID that was actually retrieved, and the sentence's content words overlap that chunk |
| `weak_support` | the cited ID is real, but under 35% of the sentence's content words appear in it |
| `unknown_citation` | cites an ID that was never retrieved — a fabricated reference |
| `uncited` | asserts a fact and cites nothing |

The support score is containment: the share of the sentence's content-word
stems that appear in the chunk it cites. It is deliberately crude, and the
section "Where the metric misleads" below says where that shows.

## Headline numbers

| | story | the 20 answers |
| --- | --- | --- |
| claims | 33 | 67 |
| traceable to a retrieved chunk | **33 (100%)** | 56 (83.6%) |
| uncited | 0 | 10 |
| citing an ID never retrieved | 0 | 1 |
| weak support | 11 | 12 |

Canary: *"What did Benjamin Franklin discover about the Gulf Stream?"* →
**"not in the sources"**. The phrase "gulf stream" occurs 0 times in the
corpus, and Franklin did chart and name it, so this is a true fact absent from
the sources and the system declined it correctly.

## Finding 1 — the story is fully traceable, after a fix

Every one of the 33 story claims carries a real retrieved chunk ID.

This was not true an hour earlier. The previous run scored a story trace rate
of **0.0**, with all 33 claims flagged `unknown_citation`, because every
citation read `[doc-id::0001]`. That string came from the prompt itself: rule 2
ended "in square brackets, copied exactly: `[doc-id::0007]`", and the model
copied it exactly. The prose was fluent and the facts were true, so nothing in
the story revealed the problem. Only the audit did.

The fix removed the example and appended the real IDs to the user message under
"Valid citation ids", giving the model something true to copy. A regression
test now fails if any bracketed example ID reappears in the system prompt.

## Finding 2 — "uncited" mostly means an omitted citation, not a leak

The assignment asks for anything coming from training data rather than the
sources. Ten answer sentences were flagged `uncited`. Checking each claim's key
terms against the exact prompt the model was shown:

| query | uncited claim | key terms present in the snippets shown? |
| --- | --- | --- |
| q04 | a sister named Jane | `Jane` ✓ |
| q06 | journeyman printer at about twenty-one | `journeyman` ✓ `twenty-one` ✓ `printer` ✓ |
| q07 | the swimming story | `swim` ✓ `kite` ✓ |
| q08 | canoe capsizing near Staten Island | `Staten Island` ✓ `canoe` ✓ |
| q09 | Polly Baker, told to Abbé Raynal | `Polly Baker` ✓ `Raynal` ✓ |
| q19 | shaving himself | `razor` ✓ `barber` ✓ `shav` ✓ |

So these are **citation omissions, not fabrications**. The model had the
material in front of it and wrote a true sentence without attaching the ID.
That is a formatting failure against rule 2, and it costs the trace rate, but
nothing was invented.

## Finding 3 — one genuine training-data leak

The exception is q16, and the same claim in the story:

> Franklin is best known for his contributions to science, particularly in
> electricity, and for his role in founding institutions such as the University
> of Pennsylvania `[...f36a98e8::0000]`

Flagged `weak_support`, support 0.25. The citation is a real retrieved chunk,
and the claim is true of the real Franklin. But that chunk is about his
generosity with money:

> His salary as President of Pennsylvania was all given or bequeathed by him to
> public objects. The small sums, to which he became entitled as one of the next
> of kin of his father and his cousin, Mrs. Fisher, of Wellingborough, England,
> he relinquished to members of the family connection who needed them more than
> he did.

No electricity, no university. Across every snippet shown for q16, the string
"University of Pennsylvania" does not occur at all; "Pennsylvania" appears only
as "Clerkship of the Pennsylvania Assembly" and "a Pennsylvania Quaker".

This is the failure the brief is really about. The model knew the fact from
pretraining, attached a valid ID to a chunk that happened to share one word,
and produced a sentence that is true, confidently cited, and unsupported. A
checker that only verified "does this ID exist in the retrieved set" would have
passed it. Only the content-overlap score caught it.

## Finding 4 — one false refusal

q02 answered that the snippets say nothing about where Franklin's parents came
from or what they did. The snippets for q02 contain both `Folger` and
`Nantucket`. The material was there and the model declined it.

Separately, it declined in its own prose rather than the exact string rule 4
requires, so the audit counted two assertions instead of one refusal. That
inflates the uncited count by two of the ten.

## Finding 5 — the dense gate contributed nothing

Of 120 retrieved chunk records, the gate that admitted them was:

| gate | chunks |
| --- | --- |
| lexical (term coverage) | 47 |
| probe (per-query probe terms) | 73 |
| dense (embedding similarity) | **0** |

Dense scores ran min 0.182, median 0.349, max 0.696 against an effective floor
of **0.758**, so nothing cleared it.

The cause is a calibration error. The floor is `baseline.mean + 3 × baseline.std`,
where the baseline is sampled from random **chunk-to-chunk** pairs
(mean 0.374, std 0.128, n=3,994). But the gate scores **query-to-chunk** pairs,
and a short question against a long passage of 1917 prose scores systematically
lower than two passages against each other. The floor is calibrated on the
wrong distribution.

Retrieval still worked — all 20 queries returned 6 chunks — because the lexical
and probe gates carried it, and the embeddings still affect *ranking* through
the reciprocal-rank fusion. But semantic matching is currently gating nothing,
which means a question phrased in words the corpus does not use depends
entirely on its probe terms.

## Where the metric misleads

The 11 `weak_support` story sentences are not one kind of problem. Sorting by
what they actually are:

**Genuine paraphrase** — the claim is supported, the model chose different
words. Containment has no way to see this.

> They had three children together, and Franklin expressed a deep bond with his
> daughter, who lived with him and was a comfort in his later years (0.33)

**Connective filler** — abstract summarising sentences, usually last in a
section, asserting a mood rather than a fact. These score lowest, and the
prompt already forbids them.

> His character was marked by a blend of practicality and philosophical
> reflection, which guided his interactions with others (0.00)

> Despite these adventures, he often approached life with a sense of humor and
> resilience (0.12)

A low score is therefore a flag to read the sentence, not a verdict. It is
reliable in the direction that matters — a sentence with real support rarely
scores 0.00 — but a human still has to separate paraphrase from filler, which
is what this review is.

## Verdict

The story meets the brief: 33 of 33 claims trace to a retrieved chunk, nothing
cites an invented ID, and the canary is declined. One claim (Finding 3) is a
real training-data leak that survived into the story with a valid-looking
citation and should be cut. The answers are weaker at 83.6%, almost entirely
through missing citations on supported claims rather than invention.

Ranked by what I would fix next:

1. **Recalibrate the dense floor on query-to-chunk pairs** (Finding 5). It is
   dead weight as it stands.
2. **Cut the summarising sentence from each section.** The prompt forbids it
   and the model writes one anyway; the audit flags them reliably at ≤ 0.12.
3. **Enforce the refusal string** so a prose refusal is not counted as two
   uncited assertions (Finding 4).
