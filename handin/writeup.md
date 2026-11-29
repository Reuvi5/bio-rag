# BioWeaver — write-up

Upload pages about any one person. BioWeaver chunks and embeds them, runs the
20 fixed queries, and weaves a biography whose every sentence has to trace back
to a retrieved snippet. If nothing relevant comes back, the answer is
"not in the sources" and the story skips it.

- **Live site:** *(URL here)*
- **Repo:** https://github.com/Reuvi5/bio-rag
- **This run:** `handin/logs/`, story in `handin/story.md`, review in `handin/review.md`

## How it works

**Chunking** is one chunk per paragraph, the way the author wrote it. Paragraphs
under 15 words merge into the next; over 400 they split at sentence boundaries.
No sliding window, no overlap, nothing to tune. 633 corpus pages produced 1,120
chunks.

**Retrieval** is hybrid: cosine similarity over embeddings, plus Okapi BM25,
fused with reciprocal rank fusion. A chunk reaches the model only if it clears
a relevance gate — either embedding similarity above a floor calibrated from
the corpus itself, or a minimum share of the question's content words. The
subject's own name is excluded from gate scoring, because every one of the 20
queries contains it and so does nearly every chunk, so it carries no signal
about whether a chunk answers the question.

**Generation** sends only the retrieved snippets, each wrapped in a
`<snippet id="...">` tag, with the valid IDs listed again at the end of the
message. Every sentence must end with a citation. If no chunk clears the gate,
the pipeline short-circuits to the refusal string without spending a token — so
"not in the sources" is structural, not a behaviour we hope for.

**Logging** writes, for every query: the question, the retrieved chunk IDs with
their scores and which gate admitted them, the exact prompt sent, and the raw
response. API keys are scrubbed by exact value and by shape.

**The audit** labels every sentence `cited`, `weak_support`, `unknown_citation`
or `uncited` using set arithmetic over word stems — no model grades another
model. Because the logged prompt contains the snippet text, `app.cli verify`
reproduces every verdict from the log files alone, with no access to the index.
It reported 0 disagreements on this run.

## What the run showed

| | story | answers |
| --- | --- | --- |
| claims | 33 | 67 |
| traceable | **33 (100%)** | 56 (83.6%) |
| uncited | 0 | 10 |
| invented IDs | 0 | 1 |

Canary: "What did Benjamin Franklin discover about the Gulf Stream?" →
**"not in the sources"**. True of the real Franklin, absent from the corpus
(0 occurrences), correctly declined.

Three things the logs taught me that reading the story would not have:

**A fluent story can be entirely untraceable.** The first run scored a story
trace rate of 0.0 — all 33 claims cited `[doc-id::0001]`, a placeholder copied
out of the prompt's own worked example, which told the model to copy it
exactly. The prose was accurate and well written. Nothing about reading it
suggested a problem. Only the audit caught it, and the fix was to delete the
example and list the real IDs instead.

**A valid citation is not evidence.** One sentence — Franklin "best known for
his contributions to science, particularly in electricity, and for his role in
founding institutions such as the University of Pennsylvania" — cites a real
retrieved chunk. That chunk is about Franklin giving away his salary and
declining an inheritance. The phrase "University of Pennsylvania" appears
nowhere in anything the model was shown. The claim is true of the real Franklin
and came from the model's pretraining; it acquired a citation because the chunk
shared the word "Pennsylvania". Checking that an ID exists would have passed
it. Only checking word overlap against the cited chunk caught it.

**Most "uncited" sentences were not leaks.** Nine of the ten uncited claims had
their key terms present in the snippets the model was shown — Jane, journeyman,
Staten Island, Polly Baker, Raynal, razor. Those are omitted citations on
supported claims, which is a formatting failure, not a fabrication. Reporting
them as hallucinations would have been wrong; the distinction took checking
each one against the prompt in the log.

## Known limitations

**The dense gate is miscalibrated and currently does nothing.** Its floor is
`mean + 3σ` of similarity between random chunk pairs (0.758), but it scores
question-against-chunk pairs, which run lower — max observed 0.696. Zero of 120
retrieved chunks were admitted by it; the lexical and probe gates carried the
whole run. Embeddings still affect ranking through the fusion, but a question
phrased in words the corpus does not use depends entirely on its probe terms.
The fix is to calibrate the baseline on query-to-chunk pairs.

**The support score is crude.** It measures containment of content-word stems,
so a faithful paraphrase scores low and gets flagged alongside genuine drift.
It is a prompt to read the sentence, not a verdict — see the review for how the
11 flagged story sentences split between real paraphrase and empty filler.

**No lexical rule separates a canary from a real question.** I tried to make
the gate do it and measured it across all 20 queries: "how did Franklin feel
about the internet?" scored higher than 8 of the 20 real questions, because the
corpus genuinely contains "quantum" (as "a quantum of satisfaction", 1917
usage) and "tower" and "marvel". An IDF-weighted version was worse — on a small
corpus most terms of a legitimate question are missing too, so it rejected real
questions. I reverted it. What actually catches canaries is the instruction to
refuse plus the audit, not the threshold.

**One source.** The corpus is a single volume, so the subject check judges it
as one work rather than page by page — necessary because 135 of its 633 pages
never say "Franklin", Bruce writing in pronouns. Pages from separate uploads
are still judged individually, which is what stops one person's pages answering
questions about another.

## Running it

```bash
pip install -r requirements.txt
cp .env.example .env          # add OPENAI_API_KEY
python -m app.cli paginate --file books/bruce_franklin_vol1.txt --page-words 300
python -m app.cli ingest
python -m app.cli run --person "Benjamin Franklin" \
  --canary "What did Benjamin Franklin discover about the Gulf Stream?" \
  --canary-terms "gulf stream"
python -m app.cli verify
```

775 tests: `python -m pytest`. The suite runs with no API keys at all, against
an offline hash embedder and a scripted LLM, and its fixture corpus is about an
invented person so that no test can pass on real-world knowledge.

A full run is 21 API calls, about 21k input and 4k output tokens, and the cost
does not grow with corpus size — each query sends `TOP_K` chunks and no more.
