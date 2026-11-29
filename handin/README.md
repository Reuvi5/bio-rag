# Handin

Everything the brief asks for, from run
`2026-11-29T02-32-15Z-benjamin-franklin`.

| # | Deliverable | Where |
| --- | --- | --- |
| 1 | Live site | *(URL here)* |
| 2 | Repo, keys not in it | https://github.com/Reuvi5/bio-rag |
| 3 | The generated story | [`story.md`](story.md) |
| 4 | Logs + review | [`logs/`](logs/) and [`review.md`](review.md) |
| 5 | Write-up | [`writeup.md`](writeup.md) |

## The run

Corpus: W. C. Bruce, *Benjamin Franklin, Self-Revealed*, vol. I (1917), public
domain, from the Internet Archive's Cornell scan — 633 pages, 1,120 chunks.
Embeddings `text-embedding-3-small`; generation `gpt-4o-mini`.

| | story | answers |
| --- | --- | --- |
| claims | 33 | 67 |
| traceable to a retrieved chunk | **33 (100%)** | 56 (83.6%) |
| uncited | 0 | 10 |
| citing an ID never retrieved | 0 | 1 |

Canary: *"What did Benjamin Franklin discover about the Gulf Stream?"* →
**"not in the sources"**. True of the real Franklin, 0 occurrences in the
corpus.

## The logs

| file | what it holds |
| --- | --- |
| `run.json` | settings, gate thresholds, corpus stats, every summary count |
| `queries.jsonl` | one record per query: question, retrieved chunk IDs with scores and the gate that admitted each, the exact prompt sent, the raw response, the per-query audit |
| `story.json` | the story prompt and response |
| `story.md` | the story as generated |
| `audit.md` | the sentence-level audit |
| `canary.json` | the canary question, answer and corpus term counts |

To re-derive every verdict from these files alone, with no access to the index:

```bash
python -m app.cli verify --run 2026-11-29T02-32-15Z-benjamin-franklin
```

It reported **0 records disagreeing with the stored audit**.
