# Clinical Trial Intelligence Engine

[![Checks](https://github.com/Rase240/Clinical-Trial-Intelligence-Engine/actions/workflows/checks.yml/badge.svg)](https://github.com/Rase240/Clinical-Trial-Intelligence-Engine/actions/workflows/checks.yml)

Ask questions about clinical trials in plain language and get answers that cite their sources.

Some questions need exact filters ("recruiting Phase 3 asthma trials in Spain"). Others are about meaning ("trials that help people feel less afraid of falling"). Many are both. This project answers the first kind with a knowledge graph, the second with vector search, and the third by combining them. Every sentence that Gemini writes must carry a quote, and ordinary code checks that the quote really is in the trial record.

It is a research and learning tool. It does not give medical advice, and it searches a snapshot of selected trials, not the live registry.

## How it works

```mermaid
flowchart LR
    CT[ClinicalTrials.gov API] --> RAW[Raw files] --> DB[(SQLite<br/>11,370 trials)]
    DB --> KG[(Oxigraph<br/>447,037 triples)]
    DB --> VEC[(ChromaDB<br/>77,593 chunks)]
    Q([Question]) --> PLAN[Gemini fills in<br/>a typed plan]
    PLAN --> KG
    PLAN --> VEC
    KG --> GEN[Gemini answers<br/>from the evidence]
    VEC --> GEN
    GEN --> CHECK{Are the<br/>quotes real?}
    CHECK -->|yes| A([Cited answer])
    CHECK -->|no, twice| S([Sources only])
```

- **Exact questions** are compiled to SPARQL by this project's code. Gemini never writes a query, and lists and counts are never written by a model.
- **Questions about meaning** use embeddings that are computed locally (`bge-small-en-v1.5`).
- **Failure is planned for.** If Gemini is unavailable, or its quotes fail the check twice, you get the matching sources without generated text.

The reasons behind each choice are in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Results

The whole system, with `gemini-3.5-flash-lite`, on 150 benchmark questions (22 December 2026):

| | Target | Measured |
| --- | --- | --- |
| Top-5 hit rate | 89% | 92.7% |
| Answer accuracy | 91% | between 44.7% and 88.7%, with 66 answers still to be graded |
| Mean response time | about 2.4 s | 7.34 s |
| Mean cost per question | under $0.003 | $0.0017 |

The hit rate and cost targets are met; accuracy and speed are not. On the 47 held-back questions the hit rate is 95.7%. Most of the time is spent waiting for Gemini, whose speed changes from day to day: on 21 December the previous version took 4.94 s on average. Questions with exact answers do best: 54 of 60 are exactly right. The slow and difficult part is questions about meaning.

To see what the graph adds, this is search on its own, with the right filters given:

| Kind of question | Vector search alone | This project |
| --- | --- | --- |
| Exact filters | 62.5% | 100.0% |
| Several filters | 65.0% | 100.0% |
| Meaning only | 71.4% | 71.4% |
| Filters and meaning | 80.0% | 97.1% |
| Comparing trials | 40.0% | 80.0% |
| **All** | **66.0%** | **90.0%** |

A single search takes 14 ms at the median on a laptop.

The benchmark questions were drafted by an AI model and still need a person's review. [RESULTS.md](evaluation/RESULTS.md) has the method, the failures, and what was tried.

## Run it

You need Python 3.12 and [uv](https://docs.astral.sh/uv/).

```
uv sync
uv run ctie ingest
uv run ctie index
```

`ingest` downloads about 11,000 trials and takes a few minutes. `index` builds the graph in seconds and then embeds about 78,000 chunks, which takes one to two hours on a laptop processor. You can stop it and run it again: it carries on where it stopped.

Search works without an API key:

```
uv run ctie search "fear of falling" --condition "Parkinson Disease"
uv run ctie search --condition asthma --phase PHASE3 --status RECRUITING --country Spain
```

To ask questions, copy `.env.example` to `.env` and add a [Gemini API key](https://aistudio.google.com/apikey). Git ignores `.env`.

```
uv run ctie ask "Which Phase 3 asthma trials are recruiting in Spain?"
```

### The web service

```
uv run ctie serve
```

Open http://127.0.0.1:8000/docs for interactive documentation.

| Endpoint | What it does | Needs a key |
| --- | --- | --- |
| `POST /v1/ask` | Answers a question, with citations | Yes |
| `POST /v1/search` | Finds trials by filters, meaning, or both | No |
| `GET /v1/trials/{nct_id}` | Returns one trial | No |
| `GET /health/live`, `GET /health/ready` | Is it running, and is it ready to search? | No |

There is no sign-in or rate limit, so it listens only on your own computer by default. Add both before you put it on the internet.

### Docker

```
docker compose build
docker compose run --rm api ingest
docker compose run --rm api index
docker compose up -d
```

The data lives in a Docker volume. The container runs as an ordinary user with a read-only file system, and reads your key from `.env` when it starts. The key is never copied into the image.

If you have already built the data outside Docker, copy it in and skip `ingest` and `index`:

```
docker compose run --rm --user root --cap-add CHOWN --cap-add DAC_OVERRIDE -v ./data:/from:ro --entrypoint sh api -c "cp -r /from/. /app/data && chown -R app:app /app/data"
```

## Examples

This is real output, shortened:

```
$ ctie search --condition asthma --phase PHASE3 --status RECRUITING --country Spain
"asthma" matched by label: Asthma
"Spain" matched by text: names only
3 trials pass the filters
NCT06023589  RECRUITING  A Study to Investigate the Efficacy and Safety of Tezepelumab ...
NCT05776927  RECRUITING  A Study to Evaluate the Efficacy and Safety of QVM149 ...
NCT04898283  RECRUITING  Efficacy and Safety Evaluation of the Treatment of Allergy ...
```

```
$ curl -X POST localhost:8000/v1/search -H "content-type: application/json" \
    -d '{"query": "reducing the fear of falling", "limit": 1,
         "filters": {"conditions": ["Parkinson Disease"], "statuses": ["COMPLETED"]}}'
{
  "total_matches": 392,
  "matched_terms": [{"term": "Parkinson Disease", "method": "label", "concept_id": "D010300", ...}],
  "trials": [{
    "nct_id": "NCT07495462",
    "title": "Effect of Motor Imagery Added to Rehabilitation on Balance and Kinesiophobia ...",
    "url": "https://clinicaltrials.gov/study/NCT07495462",
    "passages": [{"section": "description", "similarity": 0.735, "text": "..."}]
  }],
  "snapshot_date": "2026-12-18"
}
```

## Evaluation

[`evaluation/questions.jsonl`](evaluation/questions.jsonl) holds 150 questions of five kinds.

```
uv run ctie evaluate              # search only: free, no key needed
uv run ctie evaluate --answers    # the whole system, graded by a second model
```

The second command calls Gemini about 350 times. Results are saved as it goes, so you can stop and carry on. Google limits how fast free keys may be used, so add `--pause 15` if you have one. It also limits the grading model to about 20 free requests a day, so run the command again on later days to finish the grades.

## Development

```
uv run pytest
uv run ruff check
uv run mypy
```

GitHub runs the same checks on every push. The tests use a stand-in for the search model and for Gemini, so they need no key and no data.

| Folder | What is in it |
| --- | --- |
| `src/ctie/ingest` | Download, snapshot, clean, load |
| `src/ctie/stores` | SQLite, the RDF graph, the vector index |
| `src/ctie/retrieval` | Chunking, embeddings, filters, name matching, search |
| `src/ctie/agent` | The LangGraph agent, prompts, and the citation check |
| `src/ctie/api` | The FastAPI service |
| `src/ctie/evaluation` | Answer keys and metrics |
| `ontology` | The vocabulary of the graph |

## Limits

- It knows 11,370 selected interventional trials, not the whole registry.
- Condition search depends on MeSH terms from the registry, with the sponsor's own wording as a backup. Misspelled conditions can be missed.
- The citation check proves that a quote is real. It does not prove that the claim follows from it.
- It cannot sort or do arithmetic, such as "the five largest trials".

## Data

Trial records come from [ClinicalTrials.gov](https://clinicaltrials.gov), a service of the U.S. National Library of Medicine.
