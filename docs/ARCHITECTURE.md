# Architecture

Status: built. Last updated 21 December 2026. Benchmark results are in [RESULTS.md](../evaluation/RESULTS.md).

Numbers marked **measured** come from this project's development laptop, using real ClinicalTrials.gov data. Everything else is an estimate or a target, and says so.

## 1. What the system does

It answers natural-language questions about clinical trials and cites the source record for every claim. Questions come in three kinds, and each needs a different kind of search:

| Question | Needs | Route |
| --- | --- | --- |
| "Phase 3 diabetes trials that are recruiting" | Exact filters | `structured` |
| "Trials of treatments that work like GLP-1 agonists" | Meaning, not exact words | `semantic` |
| "Phase 2 cancer immunotherapy trials, and their eligibility rules" | Exact filters, then meaning | `hybrid` |

## 2. System overview

```mermaid
flowchart LR
    subgraph Offline["Offline: build the knowledge base"]
        API["ClinicalTrials.gov API v2"] --> EX["Extract<br/>pages, retries, throttle"]
        EX --> RAW[("Raw JSON pages")]
        RAW --> TR["Transform<br/>validate, normalise"]
        TR --> DB[("SQLite<br/>source of truth")]
        DB --> CH["Chunk and embed"]
        CH --> VEC[("ChromaDB<br/>vectors")]
        DB --> GB["Build triples"]
        GB --> KG[("Oxigraph<br/>RDF graph")]
    end
    subgraph Online["Online: answer a question"]
        U["User"] --> F["FastAPI"]
        F --> A["LangGraph agent"]
        A <--> LLM["Gemini API"]
        A --> KG
        A --> VEC
        A --> DB
        A --> F
    end
```

**SQLite is the source of truth.** The graph and the vector index are both built from it and can be deleted and rebuilt at any time. All three stores share the NCT ID and a hash of the source record, so any answer can be traced to the record it came from, and a stale index can be detected.

### How one question flows through

1. FastAPI validates the request.
2. Gemini turns the question into a small typed plan: route, filters, and search text.
3. Our code, not Gemini, turns the filters into SPARQL.
4. Depending on the route, the system queries the graph, the vectors, or the graph first and then the vectors, within the trials that fit the hard facts in the plan.
5. The results become a numbered evidence list: `E1`, `E2`, and so on.
6. Gemini writes an answer using only that evidence and cites the numbers.
7. Our code checks every citation. A bad answer gets one retry, then a safe fallback.

## 3. Technology choices

| Choice | Why | Alternative, and when it would win |
| --- | --- | --- |
| **SQLite** for records | No server, transactional, ideal for one writer | PostgreSQL, once several machines write |
| **ChromaDB** for vectors | Embedded, persistent, filters by metadata | pgvector or Qdrant, for many millions of chunks |
| **Oxigraph** (`pyoxigraph`) for RDF | Full SPARQL, fast, persists to disk, no server | Apache Jena or GraphDB, if we need a reasoner or a cluster |
| **LangGraph** for control flow | Branches, retries, timeouts and shared state are explicit and testable | Plain functions, if there were only one route |
| **LangChain** (`langchain-core`, `langchain-google-genai`) | Model wrapper with structured output and token counts | The `google-genai` SDK directly |
| **Gemini 3.5 Flash-Lite** | Fits the cost target; supports structured output | Gemini Helium, for quality at about four times the cost |
| **Local `bge-small-en-v1.5`** embeddings | Free, no rate limit, 6 ms per query (**measured**) | `gemini-embedding-2`, if evaluation shows a quality gap |
| **Pydantic** | One definition for validation, LLM schemas and API docs | Dataclasses, which do not validate |
| **FastAPI** | Async, with OpenAPI docs generated from Pydantic | Flask, for simple synchronous apps |

The full `langchain` package is left out because nothing here uses it. The two LangChain packages above do the work.

### Model note

Many tutorials use Gemini 2.5 Flash. Google has deprecated it and now routes those calls to `gemini-3.5-flash-lite`. The model name is a setting, so changing it needs no code change.

## 4. Data findings that shaped the design

All **measured** on a first sample of 1,985 real interventional studies, unless noted.

| Finding | Design decision |
| --- | --- |
| People write "type 2 diabetes" at least 28 ways | Filter on MeSH terms, not on raw text |
| For recruiting Phase 3 diabetes, the official API returns 124 trials. Exact MeSH matching found 11. Including broader MeSH terms found 101 | Store each study's MeSH ancestors in the graph |
| Several of the 23 missed trials are unrelated (diabetes insipidus is a different disease). Others are real misses, such as the typo "Diabets" | Fall back to the reported condition text when MeSH is missing |
| 7% of studies have no condition MeSH term; 47% have no intervention MeSH term | Drug questions also need semantic search |
| Half of studies have no maximum age | Treat missing as "no stated limit", never as zero |
| 63% of studies contain Markdown escapes, such as `age \> 18` | Clean the text before storing it, or searches and citation quotes would break |
| 97% of eligibility texts mention both inclusion and exclusion | Split them, so an exclusion is never read as a requirement |
| Site counts are very uneven: the median is 1 and the largest is 1,568 | Store distinct countries in the graph, and sites in SQLite |
| The API accepts `pageSize=1001` without an error | Never trust the requested size; count the records received |

### Size against the targets

| | Target | Loaded (**measured**) |
| --- | --- | --- |
| Studies | 10,000 | 11,370 |
| Chunks | about 50,000 | 77,593 |
| Triples | about 150,000 | 447,037 |

Both are above target. Trials turned out to be longer than expected, and the MeSH hierarchy and labels add many triples. Removing them would hit the number and break condition search, so they stay.

## 5. Which trials we load

The registry holds 616,910 studies (**measured**). We load at least 10,000 interventional studies first posted from 2018 onwards, spread evenly across years and five areas: cancer, cardiovascular, diabetes, neurology, and respiratory/autoimmune disease.

**Loaded (measured):** 11,370 unique studies from the registry data of 18 December 2026, with none rejected. That is 260 for each of 45 area and year groups, minus 330 that appeared in more than one group. Within a group, the API returns its most relevant matches first. The download and load took 75 seconds.

A focused set gives each question enough matching trials to be a real test. The cost is that **the system only knows its own snapshot**. Every answer carries the snapshot date, and the README states the coverage.

ClinicalTrials.gov publishes no rate limit that we could find. Third-party sources mention about 50 requests a minute. We send at most one per second, and back off on errors. The whole load takes 47 requests.

## 6. Data model

### SQLite

```mermaid
erDiagram
    INGEST_RUNS ||--o{ STUDIES : "last changed by"
    STUDIES ||--o{ CHUNKS : "split into"
    INGEST_RUNS {
        int run_id PK
        text snapshot_id
        text data_timestamp "registry refresh time"
        text started_at
        text finished_at
        text status "running, succeeded or failed"
        int inserted
        int updated
        int unchanged
        int removed
        int rejected
    }
    STUDIES {
        text nct_id PK
        text title
        text overall_status
        text record_json "normalised study"
        text source_hash
        text last_update_date
        int run_id FK
    }
    CHUNKS {
        text chunk_id PK "NCT ID, section, number"
        text nct_id FK
        text section
        int ordinal
        text text
        text text_hash
    }
```

`text_hash` makes re-runs cheap: unchanged chunks are not embedded again. Records that fail validation are written to a reject file with the reason, not silently dropped.

**Loading is all or nothing.** Raw pages are saved to disk first, then loaded in one transaction, so the database always matches exactly one snapshot. If more than 2% of records are rejected, the API format has probably changed, so the load is cancelled and the old data stays.

### ChromaDB

One collection, `trial_chunks`, using cosine distance.

| Field | Example |
| --- | --- |
| `id` | `NCT07222137:eligibility_exclusion:0` |
| `nct_id`, `section`, `status`, `source_hash`, `text_hash` | Text metadata |
| `phases`, `condition_ids` | List metadata, omitted when empty because Chroma rejects empty lists |

**Two ways to search.** Chroma searches the whole collection in about 12 ms by following links between similar vectors, which is approximate. When filters apply, `VectorStore` compares the query with every vector of the allowed trials instead, using a copy of the vectors in memory (119 MB). That is exact and takes tens of milliseconds. Chroma's own filter took 784 ms on average for the same searches, because it does not suit filters that allow thousands of trials. The copy is saved as `table.npz` beside the collection, and is deleted whenever a vector changes. At millions of chunks it would no longer fit, and a vector database server with proper filtered search would replace it.

The chunk text stays in SQLite only, so there is no second copy that could differ. Comparing `text_hash` shows which chunks changed, so re-indexing embeds only those.

**Chunking.** Each study is split by section: `description`, `eligibility_inclusion`, `eligibility_exclusion`, and `interventions_outcomes`. Criteria that are not under either heading go into a fifth section, `eligibility`, rather than being guessed. Within a section, whole paragraphs and bullets are packed up to 400 tokens. The embedding model ignores anything past 512, so this leaves room for a short header with the study title and section name. The header tells the model what a lone bullet like "HbA1c above 10%" belongs to.

### RDF graph

The full ontology is in [`ontology/ctie.ttl`](../ontology/ctie.ttl).

```mermaid
flowchart LR
    S(["Study<br/>nctId, title, ages,<br/>enrollment, sourceHash"])
    S -->|hasPhase| P(["Phase"])
    S -->|hasStatus| R(["RecruitmentStatus"])
    S -->|studiesCondition| C(["Condition<br/>as reported"])
    S -->|conditionConcept| M(["MeSH concept"])
    S -->|conditionAncestor| M
    S -->|usesIntervention| I(["Intervention<br/>as reported"])
    I -->|interventionType| IT(["InterventionType"])
    S -->|interventionConcept| M
    S -->|interventionAncestor| M
    S -->|leadSponsor| O(["Organization"])
    S -->|hasSiteIn| CO(["Country"])
```

A **triple** is one fact as subject, predicate, object: `NCT07222137 → hasPhase → Phase 3`. This SPARQL finds recruiting Phase 3 diabetes trials. `D003920` is the MeSH ID for Diabetes Mellitus, and `|` means "either relationship":

```sparql
PREFIX ct:   <https://github.com/Rase240/Clinical-Trial-Intelligence-Engine/ontology#>
PREFIX mesh: <http://id.nlm.nih.gov/mesh/>

SELECT DISTINCT ?nctId WHERE {
  ?study a ct:Study ;
         ct:nctId ?nctId ;
         ct:hasPhase ct:phase-PHASE3 ;
         ct:hasStatus ct:status-RECRUITING ;
         (ct:conditionConcept | ct:conditionAncestor) mesh:D003920 .
}
```

### Keeping the stores in step

The graph and the vector index each store a fingerprint of the data they were built from. It is written last, so a half-finished build has none. At startup the service compares both with SQLite, and refuses to search if they differ.

### Matching names to the graph

People write "T2D" and the graph says "Diabetes Mellitus, Type 2". The link is learned from the data:

1. **Label:** the words match a MeSH label, in any order.
2. **Alias:** at least 60% of the studies that use this wording carry the same MeSH term. Names such as "chronic kidney disease (ckd)" also teach abbreviations.
3. **Text:** no MeSH term fits, so the sponsor's own wording is searched.
4. **None:** nothing matches. The name is then searched by meaning, and the answer says so.

For studies with no condition MeSH term, the sponsor's wording is checked as well, using well-supported aliases. Where a study has a MeSH term, that term is trusted over the wording.

## 7. The agent

```mermaid
flowchart TD
    START([Question]) --> PLAN["plan<br/>Gemini fills a typed plan"]
    PLAN -->|out of scope| DECLINE["decline<br/>explain what is covered"]
    PLAN -->|semantic| VEC["vector_search<br/>only inside matching trials, if there are filters"]
    PLAN -->|structured or hybrid| GRAPH["graph_search<br/>match names, then SPARQL built by our code"]
    GRAPH -->|nothing to search| NONE["no_results<br/>say so, list the filters used"]
    GRAPH -->|structured| LIST["list_trials<br/>written by our code"]
    GRAPH -->|hybrid| VEC
    VEC --> GEN["generate<br/>Gemini answers, then quotes are checked"]
    VEC -->|Gemini is down| SAFE
    GEN -->|valid| FIN["finish"]
    GEN -->|invalid, first time| GEN
    GEN -->|invalid again, or Gemini is down| SAFE["evidence_only<br/>return sources, no prose"]
    DECLINE --> DONE([Answer])
    NONE --> DONE
    LIST --> DONE
    FIN --> DONE
    SAFE --> DONE
```

Key decisions:

- **Gemini never writes SPARQL.** It fills in a typed form and our code builds the query. This rules out invalid queries and query injection, and makes routing easy to test.
- **The database does the counting.** Totals come from SPARQL. Language models count unreliably.
- **Simple lists skip the second Gemini call.** "List recruiting Phase 3 trials" is formatted from the graph directly, which is cheaper, faster, and cannot be hallucinated.
- **Facts are never loosened; names are.** A phase, status or country is a fact, so every trial used in an answer has to match it. The name of a condition or treatment is Gemini's guess at the sponsor's wording, and one wrong guess would hide the right trial. So questions about meaning are searched without the names, and the search text carries them instead. There is one exception: if the names match four trials or fewer, those trials are searched on their own as well, because search by meaning is poor at rare names such as `AZD1390`. If no trial matches every filter, the answer says so.
- **Several searches are merged by position.** The same trials are searched with three texts: Gemini's short phrase, the user's own words, and one sentence that Gemini writes in the medical language of a trial record. The lists are combined with reciprocal rank fusion, where a passage scores 1 / (60 + position) in each list. It needs no tuning and no comparison of raw similarity scores. Lists and counts never use this; they come only from the graph.
- **Trial text is treated as data.** Sponsors write it, so it could contain text that looks like instructions. The prompt separates evidence from instructions, and the citation check is ordinary code that such text cannot influence.

### Plan schema

```python
class QueryPlan(BaseModel):
    route: Literal["structured", "semantic", "hybrid", "out_of_scope"]
    filters: TrialFilters
    semantic_query: str | None = None
    record_text: str | None = None  # the question in the words a sponsor would use
```

`TrialFilters` holds trial numbers, conditions, interventions and their types, phases, statuses, countries, sponsors, age range, sex, minimum enrollment, and start years. The full definition is in [`filters.py`](../src/ctie/retrieval/filters.py).

### How citations are checked

Gemini returns a list of claims. Each claim carries evidence IDs and a short supporting quote. Our code then confirms that:

1. every cited ID was in the evidence we sent;
2. the quote really appears in that evidence;
3. every claim has at least one citation;
4. the quote has at least 8 characters, so that it can support something.

This proves the quote is real. It does **not** prove the claim follows from the quote, so the evaluation measures that separately.

Differences in capitals, spacing, and the style of quotes and dashes are ignored. Differences in wording are not.

### When things fail

| Failure | Response |
| --- | --- |
| Gemini times out or is rate-limited | Retry with backoff, then return the sources without prose |
| The plan fails validation | One retry with the error included, then fall back to semantic search |
| A condition or treatment is not in the graph | Search for it by meaning, and say so |
| A data store is missing at startup | `/health/ready` returns 503 and names it |

## 8. API

| Method and path | Purpose | Main responses |
| --- | --- | --- |
| `POST /v1/search` | Filters, search text, or both. Makes no Gemini call | 200, 422 |
| `POST /v1/ask` | Natural-language question to cited answer | 200, 422, 503 |
| `GET /v1/trials/{nct_id}` | One full record | 200, 404, 422 |
| `GET /health/live` | Is the process running? | 200 |
| `GET /health/ready` | Are all data stores loaded? | 200, 503 |

`/docs` serves the Swagger page. An illustrative `/v1/ask` exchange (invented values, showing shape only):

```json
{ "question": "Which Phase 3 type 1 diabetes trials are recruiting children?" }
```

```json
{
  "answer": "One matching trial accepts children. [E1]",
  "outcome": "answered",
  "route": "hybrid",
  "applied_filters": { "conditions": ["Diabetes Mellitus, Type 1"], "phases": ["PHASE3"] },
  "matched_terms": [],
  "total_matches": 1,
  "citations": [
    {
      "evidence_id": "E1",
      "nct_id": "NCT00000000",
      "title": "An example trial",
      "section": "eligibility_inclusion",
      "quote": "Age 8 to 17 years",
      "url": "https://clinicaltrials.gov/study/NCT00000000"
    }
  ],
  "notes": [],
  "snapshot_date": "2026-12-18",
  "usage": { "latency_ms": 0, "llm_calls": 2, "input_tokens": 0, "output_tokens": 0, "estimated_cost_usd": 0 },
  "request_id": "…"
}
```

`outcome` is one of `answered`, `no_results`, `insufficient_evidence`, `evidence_only`, or `out_of_scope`, so a client never has to guess from the prose. Errors share one JSON shape and never include stack traces or keys. Questions can contain health details, so their text is not logged.

## 9. Project structure

```text
├── ontology/ctie.ttl         RDF ontology
├── src/ctie/
│   ├── config.py             settings from environment variables
│   ├── models.py             shared Pydantic models
│   ├── ingest/               API client, snapshot, transform, pipeline
│   ├── stores/               sqlite.py, vectors.py, graph.py
│   ├── retrieval/            chunking, embeddings, filters, concept lookup, search
│   ├── agent/                schemas, prompts, Gemini client, citation check, graph
│   ├── api/                  FastAPI app and schemas
│   ├── evaluation/           answer keys, metrics, runners
│   └── cli.py                ingest, index, search, ask, serve, evaluate
├── evaluation/               benchmark questions and results
├── tests/                    unit and integration tests
├── docs/
├── data/                     generated, not committed
├── Dockerfile
├── compose.yaml
├── .env.example
└── pyproject.toml            plus a lock file with exact versions
```

Imports point one way: `api → agent → retrieval → stores`. Lower layers never import higher ones.

## 10. Evaluation

150 questions: 40 structured, 35 semantic, 35 hybrid, 20 multi-condition, 20 needing several trials.

| Metric | How it is measured | Target |
| --- | --- | --- |
| Top-5 hit rate | Share of questions with a correct trial in the first five results | 89% |
| Answer accuracy | Exact comparison for lists and counts; graded against a written answer key otherwise | 91% |
| Citation correctness | Share of citations that support their claim | Report it |
| Latency | Mean, median and 95th percentile of real calls | about 2.4 s |
| Cost per query | Actual token counts × published prices | under $0.003 |

**Keeping it honest**

- Answer keys for structured questions come from plain Python over the raw JSON, never from our own SPARQL. Otherwise the system would be marking its own homework. An early test here "passed" by matching zero trials against zero, so every question must also have a non-empty answer, apart from a few deliberate "no results" ones.
- The questions and written answer keys were drafted by an AI model from sampled trials. They still need a person's review.
- A third of the questions are held back and not used for tuning.
- A different, stronger model grades written answers. A person should check a sample of its grades.
- Top-5 hit rate is generous when hundreds of trials match, so precision and recall are reported next to it.
- Results below target are published as they are.

### Cost estimate

Using published prices, with 900 input and 120 output tokens for planning, and 3,500 and 350 for answering:

| Model | Per query | If the answer is retried |
| --- | --- | --- |
| `gemini-3.5-flash-lite` (chosen) | $0.0025 | $0.0044 |
| `gemini-3.1-flash-lite` (may shut down from May 2027) | $0.0018 | $0.0032 |
| `gemini-helium` | $0.0101 | $0.0180 |

The chosen model leaves little room, so evidence length is capped and simple lists skip the second call. These token counts were assumptions made before building. **Measured** over 150 questions, the mean cost was $0.0017: about $0.0004 for a list and about $0.0026 for a written answer.

## 11. Early experiments

These were run before building, to check that the design could work.

| Assumption | Result (**measured**) |
| --- | --- |
| Chroma handles our size | 57,000 synthetic vectors inserted in 23 s |
| Hybrid search is quick enough | Median 53 to 179 ms when limited to 5 to 5,000 trials, with at least 99% of the exact top 10 found |
| Local embedding is practical | About 20 chunks a second on a laptop processor |
| The packages work together | Yes, with `tenacity` 9.1.4. The newest version, 9.2.1, conflicts with ChromaDB and `google-genai` |

## 12. What testing changed

| Found | Cause | Fix |
| --- | --- | --- |
| A search for one drug returned 807 trials instead of 47 | All arms called "Placebo" shared one graph entity, and one of them listed the drug as another name | The other names are now part of the entity's identity |
| Searching for "cancer" took 35 seconds | Oxigraph paired every study with every matching name before filtering | An inner `SELECT` looks the names up first, which takes about 0.1 seconds |
| Breast cancer trials without MeSH terms were missed | Only the exact search words were compared with the sponsor's wording | Well-supported aliases are compared too |
| Under load, a request could receive another request's rows | Threads shared a SQLite connection, and Python reuses prepared statements | Reads take turns behind a lock, and a test covers it |
| The container could not download its model | The file system is read-only and the download needs a cache folder | The cache now lives in the temporary folder |
| The right trial was often missing when Gemini chose the filters | It gave a condition or treatment a slightly wrong name, and the filter removed the trial | Do not filter by those names when searching by meaning |
| Everyday words missed the right trial | A question says "faster recovery programme" where a record says "enhanced recovery after surgery" | Gemini also writes the question in medical words, in the same call as the plan |
| Gemini had the right trial but said the evidence was not enough | It saw the passages closest in meaning, not the main outcomes or the aim | Every trial found now comes with its official title, main outcomes and a short summary |
| Merging made the search step more than twice as slow | The same trial filter was applied once for each wording | Both wordings now go to the database in one query |
| Searching within filtered trials took most of a second | Chroma checks a long list of allowed trials slowly | Those searches compare vectors in memory instead, which is also exact |
| A Google outage counted as a wrong answer in the benchmark | A failed call looked the same as a bad answer | Those questions are left out and asked again on the next run |
| 85 pieces of stored text still contained codes such as `&lt;` | Some records were escaped more than once | Unescaping repeats until nothing changes |

## 13. Known limits

- It covers a snapshot of selected trials, not the live registry.
- MeSH terms are assigned by the registry and can be missing or wrong.
- It is slower than its target: about 5 seconds on average, most of it spent waiting for Gemini.
- Embedded SQLite, Chroma and Oxigraph suit one machine. At a million trials, the likely changes are PostgreSQL, a vector database server, a graph server, and queued indexing.
- It is a research and learning tool. It does not give medical advice or decide whether someone is eligible for a trial.

## Sources

- [ClinicalTrials.gov API](https://clinicaltrials.gov/data-api/api)
- [Gemini models](https://ai.google.dev/gemini-api/docs/models), [pricing](https://ai.google.dev/gemini-api/docs/pricing), [deprecations](https://ai.google.dev/gemini-api/docs/deprecations), [structured output](https://ai.google.dev/gemini-api/docs/structured-output)
- [LangGraph graph API](https://docs.langchain.com/oss/python/langgraph/graph-api) and [fault tolerance](https://docs.langchain.com/oss/python/langgraph/fault-tolerance)
- [LangChain Gemini integration](https://docs.langchain.com/oss/python/integrations/chat/google_generative_ai)
- [Chroma metadata filtering](https://docs.trychroma.com/docs/querying-collections/metadata-filtering) and [collection settings](https://docs.trychroma.com/docs/collections/configure)
- [pyoxigraph store](https://pyoxigraph.readthedocs.io/en/stable/store.html)
