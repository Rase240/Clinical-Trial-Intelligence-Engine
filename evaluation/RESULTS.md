# Results

Measured on 21 December 2026 on one laptop (Intel i5-12500H, 16 GB of memory, no graphics card used for searching), with 11,370 trials from the 18 December 2026 registry data.

**What is measured:** search, the graph, speed, and behaviour under load.

**What is not measured yet:** everything that needs a Gemini key. That is answer accuracy, how often the right plan is chosen, citation support, total response time, and cost. The code for it is written and tested against a fake Gemini server, but no real call has been made.

## Against the targets

| Metric | Target | Measured |
| --- | --- | --- |
| Top-5 hit rate | 89% | **90.0%**, when the search is given the right plan |
| Answer accuracy | 91% | Not measured |
| Response time | about 2.4 s | Search alone: median 14 ms, 95th percentile 186 ms. With Gemini: not measured |
| Cost per question | under $0.003 | Not measured |

The 90.0% is the best that search can do, because each question comes with its ideal filters. In real use Gemini has to work those out, and some plans will be wrong, so expect the full system to score lower. `ctie evaluate --answers` measures that.

## Search

A question is a hit if a correct trial is among the first five results.

| Kind of question | Count | Vector search alone | This project |
| --- | --- | --- | --- |
| Structured: exact filters | 40 | 62.5% | 100.0% |
| Multi-condition: several filters | 20 | 65.0% | 100.0% |
| Semantic: meaning only | 35 | 71.4% | 71.4% |
| Hybrid: filters and meaning | 35 | 80.0% | 97.1% |
| Multi-trial: compare trials | 20 | 40.0% | 80.0% |
| **All** | **150** | **66.0%** | **90.0%** |

Both columns use the same embeddings. The gain comes from the graph. "Vector search alone" gets only the question, as plain RAG would. "This project" gets the question's filters and search phrase as well.

On the tuning questions the hit rate is 88.3% (103 questions), and on the held-back questions it is 93.6% (47 questions). Two cautions apply. The held-back set is small. It is also not fully clean for exact questions: comparing them with their answer keys is how two bugs were found.

### Are lists complete?

One correct trial in the top five says little when 68 trials match. For the 60 exact questions, the whole result set was compared with an answer key made by separate code from the raw files.

| | Structured | Multi-condition |
| --- | --- | --- |
| Recall | 99.8% | 100.0% |
| Precision | 99.9% | 99.9% |
| Whole set exactly right | 92.5% | 95.0% |

Four of the 60 differ from the key, each by one trial. Two were missed because the sponsor misspelled the condition. One is extra because a broad match let in a trial about something else. The last is a correct trial that the key itself missed, because it uses a brand name. The key was left as it was.

Separately, 300 random combinations of filters were compared with the raw files. 299 gave identical results, over 336,453 matching trials in total. The other differed on babies' ages given in minutes, which round to 0 years.

## Where it fails

Fifteen questions had no correct trial in the top five. Ten of them are semantic. Most ask for one particular trial in very different words, such as "a drink containing live bacteria for a shaking movement disorder" for probiotics in Parkinson's disease. The small embedding model ranks the right trial, but often between 6th and 70th.

The score is also strict. Each question names the trials that count, and other trials that answer it just as well are scored as misses. The true rate is somewhat higher, by an amount that is not known.

### What was tried

Tested on the 62 tuning questions that involve meaning:

| Change | Top-5 hit rate | Decision |
| --- | --- | --- |
| Vectors only | 82.3% | Kept |
| Add keyword search (BM25), low weight | 82.3% | No gain |
| Add keyword search (BM25), equal weight | 77.4% | Worse |
| Re-rank the top 30 with MiniLM | 83.9% | One more question right, for a slow extra step |
| Add the model's suggested query prefix | 82.3% | No gain |

A larger embedding model is the next thing to try.

## Speed and load

| | Measured |
| --- | --- |
| Build the graph | about 7 seconds |
| Embed all chunks | about an hour or more on a laptop processor (estimated from 18 to 22 chunks a second) |
| Start the service | 3 seconds |
| Memory while serving | about 630 MB |
| One request at a time (150 plain and 50 filtered searches) | median 14 ms, 95th percentile 186 ms |
| 16 requests at once | median 86 ms, 95th percentile 525 ms, about 100 requests a second |

Under load, 1,200 requests gave exactly the same results as one at a time. The first load test did not: two threads could receive each other's database rows. That is fixed, and a test covers it.

## How far to trust this

- The questions and written answers were drafted by an AI model from real sampled trials. **No person has reviewed them yet.**
- The questions were written by looking at the trials, so every trial asked about is known to be in the data.
- Answer keys for lists come from code that shares nothing with the search code.
- All of this was run on one laptop, with one snapshot.

## Run it yourself

```
uv run ctie evaluate
uv run ctie evaluate --answers
```

The first needs no key. The second needs `GOOGLE_API_KEY`, and writes every answer and grade to `evaluation/results/` so that you can check the grader.
