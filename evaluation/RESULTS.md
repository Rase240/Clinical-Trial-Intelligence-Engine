# Results

Measured on 21 December 2026 on one laptop (Intel i5-12500H, 16 GB of memory, no graphics card used for searching), with 11,370 trials from the 18 December 2026 registry data.

Two things were measured separately: search on its own, with the right filters given, and the whole system, where Gemini has to work out the filters and write the answer.

**Not finished:** 65 of the 90 written answers have no grade yet. The grading model allows 20 free requests a day, so accuracy is given as a range.

## Against the targets

| Metric | Target | Measured |
| --- | --- | --- |
| Top-5 hit rate | 89% | **87.3%**: just missed |
| Answer accuracy | 91% | **Between 46.0% and 89.3%**: missed, whatever the last 65 grades are |
| Response time | about 2.4 s | **4.94 s** on average, median 4.70 s: missed |
| Cost per question | under $0.003 | **$0.0014**: met |

These are for the whole system with `gemini-3.5-flash-lite`, on all 150 questions. The system has changed since: see [After this run](#after-this-run).

## The whole system

| Kind of question | Count | Top-5 hit rate, first version | Top-5 hit rate now | Mean time now | Cost now |
| --- | --- | --- | --- | --- | --- |
| Structured: exact filters | 40 | 100.0% | 100.0% | 1.90 s | $0.0003 |
| Multi-condition: several filters | 20 | 100.0% | 100.0% | 1.63 s | $0.0004 |
| Semantic: meaning only | 35 | 58.8% | 71.4% | 6.21 s | $0.0019 |
| Hybrid: filters and meaning | 35 | 74.3% | 91.4% | 7.07 s | $0.0021 |
| Multi-trial: compare trials | 20 | 70.0% | 70.0% | 8.38 s | $0.0025 |
| **All** | **150** | **80.5%** | **87.3%** | **4.94 s** | **$0.0014** |

The first version is scored on 149 questions, because a Google error spoiled one.

The hit rate is 86.4% on the 103 tuning questions and 89.4% on the 47 held-back ones.

### What changed between the versions

The first full run showed that Gemini often put a condition or treatment into the filters under a slightly wrong name. That hid the right trial completely.

- **Names became a hint, not a wall.** Each question with a name in its filters was searched twice: with every filter, and with only the hard facts such as phase, status and country. Each search used both Gemini's phrase and the user's own words, and the lists were merged.
- **Clearer instructions for lists.** Questions such as "Which trials study X?" were sometimes answered with a few examples instead of the full list. All 60 exact questions now take the right route; before, 57 did.

On the 62 tuning questions about meaning, with the same plans, one search found 61.3%, two found 74.2%, and all four found 79.0%.

### Accuracy so far

- **The 60 exact questions** are graded by code, not by a model: 56 are exactly right, up from 53. The other four are each wrong by one trial.
- **Of the 90 written questions,** 12 got "the evidence is not enough" and count as wrong. The other 78 need the grading model. It has graded 13, and accepted all 13. That sample is small, and it is simply the first ones in the file, all about meaning, so it says little about the rest.
- **Quotes:** in those 13 answers, 19 of 24 claims were judged to be supported by their quotes. That is a weak point, although the sample is small. Every quote is real, because code checks that. The other 5 claims were judged to go further than their quote.
- **Right route chosen:** 83.3%. Nearly all the misses are questions about meaning where Gemini added a filter as well. That is not always harmful, because the names were only a hint.

### Why it is slow

Gemini takes most of the time. In ten answers timed step by step, planning took 1 to 4 seconds and writing took 2 to 6. Gemini's speed also changes during the day, and the first version's run was in the early morning (mean 2.86 s) while most written answers here were made in the afternoon. The two times are therefore not a fair comparison.

The merged search is responsible for part of it. It took about 1.1 s on average. Sending both wordings to the database together brought that down to 0.7 s with identical results, but that came after this run, so the times above do not include it.

### After this run

The missed targets led to three changes: Gemini also writes each question in medical words, guessed names no longer limit a search by meaning, and every trial found comes with its aim and main outcomes. They have been checked only on the 62 tuning questions about meaning, with real Gemini answers:

| | This run | After the changes |
| --- | --- | --- |
| Right trial in the top five | 48 (77.4%) | 53 (85.5%) |
| Answered "the evidence is not enough" | 9 | 3 |

The search method was chosen by comparing several on these same questions, so expect somewhat less elsewhere. The new answers have not been graded. Of the 41 tuning questions with exact answers, 37 were exactly right against 38 before. The difference is one extra trial in one answer.

Search is also faster. On the same tuning questions, everything except Gemini now takes 0.53 s on average, down from 1.02 s just before. Searching within filtered trials was the slow part: comparing vectors in memory replaced Chroma's own filter, and the two filter lookups now run at the same time. The new search is exact where Chroma's is approximate, and it found the right trial for 54 of the 62 questions when repeated with the same plans.

**The full 150 questions have not been run again yet,** so every other number on this page is from before these changes.

## Search on its own

Here each question comes with its ideal filters, and there is a single search. This shows what the graph adds, without Gemini's mistakes.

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

- The questions and written answers were drafted by an AI model from real sampled trials. **No person has reviewed them yet**, nor the grades.
- The questions were written by looking at the trials, so every trial asked about is known to be in the data.
- Answer keys for lists come from code that shares nothing with the search code.
- The held-back questions are not untouched. Their results from the first full run were seen before the changes above. The new list rule came from two tuning questions, but one held-back question with the same fault (S12) had been noticed.
- The method of merging was chosen on the tuning questions, so their score is probably slightly flattering.
- One model grades every written answer. Changing it halfway would mix two standards.
- All of this was run on one laptop, with one snapshot.

## Run it yourself

```
uv run ctie evaluate
uv run ctie evaluate --answers
```

The first needs no key. The second needs `GOOGLE_API_KEY`, and writes every answer and grade to `evaluation/results/` so that you can check the grader. The run on this page is saved there under its date. If a question appears twice in that file, the later line counts.

A free key runs out before the end. In December 2026 it allowed 500 requests a day for `gemini-3.5-flash-lite` and 20 a day for `gemini-helium`, the grader. Run the same command again the next day: saved answers are kept, and only the missing grades are asked for.
