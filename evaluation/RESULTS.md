# Results

Measured on 22 and 23 December 2026 on one laptop (Intel i5-12500H, 16 GB of memory, no graphics card used for searching), with 11,370 trials from the 18 December 2026 registry data. The first full run, from 21 December, is kept for comparison.

Two things were measured separately: search on its own, with the right filters given, and the whole system, where Gemini has to work out the filters and write the answer.

**Not finished:** 66 of the 90 written answers have no grade yet. The grading model allows 20 free requests a day, and on 23 December most of them failed on Google's side, so accuracy is given as a range.

## Against the targets

| Metric | Target | Measured |
| --- | --- | --- |
| Top-5 hit rate | 89% | **92.7%**: met |
| Answer accuracy | 91% | **Between 44.7% and 88.7%**: missed, whatever the last 66 grades are |
| Response time | about 2.4 s | **7.34 s** on average, median 5.94 s: missed |
| Cost per question | under $0.003 | **$0.0017**: met |

These are for the whole system with `gemini-3.5-flash-lite`, on all 150 questions.

## The whole system

| Kind of question | Count | Top-5 hit rate: first version | 21 Dec | 22 Dec | Mean time, 22 Dec | Cost, 22 Dec |
| --- | --- | --- | --- | --- | --- | --- |
| Structured: exact filters | 40 | 100.0% | 100.0% | 100.0% | 4.54 s | $0.0004 |
| Multi-condition: several filters | 20 | 100.0% | 100.0% | 100.0% | 4.43 s | $0.0004 |
| Semantic: meaning only | 35 | 58.8% | 71.4% | 82.9% | 7.85 s | $0.0026 |
| Hybrid: filters and meaning | 35 | 74.3% | 91.4% | 97.1% | 11.01 s | $0.0026 |
| Multi-trial: compare trials | 20 | 70.0% | 70.0% | 80.0% | 8.50 s | $0.0028 |
| **All** | **150** | **80.5%** | **87.3%** | **92.7%** | **7.34 s** | **$0.0017** |

The first version is scored on 149 questions, because a Google error spoiled one.

The hit rate is 91.3% on the 103 tuning questions (86.4% on 21 December) and 95.7% on the 47 held-back ones (89.4%). Eight questions gained a correct trial in the top five and none lost one. The whole system now does better than one search with the ideal filters (90.0%, below), because it searches in several wordings and merges them.

### What changed between the versions

From the first version to 21 December, Gemini often put a condition or treatment into the filters under a slightly wrong name, which hid the right trial completely.

- **Names became a hint, not a wall.** Each question with a name in its filters was searched twice: with every filter, and with only the hard facts such as phase, status and country. Each search used both Gemini's phrase and the user's own words, and the lists were merged.
- **Clearer instructions for lists.** Questions such as "Which trials study X?" were sometimes answered with a few examples instead of the full list.

From 21 to 22 December:

- **Medical words.** Gemini also writes each question in the words a trial record would use, and that wording is searched too.
- **Guessed names no longer limit a search by meaning.**
- **Gemini sees more of each trial:** its aim and main outcomes, not only the passage that matched. This is why a written answer now costs $0.0026 instead of $0.0021.
- **Faster search within filters.** Comparing vectors in memory replaced Chroma's own filter, and the two filter lookups run at the same time. On the tuning questions, everything except Gemini went from 1.02 s to 0.53 s a question.

### Accuracy so far

- **The 60 exact questions** are graded by code, not by a model: 54 are exactly right, against 56 on 21 December. The same four as before are each wrong by one trial. The two new misses are Gemini planning differently on this run: for M15 it left out "drug", and for M19 it read "accepts a 12-year-old" as "up to 12 years old". The search code for lists did not change.
- **Of the 90 written questions,** 7 got "the evidence is not enough" or sources without an answer, and count as wrong (12 on 21 December). The grading model has judged 17 of the other 83 and accepted 13.
- **Quotes:** in those answers, 22 of 30 claims were judged to be supported by their quotes (73.3%; 79% of 24 on 21 December). Every quote is real, because code checks that. The other claims were judged to go further than their quote.
- **Right route chosen:** 79.3%. Nearly all the misses are questions about meaning where Gemini added a filter as well. That is not always harmful, because the names are only a hint.

### Why it is slow

Gemini takes most of the time, and its speed changes from day to day. On 22 December it was slow: questions that need just one short Gemini call took 4.52 s on average and up to 27 s, against 1.81 s on 21 December for the same kind of question, while our own part became faster. The response times of the two runs are therefore not a fair comparison, and the 2.4 s target is still far away on any day.

### Tried and dropped

Two extra rules for writing answers were tested on the 62 tuning questions about meaning, against the old rules on the same day: say only what the quotes say, and give each fitting trial its own claim. Answers cited a right trial in 50 cases instead of 48, but the old rules alone also changed by that much between two days. The cost was clear in every run: answers took about 0.9 s longer at the median and cost a third more. The rules were not kept.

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

With the ideal plans, fifteen questions had no correct trial in the top five; ten of them are semantic. The whole system missed eleven: six semantic, four comparisons and one hybrid. Most ask for one particular trial in very different words, such as "a drink containing live bacteria for a shaking movement disorder" for probiotics in Parkinson's disease. The small embedding model ranks the right trial, but often between 6th and 70th.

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
| Start the service | about 16 seconds: 4 to load the code, and about 11 to open the data, most of it building the lists of medical names from the graph |
| Memory while serving | about 630 MB, measured before the in-memory copy of the vectors (about 120 MB) was added |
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
