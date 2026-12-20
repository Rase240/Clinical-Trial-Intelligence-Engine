"""Command line entry point."""

import argparse
import asyncio
import io
import logging
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

import structlog
from pydantic import ValidationError

from ctie.config import Settings
from ctie.ingest.client import ClinicalTrialsClient
from ctie.ingest.pipeline import load_snapshot
from ctie.ingest.snapshot import download_snapshot, iter_raw_studies, load_manifest
from ctie.stores.sqlite import StudyStore


def _configure_logging(level: str) -> None:
    structlog.configure(
        wrapper_class=structlog.make_filtering_bound_logger(logging.getLevelName(level)),
        logger_factory=structlog.PrintLoggerFactory(sys.stderr),
    )


def _ingest(settings: Settings, snapshot_id: str | None) -> int:
    if snapshot_id:
        manifest = load_manifest(settings, snapshot_id)
    else:
        with ClinicalTrialsClient(settings) as client:
            manifest = download_snapshot(client, settings)
    with StudyStore(settings.database_path) as store:
        counts = load_snapshot(store, settings, manifest)
        print(f"Snapshot {manifest.snapshot_id}: {store.count():,} studies stored")
    for name in ("inserted", "updated", "unchanged", "removed", "rejected"):
        print(f"  {name:<10}{counts[name]:>7,}")
    return 0


def _index(settings: Settings) -> int:
    with StudyStore(settings.database_path) as store:
        if store.count() == 0:
            print("No studies stored yet. Run: ctie ingest", file=sys.stderr)
            return 1
        # Imported here because these libraries are slow to load and other commands skip them.
        from ctie.retrieval.embeddings import LocalEmbedder
        from ctie.retrieval.indexing import build_vector_index
        from ctie.stores.graph import GraphStore
        from ctie.stores.vectors import VectorStore

        graph = GraphStore.open(settings.graph_dir)
        triples = graph.rebuild(settings.ontology_path, store.iter_studies(), store.fingerprint())
        print(f"Graph: {triples:,} triples")
        embedder = LocalEmbedder(
            settings.embedding_model, settings.models_dir, settings.embedding_providers
        )
        vectors = VectorStore(settings.vectors_dir)
        counts = build_vector_index(store, vectors, embedder, settings.embedding_batch_size)
    print("Vectors:")
    for name, count in counts.items():
        print(f"  {name:<10}{count:>7,}")
    return 0


def _search(settings: Settings, args: argparse.Namespace) -> int:
    from ctie.retrieval.filters import TrialFilters
    from ctie.retrieval.search import IndexNotReadyError, open_search

    try:
        filters = TrialFilters(
            conditions=args.condition,
            interventions=args.intervention,
            phases=args.phase,
            statuses=args.status,
            countries=args.country,
        )
        search = open_search(settings)
    except (ValidationError, IndexNotReadyError) as error:
        print(error, file=sys.stderr)
        return 1

    matching: list[str] | None = None
    if not filters.is_empty():
        result = search.filter_trials(filters)
        matching = result.nct_ids
        for term in result.terms.all():
            print(f'"{term.term}" matched by {term.method}: {term.concept_label or "names only"}')
        print(f"{len(matching):,} trials pass the filters")
    if args.query:
        for passage in search.find_passages(args.query, args.limit, matching):
            chunk = passage.chunk
            print(f"\n{passage.similarity:.3f}  {chunk.chunk_id}  {chunk.title}")
            print(f"       {' '.join(chunk.text.split())[:200]}")
    else:
        shown = (matching or [])[: args.limit]
        trials = search.get_trials(shown)
        for nct_id in shown:
            print(f"{nct_id}  {trials[nct_id].status:<24}{trials[nct_id].title}")
    return 0


def _ask(settings: Settings, question: str) -> int:
    from ctie.agent.graph import TrialAgent
    from ctie.agent.llm import GeminiModel, ModelUnavailableError
    from ctie.retrieval.search import IndexNotReadyError, open_search

    try:
        model = GeminiModel(settings)
        search = open_search(settings)
    except (ModelUnavailableError, IndexNotReadyError) as error:
        print(error, file=sys.stderr)
        return 1
    agent = TrialAgent(search, model, settings.evidence_passages, settings.list_size)
    result = asyncio.run(agent.ask(question))
    print(result.answer)
    for note in result.notes:
        print(f"\nNote: {note}")
    print("\nSources")
    for citation in result.citations:
        print(f'  [{citation.evidence_id}] {citation.url} ({citation.section}): "{citation.quote}"')
    cost = result.usage.cost_usd(settings.llm_input_price, settings.llm_output_price)
    print(f"\n{result.outcome}, {result.route} route, {result.usage.llm_calls} calls, ${cost:.4f}")
    return 0


def _serve(settings: Settings, host: str, port: int) -> int:
    import uvicorn

    from ctie.api.app import create_app

    uvicorn.run(create_app(settings), host=host, port=port, access_log=False)
    return 0


def _evaluate(settings: Settings, folder: Path, split: str, answers: bool, pause: float) -> int:
    from ctie.agent.graph import TrialAgent
    from ctie.agent.llm import GeminiModel, ModelUnavailableError
    from ctie.evaluation.answers import answers_table, evaluate_answers
    from ctie.evaluation.benchmark import build_answer_keys, load_questions
    from ctie.evaluation.retrieval import (
        evaluate_retrieval,
        retrieval_table,
        with_ideal_plan,
        with_meaning_only,
    )
    from ctie.retrieval.search import IndexNotReadyError, open_search

    try:
        search = open_search(settings)
        with StudyStore(settings.database_path) as store:
            run = store.latest_run()
        assert run is not None  # open_search has already checked that there is data
        questions = load_questions(folder / "questions.jsonl")
        raw = iter_raw_studies(settings, load_manifest(settings, str(run["snapshot_id"])))
        keys = build_answer_keys(questions, raw)
        if split != "all":
            questions = [question for question in questions if question.split == split]

        if answers:
            judge_settings = settings.model_copy(update={"llm_model": settings.judge_model})
            model, judge = GeminiModel(settings), GeminiModel(judge_settings)
            agent = TrialAgent(search, model, settings.evidence_passages, settings.list_size)
            results = folder / "results" / f"answers-{settings.llm_model}.jsonl"
            scores = asyncio.run(
                evaluate_answers(agent, judge, settings, questions, keys, results, pause)
            )
            print(answers_table(scores))
            return 0
    except (IndexNotReadyError, ModelUnavailableError) as error:
        print(error, file=sys.stderr)
        return 1

    for heading, method in (
        ("Ideal plan: filters, then meaning", with_ideal_plan),
        ("Comparison: vector search alone", with_meaning_only),
    ):
        scored = evaluate_retrieval(search, questions, keys, method)
        print(f"\n{heading}\n\n{retrieval_table(scored)}")
        missed = [score.question_id for score in scored if not score.hit]
        print(f"\nNo correct trial in the top five: {', '.join(missed) or 'none'}")
    return 0


def _stats(settings: Settings) -> int:
    phases: Counter[str] = Counter()
    statuses: Counter[str] = Counter()
    with StudyStore(settings.database_path) as store:
        run = store.latest_run()
        total = store.count()
        for study in store.iter_studies():
            phases["/".join(study.phases) or "(none)"] += 1
            statuses[study.status] += 1
    if run is None or total == 0:
        print("No studies stored yet. Run: ctie ingest")
        return 1
    print(f"{total:,} studies, registry data from {run['data_timestamp']}")
    for heading, counter in (("Phase", phases), ("Status", statuses)):
        print(f"\n{heading}")
        for name, count in counter.most_common():
            print(f"  {name:<26}{count:>7,}")
    return 0


def _show(settings: Settings, nct_id: str) -> int:
    with StudyStore(settings.database_path) as store:
        study = store.get(nct_id.upper())
    if study is None:
        print(f"{nct_id} is not in this snapshot", file=sys.stderr)
        return 1
    print(study.model_dump_json(indent=2))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ctie", description="Clinical Trial Intelligence Engine")
    commands = parser.add_subparsers(dest="command", required=True)
    ingest = commands.add_parser("ingest", help="download trials and load them into SQLite")
    ingest.add_argument("--snapshot", help="reload a snapshot that is already on disk")
    commands.add_parser("index", help="build the search indexes from the stored trials")
    search = commands.add_parser("search", help="find trials by filters, meaning, or both")
    search.add_argument("query", nargs="?", help="what to look for, in your own words")
    for name in ("condition", "intervention", "phase", "status", "country"):
        search.add_argument(f"--{name}", action="append", default=[], help="can be repeated")
    search.add_argument("--limit", type=int, default=5)
    ask = commands.add_parser("ask", help="answer a question (needs GOOGLE_API_KEY)")
    ask.add_argument("question")
    serve = commands.add_parser("serve", help="start the web service")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    evaluate = commands.add_parser("evaluate", help="run the benchmark questions")
    evaluate.add_argument("--answers", action="store_true", help="also test Gemini (costs money)")
    evaluate.add_argument("--split", choices=("all", "dev", "test"), default="all")
    evaluate.add_argument("--pause", type=float, default=0, help="seconds between questions")
    evaluate.add_argument("--folder", type=Path, default=Path("evaluation"))
    commands.add_parser("stats", help="summarise the stored trials")
    show = commands.add_parser("show", help="print one stored trial")
    show.add_argument("nct_id")
    args = parser.parse_args(argv)

    # Windows consoles may default to an encoding that cannot print symbols such as "≥".
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(encoding="utf-8")
    settings = Settings()
    _configure_logging(settings.log_level)
    match args.command:
        case "ingest":
            return _ingest(settings, args.snapshot)
        case "index":
            return _index(settings)
        case "search":
            return _search(settings, args)
        case "ask":
            return _ask(settings, args.question)
        case "serve":
            return _serve(settings, args.host, args.port)
        case "evaluate":
            return _evaluate(settings, args.folder, args.split, args.answers, args.pause)
        case "stats":
            return _stats(settings)
        case _:
            return _show(settings, args.nct_id)


if __name__ == "__main__":
    sys.exit(main())
