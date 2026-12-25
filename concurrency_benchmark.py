import time
import random
from statistics import mean, stdev
from itertools import combinations

from query import generate_search_query
from retrieval import fetch_pubmed_abstract, QueryResult
from similarity import rank_papers
from evidence import rerank_papers
from generation import build_context, generate_answer
from validation import (
    Claim,
    extract_claims,
    verify_claims_concurrently
)

def prepare_workload(
    question: str
) -> tuple[list[Claim], list[QueryResult]]:

    query = generate_search_query(question)

    papers = fetch_pubmed_abstract(query, 10)

    if not papers:
        raise RuntimeError("No publications retrieved.")

    ranked_papers = rank_papers(question, papers, top_k=5)

    reranked_papers = rerank_papers(question, ranked_papers)

    context = build_context(reranked_papers)

    answer = generate_answer(question, context)

    extracted = extract_claims(answer)

    if not extracted.claims:
        raise RuntimeError("No claims extracted.")

    return extracted.claims, reranked_papers

def benchmark_verification(
    claims: list[Claim],
    papers: list[QueryResult],
    workers: int
) -> dict:

    start = time.perf_counter()

    verifications = verify_claims_concurrently(
        claims,
        papers,
        max_workers=workers
    )

    elapsed = time.perf_counter() - start

    return {
        "workers": workers,
        "total_claims": len(claims),
        "execution_time": elapsed,
        "throughput": len(verifications) / elapsed,
        "statuses": [
            verification.status
            for verification in verifications
        ]
    }

def run_concurrency_benchmark(
    claims: list[Claim],
    papers: list[QueryResult],
    worker_counts: tuple[int, ...] = (1, 2, 3, 4, 8),
    repetitions: int = 3
) -> list[dict]:

    results = []
    rng = random.Random(42)

    for repetition in range(repetitions):

        order = list(worker_counts)
        rng.shuffle(order)

        for workers in order:

            print(
                f"Workers: {workers} | "
                f"Trial: {repetition + 1}/{repetitions}"
            )

            result = benchmark_verification(
                claims,
                papers,
                workers
            )

            result["trial"] = repetition + 1

            results.append(result)

            print(
                f"Execution time: "
                f"{result['execution_time']:.2f}s\n"
            )

    return results

def summarize_concurrency_results(
    results: list[dict]
) -> list[dict]:

    worker_counts = sorted({
        result["workers"] for result in results
    })

    baseline_times = [
        result["execution_time"]
        for result in results
        if result["workers"] == 1
    ]

    if not baseline_times:
        raise ValueError("One-worker baseline is missing.")

    baseline = mean(baseline_times)

    summary = []

    for workers in worker_counts:

        trials = [
            result for result in results
            if result["workers"] == workers
        ]

        times = [
            trial["execution_time"]
            for trial in trials
        ]

        throughputs = [
            trial["throughput"]
            for trial in trials
        ]

        mean_time = mean(times)

        speedup = baseline / mean_time

        efficiency = speedup / workers

        summary.append({
            "workers": workers,
            "trials": len(trials),
            "mean_execution_time": mean_time,
            "std_execution_time": (
                stdev(times) if len(times) > 1 else None
            ),
            "mean_throughput": mean(throughputs),
            "speedup": speedup,
            "parallel_efficiency": efficiency,
            "latency_reduction": 1 - mean_time / baseline
        })

    return summary

def calculate_agreement(
    baseline_statuses: list[str],
    candidate_statuses: list[str]
) -> float:

    if not baseline_statuses:
        raise ValueError("No classifications to compare.")

    if len(baseline_statuses) != len(candidate_statuses):
        raise ValueError("Classification counts do not match.")

    matches = sum(
        baseline == candidate
        for baseline, candidate in zip(
            baseline_statuses,
            candidate_statuses,
            strict=True
        )
    )

    return matches / len(baseline_statuses)

def summarize_verification_consistency(
    results: list[dict]
) -> list[dict]:

    baselines = {
        result["trial"]: result["statuses"]
        for result in results
        if result["workers"] == 1
    }

    worker_counts = sorted({
        result["workers"]
        for result in results
        if result["workers"] > 1
    })

    summary = []

    for workers in worker_counts:

        agreements = []

        trials = [
            result for result in results
            if result["workers"] == workers
        ]

        for trial in trials:

            baseline = baselines[trial["trial"]]

            agreement = calculate_agreement(
                baseline,
                trial["statuses"]
            )

            agreements.append(agreement)

        summary.append({
            "workers": workers,
            "trials": len(agreements),
            "mean_agreement": mean(agreements),
            "std_agreement": (
                stdev(agreements)
                if len(agreements) > 1
                else None
            ),
            "min_agreement": min(agreements),
            "max_agreement": max(agreements)
        })

    return summary

def calculate_baseline_consistency(
    results: list[dict]
) -> dict:

    baselines = [
        result["statuses"]
        for result in results
        if result["workers"] == 1
    ]

    agreements = [
        calculate_agreement(first, second)
        for first, second in combinations(baselines, 2)
    ]

    if not agreements:
        raise ValueError(
            "At least two sequential trials are required."
        )

    return {
        "comparisons": len(agreements),
        "mean_agreement": mean(agreements),
        "min_agreement": min(agreements),
        "max_agreement": max(agreements)
    }