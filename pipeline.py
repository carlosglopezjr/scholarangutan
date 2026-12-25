from dataclasses import asdict
from copy import deepcopy
from workload import ResearchWorkload

from query import generate_search_query
from retrieval import fetch_pubmed_abstract
from passage_retrieval import build_passage_pool
from profiling import timed_call

from similarity import (
    rank_papers,
    rank_passages,
    select_passage_candidates
)

from evidence import (
    rerank_papers,
    rerank_passages,
    deduplicate_evidence
)

from generation import (
    build_context,
    build_revision_context,
    build_passage_context,
    build_passage_revision_context,
    generate_answer,
    revise_answer
)

from validation import (
    extract_citations,
    validate_citations,
    generate_references,
    generate_passage_references,
    evaluate_answer,
    evaluate_passage_answer,
    is_better_answer
)

def get_research_inputs(
    question: str,
    stage_times: dict,
    workload: ResearchWorkload | None = None
) -> tuple:

    if workload is not None:

        if question != workload.question:
            raise ValueError(
                "Question does not match the research workload."
            )

        return (
            workload.search_query,
            deepcopy(workload.papers)
        )

    query = timed_call(
        stage_times,
        "query_generation",
        generate_search_query,
        question
    )

    papers = timed_call(
        stage_times,
        "literature_retrieval",
        fetch_pubmed_abstract,
        query,
        10
    )

    ranked_papers = timed_call(
        stage_times,
        "publication_ranking",
        rank_papers,
        question,
        papers,
        top_k=5
    )

    return query, ranked_papers


# ============================================================
# PHASE 1: ABSTRACT-BASED RESEARCH PIPELINE
# ============================================================

def run_research(
    question: str,
    max_revisions: int = 2,
    max_workers: int = 4,
    workload: ResearchWorkload | None = None
) -> dict:

    stage_times = {}
    evaluation_times = {}

    # Literature retrieval
    query, ranked_papers = get_research_inputs(
    question,
    stage_times,
    workload
)

    print(f"LLM-generated query: {query}")


    # Evidence reranking
    reranked_papers = timed_call(
        stage_times,
        "evidence_reranking",
        rerank_papers,
        question,
        ranked_papers
    )

    # Context construction
    context = timed_call(
        stage_times,
        "context_construction",
        build_context,
        reranked_papers
    )

    # Initial answer generation
    answer = timed_call(
        stage_times,
        "answer_generation",
        generate_answer,
        question,
        context
    )

    # Initial evaluation
    current_answer = answer

    extracted, verifications, metrics, feedback = timed_call(
        stage_times,
        "initial_evaluation",
        evaluate_answer,
        current_answer,
        reranked_papers,
        evaluation_times,
        max_workers=max_workers
    )

    # Initialize state
    original_metrics = metrics

    best_answer = current_answer
    best_metrics = metrics
    best_feedback = feedback

    revision_count = 0
    best_revision = 0

    revision_context = timed_call(
        stage_times,
        "revision_context",
        build_revision_context,
        reranked_papers
    )

    # Iterative refinement
    for attempt in range(max_revisions):

        if not extracted.claims:
            print("No scientific claims extracted.")
            break

        if not feedback:
            print("All extracted claims supported.")
            break

        print(f"Revision attempt {attempt + 1}/{max_revisions}")

        current_answer = timed_call(
            stage_times,
            "revision_generation",
            revise_answer,
            question,
            current_answer,
            revision_context,
            feedback
        )

        extracted, verifications, metrics, feedback = timed_call(
            stage_times,
            "revision_evaluation",
            evaluate_answer,
            current_answer,
            reranked_papers,
            evaluation_times,
            max_workers=max_workers
        )

        revision_count += 1

        print(f"Revision {revision_count} metrics:")
        print(metrics)

        # Validate candidate citations
        citations = extract_citations(current_answer)

        citations_valid = (
            bool(citations)
            and validate_citations(citations, reranked_papers)
        )

        # Accept candidate if citations are valid
        # and grounding metrics improve
        if citations_valid and is_better_answer(
            metrics,
            best_metrics
        ):
            best_answer = current_answer
            best_metrics = metrics
            best_feedback = feedback
            best_revision = revision_count

    # Final citation validation
    citations = timed_call(
        stage_times,
        "citation_extraction",
        extract_citations,
        best_answer
    )

    identifiers_valid = timed_call(
        stage_times,
        "citation_validation",
        validate_citations,
        citations,
        reranked_papers
    )

    citations_valid = bool(citations) and identifiers_valid

    references = (
        timed_call(
            stage_times,
            "reference_generation",
            generate_references,
            citations,
            reranked_papers
        )
        if citations_valid else None
    )

    # Final warnings
    if best_metrics["total_claims"] == 0:
        print("Warning: Final answer could not be verified.")

    elif best_feedback:
        print("Warning: Some claims remain insufficiently supported.")

    if not citations_valid:
        print("Warning: Missing or invalid citations.")

    # Return experiment results
    return {
        "question": question,
        "retrieval_mode": "abstract_only",
        "search_query": query,

        "original_answer": answer,
        "final_answer": best_answer,

        "original_metrics": original_metrics,
        "final_metrics": best_metrics,

        "revisions": revision_count,
        "selected_revision": best_revision,
        "final_feedback": best_feedback,

        "citations_valid": citations_valid,
        "references": references,

        "total_publications": len(ranked_papers),

        "stage_times": stage_times,
        "evaluation_times": evaluation_times
    }


# ============================================================
# PHASE 2: FULL-TEXT RESEARCH PIPELINE
# ============================================================

def run_fulltext_research(
    question: str,
    max_revisions: int = 2,
    max_workers: int = 4,
    workload: ResearchWorkload | None = None
) -> dict:

    stage_times = {}

    # Literature retrieval

    query, ranked_papers = get_research_inputs(
        question,
        stage_times,
        workload
    )

    print(f"LLM-generated query: {query}")

    

    # Full-text retrieval, parsing, and chunking
    passages = timed_call(
        stage_times,
        "passage_construction",
        build_passage_pool,
        ranked_papers,
        xml_by_pmcid=(
            workload.xml_by_pmcid
            if workload is not None
            else None
    )
)
    if not passages:
        raise RuntimeError("No scientific passages retrieved.")

    print(f"Total publications: {len(ranked_papers)}")
    print(f"Total passages: {len(passages)}")

    # Passage-level semantic ranking
    ranked_passages = timed_call(
        stage_times,
        "passage_ranking",
        rank_passages,
        question,
        passages,
        top_k=len(passages)
    )

    # Diversity-aware candidate selection
    candidates = timed_call(
        stage_times,
        "candidate_selection",
        select_passage_candidates,
        ranked_passages,
        global_k=10,
        per_paper_k=2,
        results_k=1
    )

    print(f"Candidate passages: {len(candidates)}")

    # Scientific evidence assessment and reranking
    reranked_passages = timed_call(
        stage_times,
        "evidence_reranking",
        rerank_passages,
        question,
        candidates,
        top_k=len(candidates)
    )

    # Semantic evidence deduplication
    final_passages = timed_call(
        stage_times,
        "evidence_deduplication",
        deduplicate_evidence,
        reranked_passages,
        top_k=5,
        threshold=0.92
    )

    if not final_passages:
        raise RuntimeError("No evidence passages selected.")

    # Validate candidate membership
    candidate_ids = {
        passage.passage_id
        for passage in candidates
    }

    for item in final_passages:

        if item.passage.passage_id not in candidate_ids:
            raise RuntimeError("Unexpected passage selected.")

    print(f"Selected passages: {len(final_passages)}")

    # Context construction
    context = timed_call(
        stage_times,
        "context_construction",
        build_passage_context,
        final_passages
    )

    # Initial answer generation
    answer = timed_call(
        stage_times,
        "answer_generation",
        generate_answer,
        question,
        context
    )

    # Initial evaluation
    current_answer = answer

    extracted, verifications, metrics, feedback = timed_call(
        stage_times,
        "initial_evaluation",
        evaluate_passage_answer,
        current_answer,
        final_passages,
        max_workers=max_workers
    )

    print("\nInitial grounding metrics:")
    print(metrics)

    # Initialize state
    original_metrics = metrics

    best_answer = current_answer
    best_metrics = metrics
    best_feedback = feedback

    revision_count = 0
    best_revision = 0

    # Original passage context for revision
    revision_context = timed_call(
        stage_times,
        "revision_context",
        build_passage_revision_context,
        final_passages
    )

    # Iterative refinement
    for attempt in range(max_revisions):

        if not extracted.claims:
            print("No scientific claims extracted.")
            break

        if not feedback:
            print("All extracted claims supported.")
            break

        print(f"Revision attempt {attempt + 1}/{max_revisions}")

        current_answer = timed_call(
            stage_times,
            "revision_generation",
            revise_answer,
            question,
            current_answer,
            revision_context,
            feedback
        )

        extracted, verifications, metrics, feedback = timed_call(
            stage_times,
            "revision_evaluation",
            evaluate_passage_answer,
            current_answer,
            final_passages,
            max_workers=max_workers
        )

        revision_count += 1

        print(f"Revision {revision_count} metrics:")
        print(metrics)

        citations = extract_citations(current_answer)

        citations_valid = (
            bool(citations)
            and validate_citations(citations, final_passages)
        )

        if citations_valid and is_better_answer(
            metrics,
            best_metrics
        ):
            best_answer = current_answer
            best_metrics = metrics
            best_feedback = feedback
            best_revision = revision_count

    # Final citation validation
    citations = timed_call(
        stage_times,
        "citation_extraction",
        extract_citations,
        best_answer
    )

    identifiers_valid = timed_call(
        stage_times,
        "citation_validation",
        validate_citations,
        citations,
        final_passages
    )

    citations_valid = bool(citations) and identifiers_valid

    references = (
        timed_call(
            stage_times,
            "reference_generation",
            generate_passage_references,
            citations,
            final_passages
        )
        if citations_valid else None
    )

    # Final warnings
    if best_metrics["total_claims"] == 0:
        print("Warning: Final answer could not be verified.")

    elif best_feedback:
        print("Warning: Some claims remain insufficiently supported.")

    if not citations_valid:
        print("Warning: Missing or invalid citations.")

    # Serialize selected scientific evidence
    sources = [
        {
            "source_number": i,
            "passage": asdict(item.passage),
            "evidence": item.evidence.model_dump()
        }
        for i, item in enumerate(final_passages, start=1)
    ]

    # Return experiment results
    return {
        "question": question,
        "retrieval_mode": "fulltext_with_abstract_fallback",
        "search_query": query,

        "original_answer": answer,
        "final_answer": best_answer,

        "original_metrics": original_metrics,
        "final_metrics": best_metrics,

        "revisions": revision_count,
        "selected_revision": best_revision,
        "final_feedback": best_feedback,

        "citations_valid": citations_valid,
        "references": references,

        "total_publications": len(ranked_papers),
        "total_passages": len(passages),
        "candidate_passages": len(candidates),
        "selected_passages": len(final_passages),

        "sources": sources,
        "stage_times": stage_times
    }