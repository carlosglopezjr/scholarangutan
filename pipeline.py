import time
from query import generate_search_query
from retrieval import fetch_pubmed_abstract
from embeddings import generate_embedding
from similarity import cosine_similarity,rank_papers
from evidence import summarize_evidence, rerank_papers
from generation import build_context, build_revision_context, generate_answer, revise_answer
from validation import extract_citations,\
      validate_citations, generate_references, \
      extract_claims, verify_claim,\
      calculate_grounding_metrics,\
      build_revision_feedback,\
      Claim, ClaimVerification, evaluate_answer,\
      is_better_answer
from profiling import timed_call



def run_research(question: str, max_revisions: int =2) -> dict:
    #Litrature retrieval
    stage_times = {}
    query = timed_call(
    stage_times,
    "query_generation",
    generate_search_query,
    question
)
    print(f"LLM-generated query: {query}")
    papers = timed_call(
    stage_times,
    "literature_retrieval",
    fetch_pubmed_abstract,
    query,
    10
)

    #Semantic ranking and evidence reranking
    ranked_papers = timed_call(
    stage_times,
    "semantic_ranking",
    rank_papers,
    question,
    papers,
    top_k=5
)
    reranked_papers = timed_call(
    stage_times,
    "evidence_reranking",
    rerank_papers,
    question,
    ranked_papers
)

    #Initial answer generation
    context = timed_call(
    stage_times,
    "context_construction",
    build_context,
    reranked_papers
    )

    answer = timed_call(
        stage_times,
        "answer_generation",
        generate_answer,
        question,
        context
    )
  

    
    current_answer = answer
    extracted, verifications, metrics, feedback = timed_call(
    stage_times,
    "initial_evaluation",
    evaluate_answer,
    current_answer,
    reranked_papers
)
    #Initialize state
    original_metrics = metrics

    revision_context = timed_call(
    stage_times,
    "revision_context",
    build_revision_context,
    reranked_papers
)

    best_answer = current_answer
    best_metrics = metrics
    best_feedback = feedback

    revision_count = 0
    best_revision = 0

    #Iterative refinement
    for attempt in range(max_revisions):
        if not extracted.claims:
            print("No scientific claims extracted. Cannot verify answer.")
            break
        if not feedback:
            print("All extracted claims supported. No revision required.")
            break
        print(f"Revision attempt {attempt+1}/{max_revisions}")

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
            reranked_papers
            )
        print(f"Revision {attempt + 1} metrics:")
        print(metrics)

        revision_count +=1

        if is_better_answer(metrics, best_metrics):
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

    citations_valid = timed_call(
        stage_times,
        "citation_validation",
        validate_citations,
        citations,
        reranked_papers
    )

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
    references = (
        generate_references(citations, reranked_papers)
        if citations_valid else None
    )

    if best_metrics["total_claims"] == 0:
        print("Warning: Final answer could not be verified.")
    elif best_feedback:
        print("Warning: Some claims remain insufficiently supported.")

    # Return experiment results
    return {
        "question": question,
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
        "stage_times" : stage_times
    }
