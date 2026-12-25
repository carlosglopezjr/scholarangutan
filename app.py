import json

from workload import prepare_research_workload
from pipeline import run_research, run_fulltext_research
from time import perf_counter

#from pipeline import run_fulltext_research

# from workload import prepare_research_workload
# from evaluation import (load_questions, 
#                         evaluate_question, 
#                         save_result,
#                         run_benchmark,)
# from analysis import (load_results,
#                        summarize_results,
#                          plot_grounding,
#                          plot_execution_time,
#                          plot_claim_correction
#                     )

# from concurrency_benchmark import (
#     prepare_workload,
#     run_concurrency_benchmark,
#     summarize_concurrency_results,
#     calculate_baseline_consistency,
#     summarize_verification_consistency,
# )

# from evaluation import save_result

# from retrieval import (
#     fetch_pubmed_abstract, 
#     fetch_full_text
# )

# from query import generate_search_query

# from chunking import chunk_sections

# from fulltext import parse_full_text

# from similarity import rank_passages, rank_papers, select_passage_candidates

# from passage_retrieval import build_passage_pool
# from collections import Counter
# from time import perf_counter

# from evidence import (
#     rerank_passages,
#     summarize_passage,
#     deduplicate_evidence
# )

# from generation import (
#     build_passage_context,
#     generate_answer,
#     build_passage_revision_context,
#     revise_answer
# )

# from validation import (
#     extract_citations,
#     validate_citations,
#     generate_passage_references,
#     extract_claims,
#     calculate_grounding_metrics,
#     verify_passage_claims_concurrently,
#     build_revision_feedback,
#     evaluate_passage_answer,
#     is_better_answer
# )

if __name__ == "__main__":
    question = "How does E. coli chemotax?"
    start = perf_counter()

    workload = prepare_research_workload(question)

    preparation_time = perf_counter() - start

    print(f"Workload preparation: {preparation_time:.2f}s")

    print("\nRunning Abstract Pipeline")
    print("-" * 50)

    start = perf_counter()

    abstract_result = run_research(
        question,
        max_revisions=2,
        max_workers=4,
        workload=workload
    )

    abstract_time = perf_counter() - start


    print("\nRunning Full-Text Pipeline")
    print("-" * 50)

    start = perf_counter()

    fulltext_result = run_fulltext_research(
        question,
        max_revisions=2,
        max_workers=4,
        workload=workload
    )

    fulltext_time = perf_counter() - start


    print("\nControlled Comparison")
    print("=" * 50)

    print("\nAbstract Pipeline")
    print(f"Execution time: {abstract_time:.2f}s")
    print(f"Metrics: {abstract_result['final_metrics']}")
    print(f"Revisions: {abstract_result['revisions']}")

    print("\nFull-Text Pipeline")
    print(f"Execution time: {fulltext_time:.2f}s")
    print(f"Metrics: {fulltext_result['final_metrics']}")
    print(f"Revisions: {fulltext_result['revisions']}")

    print("\nAbstract Answer:")
    print(abstract_result["final_answer"])

    print("\nFull-Text Answer:")
    print(fulltext_result["final_answer"])

    # result = run_fulltext_research(
    #     question="How does E. coli chemotax?",
    #     max_revisions=2,
    #     max_workers=4
    # )

    # print("\nFinal Answer")
    # print("-" * 50)
    # print(result["final_answer"])

    # print("\nReferences")
    # print("-" * 50)
    # print(result["references"])

    # print("\nOriginal metrics:")
    # print(result["original_metrics"])

    # print("\nFinal metrics:")
    # print(result["final_metrics"])

    # print("\nRevisions:", result["revisions"])
    # print("Selected revision:", result["selected_revision"])

    # print("\nPipeline Performance Breakdown")
    # print("-" * 50)

    # stage_times = result["stage_times"]
    # total = sum(stage_times.values())

    # for stage, elapsed in sorted(
    #     stage_times.items(),
    #     key=lambda item: item[1],
    #     reverse=True
    # ):
    #     percentage = elapsed / total * 100 if total else 0

    #     print(
    #         f"{stage:<25} "
    #         f"{elapsed:>7.2f}s "
    #         f"({percentage:>5.1f}%)"
    #     )

    # print("-" * 50)
    # print(f"Total profiled execution time: {total:.2f}s")
    # question = "How does E. coli chemotax?"

    # result = run_research(
    #     question="How does E. coli chemotax?",
    #     max_revisions=2)

    # print("\nFinal answer:\n")
    # print(result["final_answer"])

    # print("\nOriginal metrics:", result["original_metrics"])
    # print("Final metrics:", result["final_metrics"])

    # print("Revisions:", result["revisions"])
    # print("Selected revision:", result["selected_revision"])


    # questions = load_questions("benchmarks/questions.json")

    # for item in questions:
    #     print(item["id"], item["question"])

    # questions = load_questions("benchmarks/questions.json")

    # run_benchmark(
    # questions_filepath="benchmarks/questions.json",
    # results_filepath="benchmarks/results/pilot.jsonl",
    # max_revisions=2
    # )

    # save_result(result, "benchmarks/results/results.jsonl")
    # print("Result successfullly saved.")

    # print(f"Question: {result['question']}")
    # print(f"Category: {result['category']}")
    # print(f"Execution time: {result['execution_time']:.2f}s")
    # print(f"Original metrics: {result['original_metrics']}")
    # print(f"Final metrics: {result['final_metrics']}")
    # print(f"Revisions: {result['revisions']}")



    # results = load_results("benchmarks/results/pilot.jsonl")

    # # summary = summarize_results(results)
    # # print(json.dumps(summary, indent=4))

    # plot_grounding(
    # results,
    # "benchmarks/results/grounding_comparison.png"
    # )
    # plot_execution_time(
    # results,
    # "benchmarks/results/execution_time.png"
    # )
    # plot_claim_correction(
    # results,
    # "benchmarks/results/claim_correction.png"
    # )

    # print("All benchmark figures generated.")


    # questions = load_questions("benchmarks/questions.json")
    # result = evaluate_question(questions[0])

    # total = result["execution_time"]

    # print("\nPipeline Performance Breakdown")
    # print("-" * 50)

    # for stage, elapsed in sorted(
    #     result["stage_times"].items(),
    #     key=lambda item: item[1],
    #     reverse=True
    # ):
    #     percentage = elapsed / total * 100

    #     print(f"{stage:<25} {elapsed:>7.2f}s ({percentage:>5.1f}%)")

    # print("-" * 50)
    # print(f"Total execution time: {total:.2f}s")

    # save_result(result, "benchmarks/results/profile.jsonl")


    # question = {
    #     "id": "Q001",
    #     "question": "How does E. coli chemotax?",
    #     "category": "Microbiology"
    # }

    # # Execute and save the new concurrent experiment
    # result = evaluate_question(question)
    # save_result(result, "benchmarks/results/profile.jsonl")

    # # Load the latest experiment
    # results = load_results("benchmarks/results/profile.jsonl")
    # result = results[-1]

    # print("\nInternal Evaluation Breakdown")
    # print("-" * 50)

    # evaluation_times = result["evaluation_times"]
    # total_evaluation_time = sum(evaluation_times.values())

    # if total_evaluation_time > 0:
    #     for stage, elapsed in sorted(
    #         evaluation_times.items(),
    #         key=lambda item: item[1],
    #         reverse=True
    #     ):
    #         percentage = elapsed / total_evaluation_time * 100

    #         print(f"{stage:<25} {elapsed:>7.2f}s ({percentage:>5.1f}%)")

    # print("-" * 50)
    # print(f"Total evaluation time: {total_evaluation_time:.2f}s")
    # print(f"Total execution time: {result['execution_time']:.2f}s")




    # question = "How does E. coli chemotax?"

    # claims, papers = prepare_workload(question)

    # print(f"Total claims: {len(claims)}")
    # print(f"Total publications: {len(papers)}")

    # results = run_concurrency_benchmark(
    #     claims,
    #     papers,
    #     worker_counts=(1, 2, 3, 4, 8),
    #     repetitions=3
    # )

    # summary = summarize_concurrency_results(results)

    # for result in results:
    #     save_result(
    #         result,
    #         "benchmarks/results/concurrency.jsonl"
    #     )

    # print(json.dumps(summary, indent=4))







    # results = load_results(
    #     "benchmarks/results/concurrency.jsonl"
    # )

    # # Latest benchmark: 5 configurations × 3 trials
    # results = results[-15:]

    # assert len(results) == 15
    # assert len({
    #     (result["workers"], result["trial"])
    #     for result in results
    # }) == 15

    # print("Sequential Baseline Consistency:")

    # print(json.dumps(
    #     calculate_baseline_consistency(results),
    #     indent=4
    # ))

    # print("\nConcurrent Verification Consistency:")

    # print(json.dumps(
    #     summarize_verification_consistency(results),
    #     indent=4
    # ))
    
    # papers = fetch_pubmed_abstract("E. coli chemotaxis", 5)
    # for paper in papers:
    #     print(f"Title: {paper.title}")
    #     print(f"PMCD: {paper.pmcid}")
    #     print(f"Open access: {paper.is_open_access}")

    #     xml = fetch_full_text(paper.pmcid)

    #     if xml:
    #         print(f"XML length: {len(xml):,} characters")
    #         print(xml[:1000])
    #     else:
    #         print("Full-text XML unavailable")

    #     print()


#     question = "How does E. coli chemotax?"

#     query = generate_search_query(question)

#     papers = fetch_pubmed_abstract(query, 10)

#     ranked_papers = rank_papers(
#         question, papers, top_k=5
#     )

#     passages = build_passage_pool(ranked_papers)

#     if not passages:
#         raise RuntimeError("No scientific passages retrieved.")

#     print(f"Total publications: {len(ranked_papers)}")
#     print(f"Total passages: {len(passages)}")

#     ranked_passages = rank_passages(
#         question, passages, top_k=len(passages)
#     )

#     candidates = select_passage_candidates(
#     ranked_passages,
#     global_k=10,
#     per_paper_k=2,
#     results_k=1
# )

#     print(f"Total passages: {len(ranked_passages)}")
#     print(f"Candidate passages: {len(candidates)}")

#     for passage in candidates:

#         print(f"Passage: {passage.passage_id}")
#         print(f"Paper: {passage.paper_title}")
#         print(f"Section: {passage.section_title}")
#         print(f"Similarity: {passage.similarity:.4f}")
#         print()

#     reranked_passages = rerank_passages(
#     question,
#     candidates,
#     top_k=len(candidates)
#     )

#     final_passages = deduplicate_evidence(
#         reranked_passages,
#         top_k=5,
#         threshold=0.92
#     )
#     if not final_passages:
#         raise RuntimeError("No evidence passages selected.")

#     candidate_ids = {
#         passage.passage_id
#         for passage in candidates
#     }

#     for item in final_passages:
#         if item.passage.passage_id not in candidate_ids:
#             raise RuntimeError("Unexpected passage selected.")

#     context = build_passage_context(final_passages)

#     print("\nPassage Context")
#     print("-" * 50)
#     print(context)

#     answer = generate_answer(question, context)
#     # Intentional fault injection for testing only
#     answer += "\nAll mammals have exactly 100 chromosomes. [Source 1]"

#     print("\nGenerated Answer")
#     print("-" * 50)
#     print(answer)

#     current_answer = answer

#     extracted, verifications, metrics, feedback = (
#         evaluate_passage_answer(
#             current_answer,
#             final_passages
#         )
#     )

#     original_metrics = metrics
#     print("\nInitial grounding metrics:", original_metrics)
#     print("\nInitial revision feedback:")
#     print(feedback)

#     best_answer = current_answer
#     best_metrics = metrics
#     best_feedback = feedback

#     revision_count = 0
#     best_revision = 0
#     max_revisions = 2

#     revision_context = build_passage_revision_context(
#         final_passages
#     )

#     for attempt in range(max_revisions):

#         if not feedback:
#             print("All extracted claims supported.")
#             break

#         print(f"Revision attempt {attempt + 1}/{max_revisions}")

#         current_answer = revise_answer(
#             question,
#             current_answer,
#             revision_context,
#             feedback
#         )

#         extracted, verifications, metrics, feedback = (
#             evaluate_passage_answer(
#                 current_answer,
#                 final_passages
#             )
#         )

#         revision_count += 1
#         print(f"Revision {revision_count} metrics:")
#         print(metrics)

#         citations = extract_citations(current_answer)

#         citations_valid = (
#             bool(citations)
#             and validate_citations(citations, final_passages)
#         )

#         if citations_valid and is_better_answer(
#             metrics, best_metrics
#         ):
#             best_answer = current_answer
#             best_metrics = metrics
#             best_feedback = feedback
#             best_revision = revision_count

#     # Final citation validation
#     citations = extract_citations(best_answer)

#     citations_valid = (
#         bool(citations)
#         and validate_citations(citations, final_passages)
#     )

#     print("\nOriginal metrics:", original_metrics)
#     print("Final metrics:", best_metrics)
#     print("Revisions:", revision_count)
#     print("Selected revision:", best_revision)

#     print("\nFinal Answer")
#     print(best_answer)

#     if citations_valid:

#         references = generate_passage_references(
#             citations,
#             final_passages
#         )

#         print("\nReferences")
#         print("-" * 50)
#         print(references)

#     else:
#         print("Warning: Final answer contains missing or invalid citations.")

#     if best_feedback:
#         print("Warning: Some claims remain insufficiently supported.")

    # citations = extract_citations(answer)

    # if not citations:

    #     print("Warning: Answer contains no citations.")

    # elif validate_citations(citations, final_passages):

    #     references = generate_passage_references(
    #         citations,
    #         final_passages
    #     )

    #     print("\nUnverified Answer")
    #     print("-" * 50)
    #     print(answer)

    #     print("\nReferences")
    #     print("-" * 50)
    #     print(references)

    # else:
    #     print("Invalid citations detected.")

    # extracted = extract_claims(answer)

    # if not extracted.claims:
    #     raise RuntimeError("No scientific claims extracted.")

    # verifications = verify_passage_claims_concurrently(
    #     extracted.claims,
    #     final_passages,
    #     max_workers=4
    # )

    # for claim, verification in zip(
    #     extracted.claims,
    #     verifications,
    #     strict=True
    # ):

    #     print(f"Claim: {claim.claim}")
    #     print(f"Citations: {claim.citations}")
    #     print(f"Status: {verification.status}")
    #     print(f"Justification: {verification.justification}")
    #     print()

    # metrics = calculate_grounding_metrics(verifications)

    # feedback = build_revision_feedback(
    #     extracted.claims,
    #     verifications
    # )

    # print("\nGrounding Metrics")
    # print(metrics)

    # print("\nRevision Feedback")
    # print(feedback)

    # for item in final_passages:
    #     print(f"Paper: {item.passage.paper_title}")
    #     print(f"Passage: {item.passage.passage_id}")
    #     print(f"Source type: {item.passage.source_type}")
    #     print(f"Section: {item.passage.section_title}")
    #     print(f"Similarity: {item.passage.similarity:.4f}")
    #     print(f"Relevance: {item.evidence.relevance_score}/10")
    #     print(f"Summary: {item.evidence.summary}")
    #     print(f"Evidence types: {item.evidence.evidence_types}")
    #     print(f"Classification: {item.evidence.classification_justification}")
    #     print()