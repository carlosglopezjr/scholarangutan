from pipeline import run_research
from evaluation import (load_questions, 
                        evaluate_question, 
                        save_result,
                        run_benchmark,)
import json
from analysis import (load_results,
                       summarize_results,
                         plot_grounding,
                         plot_execution_time,
                         plot_claim_correction
                    )


if __name__ == "__main__":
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


    questions = load_questions("benchmarks/questions.json")
    result = evaluate_question(questions[0])

    total = result["execution_time"]

    print("\nPipeline Performance Breakdown")
    print("-" * 50)

    for stage, elapsed in sorted(
        result["stage_times"].items(),
        key=lambda item: item[1],
        reverse=True
    ):
        percentage = elapsed / total * 100

        print(f"{stage:<25} {elapsed:>7.2f}s ({percentage:>5.1f}%)")

    print("-" * 50)
    print(f"Total execution time: {total:.2f}s")

    save_result(result, "benchmarks/results/profile.jsonl")

    