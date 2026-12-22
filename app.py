from pipeline import run_research
from evaluation import load_questions, evaluate_question


if __name__ == "__main__":
    question = "How does E. coli chemotax?"

    result = run_research(
        question="How does E. coli chemotax?",
        max_revisions=2)

    print("\nFinal answer:\n")
    print(result["final_answer"])

    print("\nOriginal metrics:", result["original_metrics"])
    print("Final metrics:", result["final_metrics"])

    print("Revisions:", result["revisions"])
    print("Selected revision:", result["selected_revision"])


    # questions = load_questions("benchmarks/questions.json")

    # for item in questions:
    #     print(item["id"], item["question"])

    questions = load_questions("benchmarks/questions.json")

    result = evaluate_question(questions[0])

    print(f"Question: {result['question']}")
    print(f"Category: {result['category']}")
    print(f"Execution time: {result['execution_time']:.2f}s")
    print(f"Original metrics: {result['original_metrics']}")
    print(f"Final metrics: {result['final_metrics']}")
    print(f"Revisions: {result['revisions']}")