import json
import time
from pipeline import run_research


def load_questions(filepath:str) -> list[dict]:
    with open(filepath, "r", encoding="utf-8") as file:
        questions = json.load(file)

    return questions



def evaluate_question(item: dict, max_revisions: int = 2) -> dict:

    question = item["question"]

    start = time.perf_counter()

    result = run_research(question, max_revisions=max_revisions)

    end = time.perf_counter()

    result["id"] = item["id"]
    result["category"] = item["category"]
    result["execution_time"] = end - start

    return result


def save_result(result: dict, filepath: str) -> None:
    with open(filepath, "a", encoding="utf-8") as file:
        file.write(json.dumps(result, ensure_ascii=False) + "\n")

def run_benchmark(questions_filepath: str, results_filepath:str, max_revisions: int = 2) -> None:
    questions = load_questions(questions_filepath)

    for i, item in enumerate(questions, start=1):
        print(f"Evaluating question {i}/{len(questions)}")
        print(f"Question: {item['question']}")

        try:
            result = evaluate_question(item, max_revisions=max_revisions)
            result["status"] = "success"
        except Exception as e:
            result = {
                "id": item["id"],
                "category": item["category"],
                "question": item["question"],
                "status" : "failed",
                "error": str(e)
            }
            print(f"Evaluation failed: {e}")

        save_result(result, results_filepath)

        print("Result saved.")
    print("\nBenchmark completed.")