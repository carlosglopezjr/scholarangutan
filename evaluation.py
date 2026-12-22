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