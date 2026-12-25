"Calculate similarity and rank evidence"
import numpy as np
from numpy import linalg as LA
from retrieval import QueryResult
from embeddings import generate_embedding
from chunking import Passage
from collections import defaultdict
import re

def cosine_similarity(a:list[float], b:list[float]) -> float:
    if len(a) != len(b):
        raise ValueError("Vector dimensions must match.")
    num = np.dot(a,b)
    denom = LA.norm(a,2) * LA.norm(b,2)

    if denom == 0:
        raise ValueError("Cosine similarity requires nonzero vectors.")

    return num / denom

def rank_papers(question: str, papers: list[QueryResult], top_k:int = 5) -> list[QueryResult]:
    #generate question embedding
    question_embedding = generate_embedding(question)

    valid_papers = []
    #iterate through the retrieved papers while skipping papers with empty abstracts
    for paper in papers:
        if paper.abstract == "":
            continue
        #generate each papers embedding, combinging the title and abstract
        paper.embedding = generate_embedding(paper.title + "\n\n" + paper.abstract)
        paper.similarity = cosine_similarity(question_embedding,paper.embedding)
        valid_papers.append(paper)

    ranked_papers = sorted(valid_papers, key=lambda paper: paper.similarity, reverse=True)

    return ranked_papers[:top_k]

from chunking import Passage
from embeddings import generate_embeddings


def rank_passages(
    question: str,
    passages: list[Passage],
    top_k: int = 5
) -> list[Passage]:

    if not passages or top_k <= 0:
        return []

    texts = [question]

    for passage in passages:
        texts.append(
            f"{passage.section_title}\n{passage.text}"
        )

    embeddings = generate_embeddings(texts)

    question_embedding = embeddings[0]
    passage_embeddings = embeddings[1:]

    for passage, embedding in zip(
        passages,
        passage_embeddings,
        strict=True
    ):
        passage.similarity = cosine_similarity(
            question_embedding,
            embedding
        )

    ranked_passages = sorted(
        passages,
        key=lambda passage: passage.similarity,
        reverse=True
    )

    return ranked_passages[:top_k]

def select_passage_candidates(
    ranked_passages: list[Passage],
    global_k: int = 10,
    per_paper_k: int = 2,
    results_k: int = 1
) -> list[Passage]:

    candidates = {
        passage.passage_id: passage
        for passage in ranked_passages[:global_k]
    }

    publications = defaultdict(list)

    for passage in ranked_passages:

        publication_id = (
            passage.pmcid
            or passage.doi
            or passage.passage_id.rsplit(":S", 1)[0]
        )

        publications[publication_id].append(passage)

    for passages in publications.values():

        for passage in passages[:per_paper_k]:
            candidates[passage.passage_id] = passage

        results_passages = [
            passage
            for passage in passages
            if re.search(
                r"\bresults?\b",
                passage.section_title.casefold()
            )
        ]

        for passage in results_passages[:results_k]:
            candidates[passage.passage_id] = passage

    return sorted(
        candidates.values(),
        key=lambda passage: passage.similarity,
        reverse=True
    )
    