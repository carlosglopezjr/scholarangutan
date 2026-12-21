import numpy as np
from numpy import linalg as LA
from retrieval import QueryResult
from embeddings import generate_embedding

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


    