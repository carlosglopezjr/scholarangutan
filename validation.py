import re
from retrieval import QueryResult

def extract_citations(answer: str) -> list[int]:
    matches = re.findall(r'\[Source\s+(\d+)\]', answer)

    return [int(match) for match in matches]

def validate_citations(citations: list[int], papers: list[QueryResult]) -> bool:
    if not citations:
        return False

    for citation in citations:
        if citation < 1 or citation > len(papers):
            return False

    return True

def generate_references(citations: list[int], papers: list[QueryResult])-> str:
    results = []
    unique_citations = sorted(set(citations))
    for citation in unique_citations:
        paper = papers[citation - 1]
        doi_url = (
            f"https://doi.org/{paper.doi}"
            if paper.doi else "DOI unavailable"
        )
        result = f"""
        [Source {citation}]
        Title: {paper.title}
        Authors: {paper.authors}
        Year: {paper.year}
        DOI: {doi_url}
        """
        results.append(result)

    return "\n\n".join(results)