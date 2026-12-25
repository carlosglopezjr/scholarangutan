from dataclasses import dataclass

from query import generate_search_query
from retrieval import QueryResult, fetch_pubmed_abstract, fetch_full_text
from similarity import rank_papers


@dataclass
class ResearchWorkload:
    question: str
    search_query: str
    papers: list[QueryResult]
    xml_by_pmcid: dict[str, str | None]


def prepare_research_workload(
    question: str,
    max_results: int = 10,
    top_k: int = 5
) -> ResearchWorkload:

    query = generate_search_query(question)

    papers = fetch_pubmed_abstract(
        query,
        max_results
    )

    ranked_papers = rank_papers(
        question,
        papers,
        top_k=top_k
    )

    if not ranked_papers:
        raise RuntimeError("No publications retrieved.")

    xml_by_pmcid = {}

    for paper in ranked_papers:

        if paper.pmcid and paper.is_open_access:

            if paper.pmcid not in xml_by_pmcid:

                xml_by_pmcid[paper.pmcid] = fetch_full_text(
                    paper.pmcid
                )

    return ResearchWorkload(
        question=question,
        search_query=query,
        papers=ranked_papers,
        xml_by_pmcid=xml_by_pmcid
    )