#Evidence summarization and reranking
from openai import OpenAI
from retrieval import QueryResult
from pydantic import BaseModel,Field

class EvidenceResult(BaseModel):
    summary: str
    relevance_score: int = Field(ge = 0, le=10)
    justification: str


client = OpenAI()
def summarize_evidence(question: str, paper: QueryResult) -> EvidenceResult:

    response = client.responses.parse(
        model="gpt-6.2-sol",
        instructions="""
            Analyze the abstract in the context of the research question.

            Summarization requirements:
            - Extract relevant scientific findings.
            - Exclude unrelated information.
            - Preserve scientific qualifications.
            - Acknowledge insufficient evidence.
            - Do not introduce unsupported information.

            Assign an integer relevance score from 0 to 10:

            0: Completely unrelated.
            1-3: Indirectly related with little useful evidence.
            4-6: Partially addresses the research question.
            7-8: Provides substantial relevant evidence.
            9-10: Provides evidence central to answering the question.

            Base the score on scientific findings, not merely keywords.
            Provide a concise justification for the assigned score.
        """,
        input =f"""
            Research question: {question}

            Paper title: {paper.title}

            Abstract: {paper.abstract}
        """,
        text_format=EvidenceResult
    )
    if response.output_parsed is None:
        raise RuntimeError("Failed to generate structured evidence.")
    
    return response.output_parsed


def rerank_papers(question: str, papers: list[QueryResult], top_k: int = 5) -> list[QueryResult]:

    processed_papers = []
    for paper in papers:
        paper.evidence = summarize_evidence(question, paper)
        processed_papers.append(paper)

    reranked_papers = sorted(processed_papers, key=lambda paper: (paper.evidence.relevance_score, paper.similarity,), reverse=True)

    return reranked_papers[:top_k]