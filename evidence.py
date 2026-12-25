#Evidence summarization and reranking
from openai import OpenAI
from retrieval import QueryResult
from pydantic import BaseModel,Field
from dataclasses import dataclass
from chunking import Passage
from typing import Literal
from embeddings import generate_embeddings
from similarity import cosine_similarity


class EvidenceResult(BaseModel):
    summary: str
    relevance_score: int = Field(ge = 0, le=10)
    justification: str


EvidenceType = Literal[
    "background",
    "experimental_finding",
    "computational_finding",
    "experimental_method",
    "hypothesis",
    "limitation",
    "unclear"
]


class PassageEvidenceResult(EvidenceResult):

    evidence_types: list[EvidenceType] = Field(
        min_length=1
    )

    classification_justification: str

@dataclass
class AssessedPassage:
    passage: Passage
    evidence: PassageEvidenceResult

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

def summarize_passage(
    question: str,
    passage: Passage
) -> PassageEvidenceResult:

    response = client.responses.parse(
        model="gpt-6.2-sol",
        instructions="""
            Evaluate the scientific passage in relation
            to the research question.

            Requirements:
            - Extract relevant scientific findings.
            - Preserve experimental conditions and limitations.
            - Distinguish findings from hypotheses.
            - Exclude unrelated information.
            - Acknowledge insufficient context.
            - Do not introduce information absent from
              the supplied passage.

            Assign a relevance score from 0 to 10:

            0: Completely unrelated.
            1-3: Indirectly related.
            4-6: Partially addresses the question.
            7-8: Provides substantial relevant evidence.
            9-10: Provides evidence central to answering
                  the question.

            Justify the assigned relevance score.
            Classify the relevant evidence using one or more
            of the following categories:

            - background: Established scientific knowledge or
            findings attributed to previous literature.

            - experimental_finding: Observations or measurements
            reported from the current study's experiments.

            - computational_finding: Results or predictions
            obtained from computational or mathematical models.

            - experimental_method: Experimental procedures,
            measurement techniques, or study design.

            - hypothesis: Proposed explanations or mechanisms
            that have not been established.

            - limitation: Explicit scientific qualifications
            or restrictions on the interpretation of findings.

            - unclear: Insufficient context to classify the evidence.

            Distinguish the current study's findings from findings
            attributed to previous publications.

            Do not classify a passage solely based on its section
            heading.

            Provide a justification for the assigned categories.
        """,
        input=f"""
            Research question: {question}

            Publication: {passage.paper_title}

            Passage ID: {passage.passage_id}

            Section: {passage.section_title}

            Original passage:
            {passage.text}
        """,
        text_format=PassageEvidenceResult
    )

    if response.output_parsed is None:
        raise RuntimeError(
            "Failed to generate structured passage evidence."
        )

    return response.output_parsed


def rerank_papers(question: str, papers: list[QueryResult], top_k: int = 5) -> list[QueryResult]:

    processed_papers = []
    for paper in papers:
        paper.evidence = summarize_evidence(question, paper)
        processed_papers.append(paper)

    reranked_papers = sorted(processed_papers, key=lambda paper: (paper.evidence.relevance_score, paper.similarity,), reverse=True)

    return reranked_papers[:top_k]

def rerank_passages(
    question: str,
    passages: list[Passage],
    top_k: int = 5
) -> list[AssessedPassage]:

    assessed_passages = []

    for passage in passages:

        evidence = summarize_passage(
            question,
            passage
        )

        assessed_passages.append(
            AssessedPassage(
                passage=passage,
                evidence=evidence
            )
        )

    reranked = sorted(
        assessed_passages,
        key=lambda item: (
            item.evidence.relevance_score,
            item.passage.similarity
        ),
        reverse=True
    )

    return reranked[:top_k]


def deduplicate_evidence(
    assessed_passages: list[AssessedPassage],
    top_k: int = 5,
    threshold: float = 0.92
) -> list[AssessedPassage]:

    if not assessed_passages or top_k <= 0:
        return []

    summaries = [
        item.evidence.summary or item.passage.text
        for item in assessed_passages
    ]

    embeddings = generate_embeddings(summaries)

    selected = []

    for item, embedding in zip(
        assessed_passages,
        embeddings,
        strict=True
    ):

        redundant = False

        for existing_item, existing_embedding in selected:

            same_publication = (
                item.passage.passage_id.rsplit(":S", 1)[0]
                == existing_item.passage.passage_id.rsplit(":S", 1)[0]
            )

            same_evidence_types = (
                set(item.evidence.evidence_types)
                == set(existing_item.evidence.evidence_types)
            )

            if not same_publication or not same_evidence_types:
                continue

            similarity = cosine_similarity(
                embedding,
                existing_embedding
            )

            if similarity >= threshold:

                print(
                    f"Potentially redundant passage: "
                    f"{item.passage.passage_id}"
                )

                print(
                    f"Similar to: "
                    f"{existing_item.passage.passage_id}"
                )

                print(f"Similarity: {similarity:.4f}")

                redundant = True
                break

        if not redundant:
            selected.append((item, embedding))

        if len(selected) == top_k:
            break

    return [item for item, embedding in selected]