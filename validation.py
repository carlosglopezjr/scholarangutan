"""Verify Scientific Claims"""

import re
from retrieval import QueryResult
from pydantic import BaseModel
from openai import OpenAI
from typing import Literal
from collections import Counter
from collections.abc import Sequence
from profiling import timed_call
from concurrent.futures import ThreadPoolExecutor

from functools import partial

from evidence import AssessedPassage


class Claim(BaseModel):
    claim:str
    citations: list[int]
class ExtractedClaims(BaseModel):
    claims: list[Claim]


class ClaimVerification(BaseModel):
    status: Literal[
        "supported",
        "partially_supported",
        "unsupported",
        "contradicted"
    ]
    justification: str

def extract_citations(answer: str) -> list[int]:
    matches = re.findall(r'\[Source\s+(\d+)\]', answer)

    return [int(match) for match in matches]

def validate_citations(
    citations: list[int],
    sources: Sequence[object]
) -> bool:

    return all(
        1 <= citation <= len(sources)
        for citation in citations
    )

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

client = OpenAI()

def extract_claims(answer: str) -> ExtractedClaims:
    response = client.responses.parse(
        model="gpt-6.2-sol",
        instructions="""
            - Extract all scientific claims from the answer.
            - Ensure each claim contains one independently verifiable assertion.
            - Associate each claim with its corresponding citation identifiers.
            - Never invent or reassign citation identifiers.
            - Preserve quantitative findings, qualifications, and uncertainty.
            - Avoid introducing new scientific information.
            - Assign an empty citation list to claims without citations.
            - Extract claims without attempting to verify them yet.

        """,
        input =answer,
        text_format=ExtractedClaims
    )
    if response.output_parsed is None:
        raise RuntimeError("Failed to generate structured evidence.")
    
    return response.output_parsed


def verify_claim(claim:Claim, papers: list[QueryResult]) -> ClaimVerification:
    sources = []
    if not claim.citations:
        return ClaimVerification(
            status="unsupported",
            justification="The claim contains no citations."
        )
    if not validate_citations(claim.citations, papers):
        return ClaimVerification(
            status="unsupported",
            justification="The claim contains invavlid citation identifiers."
        )
    for citation in sorted(set(claim.citations)):
        paper = papers[citation - 1]
        source = f"""

        [Source {citation}]
        Title: {paper.title}
        Abstract: {paper.abstract}
        """
        sources.append(source)
    context = "\n\n".join(sources)

    response = client.responses.parse(
            model="gpt-6.2-sol",
            instructions="""
            Evaluate whether the scientific claim is supported
            by the supplied abstracts.

            Classify the claim as:

            - supported: The evidence supports the entire claim.
            - partially_supported: The evidence supports only part of the claim.
            - unsupported: The evidence does not establish the claim.
            - contradicted: The evidence directly conflicts with the claim.

            Preserve experimental limitations and scientific uncertainty.
            Do not use external knowledge.
            Provide a concise justification for the classification.
            """,
            input=f"""

            Scientific claim: {claim.claim}

            Supplied evidence:
            {context}
            """,
            text_format=ClaimVerification
    )
    if response.output_parsed is None:
        raise RuntimeError("Failed to generate structured evidence.")
    
    return response.output_parsed

def verify_passage_claim(
    claim: Claim,
    passages: list[AssessedPassage]
) -> ClaimVerification:

    if not claim.citations:
        return ClaimVerification(
            status="unsupported",
            justification="The claim contains no citations."
        )

    if not validate_citations(claim.citations, passages):
        return ClaimVerification(
            status="unsupported",
            justification="Invalid passage citation identifiers."
        )

    sources = []

    for citation in sorted(set(claim.citations)):

        passage = passages[citation - 1].passage

        source = f"""
            [Source {citation}]
            Publication: {passage.paper_title}
            Passage ID: {passage.passage_id}
            Section: {passage.section_title}
            Source type: {passage.source_type}

            Original passage:
            {passage.text}
        """

        sources.append(source)

    context = "\n\n".join(sources)

    response = client.responses.parse(
        model="gpt-6.2-sol",
        instructions="""
            Evaluate whether the scientific claim is supported
            by the supplied original scientific passages.

            Classify the claim as:

            - supported: The evidence supports the entire claim.
            - partially_supported: The evidence supports only
              part of the claim.
            - unsupported: The evidence does not establish
              the claim.
            - contradicted: The evidence directly conflicts
              with the claim.

            Requirements:
            - Preserve experimental conditions and limitations.
            - Distinguish background knowledge from findings
              of the current study.
            - Distinguish hypotheses from demonstrated results.
            - Check quantitative findings and units.
            - Avoid generalizing beyond the studied conditions.
            - Do not apply findings from one organism to another
              without supporting evidence.
            - Acknowledge insufficient passage context.
            - Do not use external knowledge.
            - Provide a concise justification.
        """,
        input=f"""
            Scientific claim:
            {claim.claim}

            Cited evidence:
            {context}
        """,
        text_format=ClaimVerification
    )

    if response.output_parsed is None:
        raise RuntimeError("Failed to verify scientific claim.")

    return response.output_parsed

def verify_passage_claims_concurrently(
    claims: list[Claim],
    passages: list[AssessedPassage],
    max_workers: int = 4
) -> list[ClaimVerification]:

    verifier = partial(
        verify_passage_claim,
        passages=passages
    )

    with ThreadPoolExecutor(
        max_workers=max_workers
    ) as executor:

        verifications = list(
            executor.map(verifier, claims)
        )

    return verifications


def calculate_grounding_metrics(verifications: list[ClaimVerification]) -> dict:

    statuses = [verification.status for verification in verifications]
    counts = Counter(statuses)
    total_claims = counts.total()

    support_rate = ( counts["supported"] / total_claims if total_claims > 0 else None)

    metrics = {
        "total_claims" : total_claims,
        "supported" : counts["supported"],
        "partially_supported" : counts["partially_supported"],
        "unsupported" : counts["unsupported"],
        "contradicted" : counts["contradicted"],
        "full_support_rate" : support_rate
    }

    return metrics


def build_revision_feedback(claims: list[Claim], verifications: list[ClaimVerification]) -> str:
    feedback = []
    for claim, verification in zip(claims,verifications, strict=True):
        if verification.status == "supported":
            continue
        entry = f"""
        Claim: {claim.claim}
        Citations: {claim.citations}
        Status: {verification.status}
        Justification: {verification.justification}
        """

        feedback.append(entry)

    return "\n\n".join(feedback)

def evaluate_answer(
    answer: str,
    papers: list[QueryResult],
    evaluation_times: dict | None = None,
    max_workers: int = 4
) -> tuple:
    
    if evaluation_times is None:
        evaluation_times = {}

    extracted = timed_call(
    evaluation_times,
    "claim_extraction",
    extract_claims,
    answer
    )

    verifications = timed_call(
        evaluation_times,
        "claim_verification",
        verify_claims_concurrently,
        extracted.claims,
        papers,
        max_workers=max_workers
    )


    metrics = timed_call(
        evaluation_times,
        "grounding_metrics",
        calculate_grounding_metrics,
        verifications
    )
    feedback = timed_call(
        evaluation_times,
        "feedback_construction",
        build_revision_feedback,
        extracted.claims,
        verifications
    )
    print(metrics)
    print(feedback)

    return extracted, verifications, metrics, feedback

def is_better_answer(candidate_metrics: dict, best_metrics:dict) -> bool:
    if candidate_metrics["total_claims"] == 0:
        return False

    if best_metrics["total_claims"] == 0:
        return True

    if candidate_metrics["unsupported"] > best_metrics["unsupported"]:
        return False 

    if candidate_metrics["contradicted"] > best_metrics["contradicted"]:
        return False

    return (candidate_metrics["full_support_rate"],candidate_metrics["supported"]) > (best_metrics["full_support_rate"],best_metrics["supported"])

    
def verify_claims_concurrently(claims: list[Claim], papers: list[QueryResult], max_workers: int) -> list[ClaimVerification]:
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        verifications = list(executor.map(
            lambda claim: verify_claim(claim,papers),
            claims
            )
        )
        return verifications

def generate_passage_references(
    citations: list[int],
    passages: list[AssessedPassage]
) -> str:

    if not validate_citations(citations, passages):
        raise ValueError("Invalid passage citation identifiers.")

    references = []

    for citation in sorted(set(citations)):

        passage = passages[citation - 1].passage

        doi_url = (
            f"https://doi.org/{passage.doi}"
            if passage.doi else "Unavailable"
        )

        reference = f"""
            [Source {citation}]
            Title: {passage.paper_title}
            Passage ID: {passage.passage_id}
            Section: {passage.section_title}
            Word range: {passage.start_word}-{passage.end_word}
            Source type: {passage.source_type}
            PMCID: {passage.pmcid}
            DOI: {doi_url}
        """

        references.append(reference)

    return "\n\n".join(references)

def evaluate_passage_answer(
    answer: str,
    passages: list[AssessedPassage],
    max_workers: int = 4
) -> tuple:

    extracted = extract_claims(answer)

    if not extracted.claims:
        raise RuntimeError("No scientific claims extracted.")

    verifications = verify_passage_claims_concurrently(
        extracted.claims,
        passages,
        max_workers=max_workers
    )

    metrics = calculate_grounding_metrics(verifications)

    feedback = build_revision_feedback(
        extracted.claims,
        verifications
    )

    return extracted, verifications, metrics, feedback
