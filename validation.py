import re
from retrieval import QueryResult
from pydantic import BaseModel
from openai import OpenAI
from typing import Literal
from collections import Counter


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

def evaluate_answer(answer:str, papers: list[QueryResult]) -> tuple:
    extracted = extract_claims(answer)
    verifications = []
    for claim in extracted.claims:
        verification = verify_claim(claim,papers)
        verifications.append(verification)

    metrics = calculate_grounding_metrics(verifications)
    feedback = build_revision_feedback(extracted.claims, verifications)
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

    

