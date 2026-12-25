from retrieval import QueryResult, fetch_full_text
from fulltext import ArticleSection, parse_full_text
from chunking import Passage, chunk_sections


def build_passage_pool(
    papers: list[QueryResult],
    xml_by_pmcid: dict[str, str | None] | None = None
) -> list[Passage]:

    all_passages = []

    for index, paper in enumerate(papers, start=1):

        sections = []
        source_type = "full_text"

        source_id = (
            paper.pmcid
            or paper.doi
            or f"Paper{index}"
        )

        if paper.pmcid and paper.is_open_access:

            try:
                if xml_by_pmcid is not None:
                    if paper.pmcid not in xml_by_pmcid:
                        raise ValueError(
                            f"Publication {paper.pmcid} missing from workload."
                        )

                    xml = xml_by_pmcid[paper.pmcid]

                else:
                    xml = fetch_full_text(paper.pmcid)

                if xml:
                    sections = parse_full_text(xml)

            except RuntimeError as e:
                print(f"Full-text retrieval failed: {e}")

        if not sections:

            if not paper.abstract.strip():
                continue

            source_type = "abstract"

            sections = [
                ArticleSection(
                    title="Abstract",
                    text=paper.abstract
                )
            ]

        passages = chunk_sections(
            sections,
            pmcid=paper.pmcid or "",
            source_id=(
                f"{source_id}:ABS"
                if source_type == "abstract"
                else source_id
            )
        )

        for passage in passages:
            passage.paper_title = paper.title
            passage.doi = paper.doi
            passage.source_type = source_type

        all_passages.extend(passages)

        print(f"Paper: {paper.title}")
        print(f"Source type: {source_type}")
        print(f"Passages: {len(passages)}")
        print()

    return all_passages