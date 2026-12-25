from dataclasses import dataclass
from fulltext import ArticleSection


@dataclass
class Passage:
    passage_id: str
    pmcid: str
    section_title: str
    text: str
    start_word: int
    end_word: int
    similarity: float = 0.0
    paper_title: str = ""
    doi: str = ""
    source_type: str = "full_text"

def chunk_sections(
    sections: list[ArticleSection],
    pmcid: str,
    chunk_size: int = 250,
    overlap: int = 40,
    source_id: str | None = None
) -> list[Passage]:

    if not 0 <= overlap < chunk_size:
        raise ValueError("Invalid chunk size or overlap.")

    passages = []

    stride = chunk_size - overlap

    for section_index, section in enumerate(sections, start=1):

        words = section.text.split()

        for chunk_index, start in enumerate(
            range(0, len(words), stride),
            start=1
        ):

            end = min(start + chunk_size, len(words))

            chunk = " ".join(words[start:end])

            passage = Passage(
                passage_id=f"{source_id or pmcid}:S{section_index}:P{chunk_index}",
                pmcid=pmcid,
                section_title=section.title,
                text=chunk,
                start_word=start,
                end_word=end
            )

            passages.append(passage)

            if end == len(words):
                break

    return passages