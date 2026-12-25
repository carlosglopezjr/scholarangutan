"""Parse and structure scientific documents"""
from dataclasses import dataclass
from bs4 import BeautifulSoup

EXCLUDED_SECTIONS = {
    "acknowledgements",
    "acknowledgments",
    "abbreviations",
    "competing interests",
    "conflict of interest",
    "conflicts of interest",
    "funding",
    "open access",
    "author contributions",
    "references",
    "bibliography",
    "data availability",
    "supplementary materials"
}

@dataclass
class ArticleSection:
    title:str
    text:str


def parse_full_text(xml:str) -> list[ArticleSection]:
    soup = BeautifulSoup(xml,"xml")

    body = soup.find("body")

    if body is None:
        return []

    sections = []

    for section in body.find_all("sec", recursive=False):
        sections.extend(parse_section(section))


    return sections

def parse_section(
    section,
    parent_title: str = ""
) -> list[ArticleSection]:

    sections = []

    title_tag = section.find("title", recursive=False)

    title = (
        title_tag.get_text(strip=True)
        if title_tag else "Untitled"
    )

    if title.casefold() in EXCLUDED_SECTIONS:
        return []

    full_title = (
        f"{parent_title} > {title}"
        if parent_title else title
    )

    paragraphs = [
        paragraph
        for paragraph in section.find_all("p")
        if paragraph.find_parent("sec") is section
    ]

    text = "\n\n".join(
        paragraph.get_text(separator=" ", strip=True)
        for paragraph in paragraphs
    )

    if text:
        sections.append(
            ArticleSection(
                title=full_title,
                text=text
            )
        )

    for subsection in section.find_all("sec", recursive=False):

        sections.extend(
            parse_section(subsection, full_title)
        )

    return sections
