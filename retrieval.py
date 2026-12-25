""" Retrieve publications and XML documents"""
import time
import requests
import streamlit as st
from bs4 import BeautifulSoup

class QueryResult:
    def __init__(self,title:str,
                 abstract:str,
                 doi:str,
                 authors:str,
                 year:str,
                 pmcid: str = "",
                 is_open_access: bool = False
                 ):
        self.title = title
        self.abstract = abstract
        self.doi = doi
        self.authors = authors
        self.year = year
        self.embedding = None
        self.similarity = None
        self.summary = None
        self.evidence = None
        self.pmcid = pmcid
        self.is_open_access = is_open_access
    

    def __repr__(self):
        return f"Title : {self.title},\n Abstract: {self.abstract} \n"

def fetch_pubmed_abstract(query: str, max_results: int = 1) -> list[QueryResult]:

    api_url = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"

    params = {"query":query, "format":"json","resultType":"core", "pageSize":max_results}

    max_attempts = 3

    try:
        for attempt in range(max_attempts):

            try:
                response = requests.get(
                    api_url,
                    params=params,
                    timeout=30
                )
            except (requests.exceptions.Timeout,
                    requests.exceptions.ConnectionError) as e:
            
                    if attempt == max_attempts - 1:
                        raise
                    print(f"Connection failed: {e}. Retrying...")
                    time.sleep(2 ** attempt)
                    continue

            if response.status_code != 503 or attempt ==  max_attempts - 1:
                break

            print(f"Server unavailable. Retrying ({attempt + 1}/2)...")
            time.sleep(2 ** attempt)

        response.raise_for_status()
        data = response.json()

        results = data["resultList"]["result"]

        papers = []
        for result in results:
            title = result.get("title","")
            abstract = result.get("abstractText","")
            doi = result.get("doi","")
            authors = result.get("authorString","")
            year = result.get("pubYear","")
            pmcid = result.get("pmcid", "")
            is_open_access = result.get("isOpenAccess", "N") == "Y"

            soup = BeautifulSoup(abstract, "html.parser")
            abstract = soup.get_text(separator=" ", strip=True)
            
            paper = QueryResult(title, abstract, doi, authors, year, pmcid, is_open_access)
            papers.append(paper)

        return papers

    except requests.RequestException as e:
        raise RuntimeError(f"Error fetching abstracts: {e}") from e


def fetch_full_text(pmcid: str) -> str | None:

    if not pmcid:
        return None

    api_url = (
        "https://www.ebi.ac.uk/europepmc/webservices/rest/"
        f"{pmcid}/fullTextXML"
    )

    max_attempts = 3
    retryable_statuses = {500, 502, 503, 504}

    try:

        for attempt in range(max_attempts):

            try:
                response = requests.get(
                    api_url,
                    timeout=30
                )

            except (
                requests.exceptions.Timeout,
                requests.exceptions.ConnectionError
            ) as e:

                if attempt == max_attempts - 1:
                    raise

                wait_time = 2 ** attempt

                print(f"Connection failed: {e}")
                print(f"Retrying in {wait_time}s...")

                time.sleep(wait_time)
                continue

            if response.status_code == 404:
                return None

            if (
                response.status_code not in retryable_statuses
                or attempt == max_attempts - 1
            ):
                break

            wait_time = 2 ** attempt

            print(
                f"Server error {response.status_code} "
                f"for {pmcid}. Retrying in {wait_time}s..."
            )

            time.sleep(wait_time)

        response.raise_for_status()

        return response.text

    except requests.RequestException as e:

        raise RuntimeError(
            f"Error fetching full text for {pmcid}: {e}"
        ) from e





# papers = fetch_pubmed_abstract("cancer",10)
# for i in range(len(papers)):
#     print(papers[i])