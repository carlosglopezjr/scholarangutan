""" PubMed abstract fetching"""

import requests
import streamlit as st
from bs4 import BeautifulSoup

class QueryResult:
    def __init__(self,title:str, abstract:str, doi:str, authors:str, year:str):
        self.title = title
        self.abstract = abstract
        self.doi = doi
        self.authors = authors
        self.year = year

    def __repr__(self):
        return f"Title : {self.title},\n Abstract: {self.abstract} \n"

def fetch_pubmed_abstract(query: str, max_results: int = 1) -> list[QueryResult]:

    api_url = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"

    params = {"query":query, "format":"json","resultType":"core", "pageSize":max_results}

    try:
        response = requests.get(api_url, params = params)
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

            soup = BeautifulSoup(abstract, "html.parser")
            abstract = soup.get_text(separator=" ", strip=True)
            
            paper = QueryResult(title, abstract, doi, authors, year)
            papers.append(paper)

        return papers

    except requests.RequestException as e:
        raise RuntimeError(f"Error fetching abstracts: {e}") from e



# papers = fetch_pubmed_abstract("cancer",10)
# for i in range(len(papers)):
#     print(papers[i])