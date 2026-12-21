from query import generate_search_query
from retrieval import fetch_pubmed_abstract
from embeddings import generate_embedding
from similarity import cosine_similarity,rank_papers
from evidence import summarize_evidence, rerank_papers
from generation import build_context, generate_answer
from validation import extract_citations, validate_citations, generate_references



question = "How does E. coli chemotax?"
query = generate_search_query(question)
print(f"LLM-generated query: {query}")
papers = fetch_pubmed_abstract(query,10)

# for paper in papers:
#     print(paper.title)
#     print(paper.abstract + "\n") 

#Embedding process --------------------------------------------------------

#Cosine similarity between query question and papers -----

##test to make sure cosine similarity function works
# print(cosine_similarity([1, 0], [1, 0]))
# print(cosine_similarity([1, 0], [0, 1]))
# print(cosine_similarity([1, 0], [-1, 0]))
# print(cosine_similarity([1, 1], [1, 0]))

ranked_papers = rank_papers(question, papers, top_k=5)
##for visualizing similarity scores
# for paper in ranked_papers:
#     print(f"Similarity: {paper.similarity:.4f}")
#     print(paper.title)
#     print()

##Testing out summarize_evidence for a pydantic parsed summary
# evidence = summarize_evidence(question, ranked_papers[0])

# print(evidence.summary)
# print(evidence.relevance_score)
# print(evidence.justification)
# print('\n')
# print(type(evidence))

reranked_papers = rerank_papers(question, ranked_papers)

# for paper in reranked_papers:
#     print(paper.title)
#     print(f"Similarity: {paper.similarity:.4f}")
#     print(f"Relevance: {paper.evidence.relevance_score}/10")
#     print(paper.evidence.justification)
#     print()

context = build_context(reranked_papers)

answer = generate_answer(question, context)
citations = extract_citations(answer)

if validate_citations(citations, reranked_papers):
    references = generate_references(citations, reranked_papers)

    print(answer)
    print(references)
else:
    print("Invalid citations detected.")
