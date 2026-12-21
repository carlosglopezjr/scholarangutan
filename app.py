from query import generate_search_query
from retrieval import fetch_pubmed_abstract
from embeddings import generate_embedding
from similarity import cosine_similarity




question = "How does E. coli chemotax?"
query = generate_search_query(question)
print(f"LLM-generated query: {query}")
papers = fetch_pubmed_abstract(query,10)

# for paper in papers:
#     print(paper.title)
#     print(paper.abstract + "\n") 

#Embedding process

vector = generate_embedding(question)

print(type(vector))
print(len(vector))
print(vector[:10])

#Cosine similarity between query question and papers
print(cosine_similarity([1, 0], [1, 0]))
print(cosine_similarity([1, 0], [0, 1]))
print(cosine_similarity([1, 0], [-1, 0]))
print(cosine_similarity([1, 1], [1, 0]))