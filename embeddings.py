from openai import OpenAI

client = OpenAI()

def generate_embedding(text: str) -> list[float]:
    response = client.embeddings.create(
            input = text,
            model="text-embedding-3-small",
        )

    return response.data[0].embedding


def generate_embeddings(texts: list[str]) -> list[list[float]]:
    if not texts:
        return []
    
    response = client.embeddings.create(
            input = texts,
            model="text-embedding-3-small",
        )
    ordered_embeddings = sorted(
        response.data,
        key=lambda item: item.index
    )

    return [
        item.embedding
        for item in ordered_embeddings
    ]
