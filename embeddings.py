from openai import OpenAI

def generate_embedding(text: str) -> list[float]:
    client = OpenAI()
    response = client.embeddings.create(
            input = text,
            model="text-embedding-3-small",
        )

    return response.data[0].embedding
