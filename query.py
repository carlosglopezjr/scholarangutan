from openai import OpenAI

def generate_search_query(question: str) -> str:
    client = OpenAI()
    response = client.responses.create(
        model="gpt-6.2-sol",
        instructions="""
                    Convert the research question into a Boolean search query
                    compatible with Europe PMC.

                    Requirements:
                    - Use relevant scientific keywords and synonyms.
                    - Use AND and OR to combine search terms.
                    - Return a single line of plain text.
                    - Do not use Markdown, bullet points, or explanations.

                    Example:
                    Question: How does aging affect skeletal muscle?
                    Output: (aging OR ageing) AND "skeletal muscle"
                    """,
        input = question
    )
    return response.output_text