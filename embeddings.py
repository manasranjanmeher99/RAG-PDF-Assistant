import os

from langchain_google_genai import GoogleGenerativeAIEmbeddings


DEFAULT_EMBEDDING_MODEL = "models/gemini-embedding-001"


def get_embeddings(
    model_name: str = DEFAULT_EMBEDDING_MODEL,
) -> GoogleGenerativeAIEmbeddings:
    """Create the Google Gemini embedding client."""

    api_key = os.getenv("GOOGLE_API_KEY")

    if not api_key:
        raise EnvironmentError(
            "GOOGLE_API_KEY was not found. "
            "Create a .env file and add your Gemini API key."
        )

    return GoogleGenerativeAIEmbeddings(
        model=model_name,
        google_api_key=api_key,
    )
