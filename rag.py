from typing import Any

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_google_genai import ChatGoogleGenerativeAI

from embeddings import get_embeddings
from prompts import get_rag_prompt
from vector_store import FAISSVectorStore


class RAGPipeline:
    """
    Retrieval-Augmented Generation pipeline.

    The pipeline:
    1. Creates embeddings for document chunks.
    2. Stores the embeddings in FAISS.
    3. Retrieves chunks relevant to a question.
    4. Sends the retrieved context to Gemini.
    """

    def __init__(
        self,
        model_name: str = "gemini-3.6-flash",
        temperature: float = 0.2,
        retrieval_count: int = 4,
    ) -> None:
        if retrieval_count < 1:
            raise ValueError(
                "retrieval_count must be greater than zero."
            )

        self.retrieval_count = retrieval_count
        self.embeddings = get_embeddings()

        self.vector_store_manager = FAISSVectorStore(
            embeddings=self.embeddings
        )

        self.llm = ChatGoogleGenerativeAI(
            model=model_name,
            temperature=temperature,
        )

        self.prompt = get_rag_prompt()

        self.answer_chain = (
            self.prompt
            | self.llm
            | StrOutputParser()
        )

    def build_knowledge_base(
        self,
        documents: list[Document],
    ) -> None:
        """Create an in-memory FAISS index from document chunks."""

        if not documents:
            raise ValueError(
                "At least one document chunk is required."
            )

        self.vector_store_manager.create(documents)

    def ask(self, question: str) -> dict[str, Any]:
        """Answer a question using retrieved document context."""

        cleaned_question = question.strip()

        if not cleaned_question:
            raise ValueError("Question cannot be empty.")

        source_documents = self.vector_store_manager.search(
            query=cleaned_question,
            k=self.retrieval_count,
        )

        if not source_documents:
            return {
                "answer": (
                    "I could not find relevant information in the "
                    "uploaded documents."
                ),
                "source_documents": [],
            }

        context = self._format_context(source_documents)

        answer = self.answer_chain.invoke(
            {
                "context": context,
                "question": cleaned_question,
            }
        )

        return {
            "answer": answer,
            "source_documents": source_documents,
        }

    @staticmethod
    def _format_context(
        documents: list[Document],
    ) -> str:
        """Combine retrieved chunks into a context string."""

        context_sections = []

        for index, document in enumerate(documents, start=1):
            source = document.metadata.get(
                "source",
                "Unknown document",
            )

            page = document.metadata.get("page", 0) + 1

            context_sections.append(
                (
                    f"[Source {index}]\n"
                    f"File: {source}\n"
                    f"Page: {page}\n"
                    f"Content:\n{document.page_content}"
                )
            )

        return "\n\n".join(context_sections)
