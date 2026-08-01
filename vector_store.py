from pathlib import Path
from typing import Optional

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings


class FAISSVectorStore:
    """Wrapper around the LangChain FAISS vector store."""

    def __init__(
        self,
        embeddings: Embeddings,
    ) -> None:
        self.embeddings = embeddings
        self.vector_store: Optional[FAISS] = None

    def create(
        self,
        documents: list[Document],
    ) -> FAISS:
        """Create a FAISS index from document chunks."""

        if not documents:
            raise ValueError(
                "Cannot create a vector store without documents."
            )

        self.vector_store = FAISS.from_documents(
            documents=documents,
            embedding=self.embeddings,
        )

        return self.vector_store

    def search(
        self,
        query: str,
        k: int = 4,
    ) -> list[Document]:
        """Find the document chunks most similar to a query."""

        if self.vector_store is None:
            raise RuntimeError(
                "The vector store has not been created."
            )

        if not query.strip():
            raise ValueError("Search query cannot be empty.")

        return self.vector_store.similarity_search(
            query=query,
            k=k,
        )

    def get_retriever(
        self,
        k: int = 4,
    ):
        """Return a LangChain retriever for the current FAISS index."""

        if self.vector_store is None:
            raise RuntimeError(
                "The vector store has not been created."
            )

        return self.vector_store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": k},
        )

    def save(
        self,
        directory: str = "faiss_index",
    ) -> None:
        """Save the FAISS index locally."""

        if self.vector_store is None:
            raise RuntimeError(
                "There is no vector store to save."
            )

        Path(directory).mkdir(
            parents=True,
            exist_ok=True,
        )

        self.vector_store.save_local(directory)

    def load(
        self,
        directory: str = "faiss_index",
    ) -> FAISS:
        """Load a previously saved trusted local FAISS index."""

        index_path = Path(directory)

        if not index_path.exists():
            raise FileNotFoundError(
                f"FAISS index directory not found: {directory}"
            )

        self.vector_store = FAISS.load_local(
            folder_path=directory,
            embeddings=self.embeddings,
            allow_dangerous_deserialization=True,
        )

        return self.vector_store
