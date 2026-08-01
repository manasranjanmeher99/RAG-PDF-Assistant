import hashlib
from pathlib import Path
from typing import BinaryIO, Iterable

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader


def load_uploaded_documents(
    uploaded_files: Iterable[BinaryIO],
) -> list[Document]:
    """Extract text from Streamlit UploadedFile PDF objects."""

    documents: list[Document] = []

    for uploaded_file in uploaded_files:
        try:
            uploaded_file.seek(0)
            pdf_reader = PdfReader(uploaded_file)

            for page_index, page in enumerate(pdf_reader.pages):
                text = page.extract_text()

                if not text or not text.strip():
                    continue

                documents.append(
                    Document(
                        page_content=clean_text(text),
                        metadata={
                            "source": uploaded_file.name,
                            "page": page_index,
                            "file_type": "pdf",
                        },
                    )
                )

        except Exception as error:
            file_name = getattr(
                uploaded_file,
                "name",
                "unknown.pdf",
            )

            raise ValueError(
                f"Could not read '{file_name}': {error}"
            ) from error

    return documents


def split_documents(
    documents: list[Document],
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> list[Document]:
    """Split documents into overlapping chunks."""

    if not documents:
        return []

    if chunk_size <= 0:
        raise ValueError(
            "chunk_size must be greater than zero."
        )

    if chunk_overlap < 0:
        raise ValueError(
            "chunk_overlap cannot be negative."
        )

    if chunk_overlap >= chunk_size:
        raise ValueError(
            "chunk_overlap must be smaller than chunk_size."
        )

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=[
            "\n\n",
            "\n",
            ". ",
            " ",
            "",
        ],
        length_function=len,
        add_start_index=True,
    )

    return text_splitter.split_documents(documents)


def clean_text(text: str) -> str:
    """Remove unnecessary whitespace while preserving paragraphs."""

    cleaned_lines = []

    for line in text.splitlines():
        cleaned_line = " ".join(line.split())

        if cleaned_line:
            cleaned_lines.append(cleaned_line)

    return "\n".join(cleaned_lines)


def calculate_file_signature(
    uploaded_files: Iterable[BinaryIO],
) -> str:
    """Calculate a hash representing the currently selected files."""

    hasher = hashlib.sha256()

    for uploaded_file in uploaded_files:
        file_name = getattr(
            uploaded_file,
            "name",
            "unknown",
        )

        file_size = getattr(
            uploaded_file,
            "size",
            0,
        )

        hasher.update(file_name.encode("utf-8"))
        hasher.update(str(file_size).encode("utf-8"))

        current_position = uploaded_file.tell()

        uploaded_file.seek(0)
        hasher.update(uploaded_file.read())
        uploaded_file.seek(current_position)

    return hasher.hexdigest()


def format_source_name(source: str) -> str:
    """Return only the file name from a source path."""

    return Path(source).name
