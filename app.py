import streamlit as st
from dotenv import load_dotenv

from rag import RAGPipeline
from utils import (
    calculate_file_signature,
    format_source_name,
    load_uploaded_documents,
    split_documents,
)

load_dotenv()

st.set_page_config(
    page_title="PDF RAG Assistant",
    page_icon="📚",
    layout="wide",
)

st.title("📚 PDF RAG Assistant")
st.caption(
    "Upload PDF documents and ask questions based only on their content."
)


def initialize_session_state() -> None:
    """Initialize values used across Streamlit reruns."""

    default_values = {
        "rag_pipeline": None,
        "messages": [],
        "processed_file_signature": None,
        "document_count": 0,
        "chunk_count": 0,
    }

    for key, value in default_values.items():
        if key not in st.session_state:
            st.session_state[key] = value


def clear_knowledge_base() -> None:
    """Remove the current vector store and conversation history."""

    st.session_state.rag_pipeline = None
    st.session_state.messages = []
    st.session_state.processed_file_signature = None
    st.session_state.document_count = 0
    st.session_state.chunk_count = 0


initialize_session_state()

with st.sidebar:
    st.header("Document settings")

    uploaded_files = st.file_uploader(
        "Upload PDF documents",
        type=["pdf"],
        accept_multiple_files=True,
        help="You can upload one or more PDF documents.",
    )

    chunk_size = st.number_input(
        "Chunk size",
        min_value=300,
        max_value=3000,
        value=1000,
        step=100,
        help="Maximum approximate number of characters in each chunk.",
    )

    chunk_overlap = st.number_input(
        "Chunk overlap",
        min_value=0,
        max_value=1000,
        value=200,
        step=50,
        help="Characters shared between consecutive chunks.",
    )

    retrieval_count = st.slider(
        "Retrieved chunks",
        min_value=1,
        max_value=10,
        value=4,
        help="Number of relevant document chunks sent to Gemini.",
    )

    process_button = st.button(
        "Process documents",
        type="primary",
        use_container_width=True,
    )

    clear_button = st.button(
        "Clear knowledge base",
        use_container_width=True,
    )

    if clear_button:
        clear_knowledge_base()
        st.success("Knowledge base cleared.")

    if st.session_state.rag_pipeline is not None:
        st.divider()
        st.subheader("Knowledge base")

        st.metric(
            "PDF files",
            st.session_state.document_count,
        )

        st.metric(
            "Text chunks",
            st.session_state.chunk_count,
        )

if process_button:
    if not uploaded_files:
        st.warning("Upload at least one PDF document before processing.")

    elif chunk_overlap >= chunk_size:
        st.error("Chunk overlap must be smaller than chunk size.")

    else:
        current_signature = calculate_file_signature(uploaded_files)

        try:
            with st.status(
                "Building the knowledge base...",
                expanded=True,
            ) as status:
                st.write("Reading PDF documents...")

                documents = load_uploaded_documents(uploaded_files)

                if not documents:
                    raise ValueError(
                        "No readable text was found in the uploaded PDFs."
                    )

                st.write("Splitting documents into chunks...")

                chunks = split_documents(
                    documents=documents,
                    chunk_size=int(chunk_size),
                    chunk_overlap=int(chunk_overlap),
                )

                if not chunks:
                    raise ValueError(
                        "The documents could not be split into text chunks."
                    )

                st.write("Creating Gemini embeddings and FAISS index...")

                rag_pipeline = RAGPipeline(
                    retrieval_count=retrieval_count
                )

                rag_pipeline.build_knowledge_base(chunks)

                st.session_state.rag_pipeline = rag_pipeline
                st.session_state.processed_file_signature = current_signature
                st.session_state.document_count = len(uploaded_files)
                st.session_state.chunk_count = len(chunks)
                st.session_state.messages = []

                status.update(
                    label="Knowledge base created successfully.",
                    state="complete",
                    expanded=False,
                )

            st.success(
                f"Processed {len(uploaded_files)} PDF file(s) "
                f"into {len(chunks)} searchable chunks."
            )

        except Exception as error:
            clear_knowledge_base()
            st.error(f"Document processing failed: {error}")

if uploaded_files and st.session_state.processed_file_signature:
    current_signature = calculate_file_signature(uploaded_files)

    if current_signature != st.session_state.processed_file_signature:
        st.info(
            "The selected files have changed. Click "
            "'Process documents' to rebuild the knowledge base."
        )

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

        if message.get("sources"):
            with st.expander("Sources"):
                for source in message["sources"]:
                    st.markdown(
                        f"- **{source['file']}**, page "
                        f"{source['page']}"
                    )

question = st.chat_input(
    "Ask a question about the uploaded documents..."
)

if question:
    if st.session_state.rag_pipeline is None:
        st.warning(
            "Upload and process PDF documents before asking questions."
        )
        st.stop()

    st.session_state.messages.append(
        {
            "role": "user",
            "content": question,
        }
    )

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching documents and generating answer..."):
                result = st.session_state.rag_pipeline.ask(question)

            answer = result["answer"]
            source_documents = result["source_documents"]

            st.markdown(answer)

            formatted_sources = []

            if source_documents:
                with st.expander("Sources"):
                    seen_sources = set()

                    for document in source_documents:
                        file_name = format_source_name(
                            document.metadata.get(
                                "source",
                                "Unknown document",
                            )
                        )

                        page_number = (
                            document.metadata.get("page", 0) + 1
                        )

                        source_key = (file_name, page_number)

                        if source_key in seen_sources:
                            continue

                        seen_sources.add(source_key)

                        formatted_sources.append(
                            {
                                "file": file_name,
                                "page": page_number,
                            }
                        )

                        st.markdown(
                            f"- **{file_name}**, page {page_number}"
                        )

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": answer,
                    "sources": formatted_sources,
                }
            )

        except Exception as error:
            error_message = (
                "I could not generate an answer. "
                f"Error: {error}"
            )

            st.error(error_message)

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": error_message,
                    "sources": [],
                }
            )
