# 📄 PDF-RAG-Assistant

> An AI-powered PDF Question Answering application built with **LangChain**, **Google Gemini**, **FAISS**, and **Streamlit**. Upload PDF documents, ask questions in natural language, and receive accurate, context-aware answers using Retrieval-Augmented Generation (RAG).

<p align="center">
  <img src="screenshots/output.png" alt="PDF-RAG-Assistant" width="800">
</p>

---

## 🚀 Features

- 📄 Upload and process PDF documents
- 🤖 AI-powered Question Answering
- 🔍 Retrieval-Augmented Generation (RAG)
- 🧠 Google Gemini LLM
- 📚 FAISS Vector Database
- 💬 Streamlit Chat Interface
- 📑 Source-aware responses
- ⚡ Fast semantic document retrieval
- 🔒 Secure API key management using `.env`

---

## 🛠️ Tech Stack

| Technology | Purpose |
|------------|---------|
| Python | Programming Language |
| Streamlit | Web Application |
| LangChain | LLM Framework |
| Google Gemini | Large Language Model |
| Google Generative AI Embeddings | Text Embeddings |
| FAISS | Vector Database |
| PyPDF | PDF Processing |
| Python Dotenv | Environment Variables |

---

# 📂 Project Structure

```text
PDF-RAG-Assistant/
│
├── notebooks/
│   └── RAG1.ipynb                 # Development notebook
│
├── sample_data/
│   └── functions-inpython.pdf     # Sample PDF
│
├── screenshots/
│   ├── home.png
│   ├── upload.png
│   ├── chat.png
│   └── output.png
│
├── app.py                         # Streamlit application
├── rag.py                         # RAG pipeline
├── embeddings.py                  # Embedding model
├── vector_store.py                # FAISS vector store
├── prompts.py                     # Prompt template
├── utils.py                       # Helper functions
│
├── requirements.txt
├── README.md
└── .gitignore
```

---

# ⚙️ Installation

## 1️⃣ Clone the Repository

```bash
git clone https://github.com/manasranjanmeher99/PDF-RAG-Assistant.git
```

```bash
cd PDF-RAG-Assistant
```

---

## 2️⃣ Create Virtual Environment

### Windows

```bash
python -m venv .venv

.venv\Scripts\activate
```

### Linux / macOS

```bash
python3 -m venv .venv

source .venv/bin/activate
```

---

## 3️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 4️⃣ Configure Environment Variables

Create a **.env** file inside the project directory.

```env
GOOGLE_API_KEY=YOUR_GOOGLE_GEMINI_API_KEY
```

---

## 5️⃣ Run the Application

```bash
streamlit run app.py
```

---

# 📷 Application Preview

## 🏠 Home Page

![Home](screenshots/home.png)

---

## 📤 Upload PDF

![Upload](screenshots/upload.png)

---

## 💬 Chat Interface

![Chat](screenshots/chat.png)

---

## ✅ Generated Answer

![Output](screenshots/output.png)

---

# 🔄 Workflow

```text
              Upload PDF
                   │
                   ▼
         Extract Text from PDF
                   │
                   ▼
          Split into Chunks
                   │
                   ▼
     Generate Gemini Embeddings
                   │
                   ▼
      Store Embeddings in FAISS
                   │
                   ▼
            Semantic Search
                   │
                   ▼
        Retrieve Relevant Chunks
                   │
                   ▼
          Google Gemini LLM
                   │
                   ▼
          Generate Final Answer
```

---

# 📁 Main Files

| File | Description |
|------|-------------|
| app.py | Streamlit application |
| rag.py | Main RAG pipeline |
| embeddings.py | Creates text embeddings |
| vector_store.py | FAISS vector database |
| prompts.py | Prompt template |
| utils.py | Utility/helper functions |
| RAG1.ipynb | Notebook version of the project |

---

# 🎯 Future Improvements

- Support multiple PDF uploads
- Chat history
- Streaming responses
- Citation with page numbers
- Hybrid Search (BM25 + Vector Search)
- OCR support for scanned PDFs
- Docker support
- Cloud deployment
- User authentication
- Dark/Light theme

---

# 📦 Requirements

Main libraries used:

- streamlit
- langchain
- google-generativeai
- langchain-google-genai
- faiss-cpu
- pypdf
- python-dotenv

Install all dependencies with:

```bash
pip install -r requirements.txt
```

---

# 👨‍💻 Author

**Manas Ranjan Meher**

- 💻 Python Developer
- 🤖 Data Science & Generative AI Enthusiast

---

# ⭐ If you found this project useful

Please consider giving it a ⭐ on GitHub.

---


## 📬 Connect With Me

- **GitHub:** https://github.com/manasranjanmeher99
- **LinkedIn:** [https://linkedin.com/in/manasranjanmeher](https://www.linkedin.com/in/manas-ranjan-meher-606181280/)
