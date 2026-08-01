# PDF RAG Assistant

A Retrieval-Augmented Generation application built with Streamlit, LangChain, Google Gemini, and FAISS.

## Features

- Upload multiple PDF documents
- Extract and split document text
- Generate embeddings with Google Gemini
- Store embeddings in FAISS
- Ask questions about uploaded documents
- Display source file and page number
- Keep API keys outside source code

## Project structure

```text
RAG-Application/
├── app.py
├── rag.py
├── embeddings.py
├── vector_store.py
├── utils.py
├── prompts.py
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

## Installation

### 1. Create and activate a virtual environment

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

### 2. Install dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Configure the API key

```powershell
Copy-Item .env.example .env
```

Open `.env` and replace the placeholder:

```env
GOOGLE_API_KEY=your_actual_gemini_api_key
```

### 4. Run the application

```powershell
python -m streamlit run app.py
```

Open:

```text
http://localhost:8501
```

## GitHub check-in

```powershell
git init
git add .
git commit -m "Add Streamlit Gemini PDF RAG application"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPOSITORY.git
git push -u origin main
```

## Notes

- Scanned PDFs require OCR.
- Never commit the `.env` file.
- Only load trusted FAISS indexes.
