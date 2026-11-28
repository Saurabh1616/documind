# 🧠 DocuMind — Chat with Documents

> **AI-Powered Document Intelligence Platform** designed specifically for **Students**, **Researchers**, and **Professionals**.  
> Upload PDFs, ask questions with exact page citations, synthesize multi-persona summaries, extract structured data & tables to CSV, and generate study flashcards with Anki export.

---

## 🚀 Key Highlights

- **📚 Multi-Document Ingestion**: Fast extraction of PDFs, Word documents (`.docx`), and Markdown/Text with page-tracking, word counts, and estimated reading times.
- **💬 Conversational QA with Exact Citations**: Ask questions and receive precise answers with source page numbers and verbatim excerpts.
- **🎯 Tailored Persona Workspaces**:
  - **🎓 Students**: Turn lecture notes and textbooks into active recall flashcards, practice quizzes, and high-yield study guides.
  - **🔬 Researchers**: Parse academic papers, extract methodologies, empirical benchmarks, and stated limitations with scholarly rigor.
  - **💼 Professionals**: Convert dense corporate reports, SLAs, and contracts into Bottom-Line-Up-Front (BLUF) executive briefings and action item matrices.
- **📊 Deep Information Extraction**:
  - Auto-detect tables and export directly to **CSV** or **JSON**.
  - Extract dates, deadlines, financial amounts, metrics, contact emails, and URLs.
  - Generate technical glossaries and actionable compliance checklists.
- **⚡ Flexible AI Engine**:
  - Connect to **Google Gemini** (`gemini-2.5-flash`, `gemini-1.5-pro`) or **OpenAI / Groq / Ollama**.
  - **Zero-Setup Local Mode**: Built-in TF-IDF hybrid vector search and extractive summarization that works 100% offline with zero API keys required!

---

## 🛠️ Architecture

```
User Document (PDF / DOCX / TXT)
            │
            ▼
┌────────────────────────┐
│ Document Parser Engine │ (PyMuPDF / pypdf / python-docx)
└───────────┬────────────┘
            │ Pages & Metadata
            ▼
┌────────────────────────┐
│   RAG Chunking Engine  │ (Sliding window with page attribution)
└───────────┬────────────┘
            │
    ┌───────┴───────┐
    ▼               ▼
┌──────────────┐┌──────────────┐
│ TF-IDF / BM25││ Cloud LLMs   │
│ Local Search ││(Gemini/Groq) │
└───────┬──────┘└───────┬──────┘
        │               │
        └───────┬───────┘
                ▼
┌────────────────────────┐
│ Interactive Web UI     │ (Streamlit SaaS Interface)
│ • Chat & Citations     │
│ • Smart Summarizer     │
│ • Tables to CSV        │
│ • Flashcards & Quizzes │
└────────────────────────┘
```

---

## 📦 Installation & Quickstart

### Prerequisites
- Python 3.10+ (tested on Python 3.11, 3.12, 3.13)
- Git

### 1. Clone the repository
```bash
git clone https://github.com/Saurabh1616/documind.git
cd documind
```

### 2. Create and activate a virtual environment
```bash
# Windows
python -m venv venv
.\venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. (Optional) Set your API Key
You can run DocuMind in **Local Mode** with no API key, or provide a Gemini/OpenAI key for conversational reasoning:
```bash
cp .env.example .env
# Edit .env and paste your GEMINI_API_KEY
```

### 5. Launch DocuMind
```bash
streamlit run app.py
```
Open your browser at `http://localhost:8501`.

---

## 🧪 Running Automated Tests

Run the test suite using `pytest`:
```bash
pytest tests/test_engine.py -v
```

All 6 test suites verify:
- Fast PDF parsing and page-boundary verification
- Word and text file ingestion
- RAG hybrid indexing and cosine similarity retrieval
- Regex and entity metric extraction
- Study tool flashcard and Anki CSV generation
- Multi-persona document summarization

---

## 📂 Project Structure

```
documind/
├── app.py                      # Main Streamlit web application
├── src/
│   ├── __init__.py
│   ├── document_parser.py      # PyMuPDF / docx / text parsing with page mapping
│   ├── rag_engine.py           # Hybrid vector search, chunking & offline QA
│   ├── llm_client.py           # Unified client for Gemini, Groq, OpenAI & Local
│   ├── summarizer.py           # Executive, Academic, Student & TL;DR summarizers
│   ├── extractor.py            # Tables, dates, metrics, action items & glossary
│   └── study_tools.py          # Flashcards, multiple-choice quiz & Anki exporter
├── sample_docs/
│   ├── sample_academic_paper.pdf
│   ├── ai_research_paper.txt
│   ├── student_lecture_notes.txt
│   └── corporate_policy_agreement.txt
├── tests/
│   └── test_engine.py          # Pytest unit and integration test suite
├── Dockerfile                  # Containerized deployment specification
├── requirements.txt            # Pinned dependencies
├── .env.example                # Environment variables template
├── .gitignore                  # Git ignore rules
└── README.md                   # Documentation
```

---

## 🐳 Docker Deployment

Run DocuMind anywhere with Docker:
```bash
docker build -t documind .
docker run -p 8501:8501 -e GEMINI_API_KEY="your-key" documind
```

---

## 📄 License
This project is open-source and distributed under the MIT License.
