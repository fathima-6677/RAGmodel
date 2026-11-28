# 🎓 QuizRAG – Retrieval-Augmented AI Quiz Generator

> Turn your study materials into intelligent quizzes.

QuizRAG lets you upload any PDF, ask questions about it, and generate context-grounded multiple-choice quizzes – all powered by semantic retrieval (FAISS + Sentence Transformers) and the Groq LLM API.

---

## Project Structure

```
quizrag/
├── app.py               # Main Streamlit application
├── pdf_processor.py     # PDF extraction and text chunking
├── vector_store.py      # Embeddings (Sentence Transformers) + FAISS index
├── llm_client.py        # Groq API calls for Q&A and quiz generation
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

---

## Prerequisites

| Tool | Minimum version |
|------|----------------|
| Python | 3.10 |
| pip | 23+ |
| Groq API key | free tier works |

Get a free Groq API key at <https://console.groq.com>.

---

## Installation

```bash
# 1. Clone / download the project
cd quizrag

# 2. (Recommended) Create a virtual environment
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Set up environment variables
copy .env.example .env        # Windows
# cp .env.example .env        # macOS/Linux

# Open .env and replace the placeholder with your real key:
#   GROQ_API_KEY=gsk_xxxxxxxxxxxxxxxxxxxx
```

---

## Running the App

```bash
streamlit run app.py
```

Streamlit will open the app automatically at `http://localhost:8501`.

---

## Usage

1. **Upload a PDF** – use the sidebar file uploader. The document is processed and indexed in seconds.
2. **Ask Your Document** – type any question in the chat box. QuizRAG retrieves relevant chunks and answers from the document only.
3. **Generate Quiz** – set difficulty and question count in the sidebar, then click *Generate Quiz*. Answer one question at a time and see your score at the end.

---

## Troubleshooting

### `GROQ_API_KEY is not set`
Make sure you copied `.env.example` to `.env` and inserted your key. The `.env` file must be in the same folder as `app.py`.

### `No readable text found in this PDF`
Some PDFs contain scanned images rather than selectable text. Use a PDF with actual text layers, or run OCR pre-processing (e.g. with `pdf2image` + `pytesseract`) before uploading.

### Slow first load
The first run downloads the `all-MiniLM-L6-v2` embedding model (~90 MB). Subsequent runs use the cached version.

### `faiss-cpu` install fails on Windows
Try upgrading pip first:
```bash
python -m pip install --upgrade pip
pip install faiss-cpu
```

### Quiz JSON parsing error
This can occur when the LLM returns malformed JSON. Try re-generating the quiz – the temperature setting causes slight variation each attempt.

### `ModuleNotFoundError`
Ensure your virtual environment is activated and you ran `pip install -r requirements.txt` inside it.

---

## Environment Variables

| Variable | Description |
|----------|-------------|
| `GROQ_API_KEY` | Your Groq API key (required) |

---

## License

MIT – free for personal and educational use.
