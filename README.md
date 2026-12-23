# DocuMind AI

DocuMind AI lets you ask questions about PDF documents and get concise answers with source citations. It extracts and chunks PDF text, creates embeddings with Google Gemini, retrieves relevant passages using FAISS, and generates answers with Groq.

## Features

- Upload one or more PDFs through a Streamlit interface.
- Extract text while preserving each passage's PDF filename and page number.
- Retrieve relevant passages with semantic embeddings and a local FAISS index.
- Answer questions with numbered citations and expandable source excerpts.
- Use recent conversation context to interpret follow-up questions.
- Cache embeddings and reuse indexes for the same uploaded files.
- Run the ingestion, retrieval, and chat scripts directly from the command line.

## Requirements

- Python 3.9 or newer
- A [Google AI Studio API key](https://aistudio.google.com/apikey) for Gemini embeddings
- A [Groq API key](https://console.groq.com/keys) for question answering

## Get started

Run these commands in PowerShell from the project directory:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell prevents environment activation, you can invoke the environment's Python directly:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Create a `.env` file in the project root and add your API keys:

```env
GOOGLE_API_KEY=your_google_api_key
GROQ_API_KEY=your_groq_api_key
```

`GROQ_MODEL` is optional. The default is `openai/gpt-oss-120b`; to choose another model available to your Groq account, add for example:

```env
GROQ_MODEL=openai/gpt-oss-120b
```

Keep `.env` private. Do not commit API keys.

## Run the app

Start the Streamlit interface from the project directory:

```powershell
streamlit run app.py
```

In the app:

1. Upload one or more PDFs in the **Documents** sidebar.
2. Select **Process documents** and wait for indexing to complete.
3. Ask a question in the chat. Answers include numbered citations; expand **Sources** to see the matching PDF, page, and excerpt.
4. Select **Clear chat** to clear the conversation.

The app caches a document set's index under `indexes/`, keyed by the uploaded file contents. Re-uploading unchanged files can reuse the saved index. Textless or scanned pages may not be searchable because OCR is not included.

## Command-line scripts

The project also includes scripts for working with the RAG pipeline without the Streamlit UI:

| Script | Purpose |
| --- | --- |
| `test_ingest.py` | Inspect PDF text extraction and chunking |
| `test_faiss.py` | Build and search a FAISS index |
| `test_rag.py` | Ask questions using the RAG pipeline |
| `test_chat.py` | Try an interactive chat with conversation history |
| `test_embed.py` | Try document embeddings and semantic search |
| `list_models.py` | List models available through your Groq account |

Run a script with:

```powershell
python test_ingest.py
```

Some scripts are interactive or use example PDF filenames in the project. Check the script before running it if you want to use a different document.

## How it works

1. `ingest.py` extracts text from each PDF page and splits it into overlapping chunks.
2. `embeddings.py` creates normalized Gemini embeddings and caches them in `.embed_cache.pkl`.
3. `vector_store.py` stores vectors and chunk metadata in a FAISS inner-product index.
4. `rag.py` embeds the question, retrieves the top passages, and asks Groq to answer from that context.
5. The answer uses numbered citations, which the app displays alongside the corresponding source filename and page.

The default retrieval count is four passages. Results with a similarity score below `0.60` are excluded. If the context does not support an answer, the assistant is instructed to say it could not find the answer in the uploaded documents.

## Project structure

```text
app.py              Streamlit PDF upload and chat interface
ingest.py           PDF text extraction and chunking
embeddings.py       Gemini embeddings and local embedding cache
vector_store.py     FAISS search and index persistence
rag.py              Retrieval, conversation context, and Groq answers
requirements.txt    Python dependencies
test_*.py           Example and interactive pipeline scripts
list_models.py      Groq model listing helper
```

Generated files such as `.embed_cache.pkl`, `indexes/`, and `index_store/` are local and excluded from Git.

## Data and API usage

PDF text is sent to Google's Gemini embedding API when embeddings are created. For each question, the question and retrieved excerpts are sent to Groq to generate an answer. Embeddings and indexes are cached locally; review both providers' terms and privacy policies before using sensitive documents.
