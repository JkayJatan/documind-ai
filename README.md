# DocuMind AI

DocuMind AI is a Python-based retrieval-augmented generation (RAG) project for asking questions about PDF documents. It extracts PDF text, creates semantic embeddings with Google Gemini, stores vectors in a FAISS index, and generates cited answers with Groq.

## Features

- Extracts text and page numbers from PDF files
- Splits document text into overlapping chunks
- Generates 768-dimensional document and query embeddings
- Caches embeddings locally to reduce API usage
- Searches for relevant document chunks with FAISS
- Rewrites follow-up questions into standalone questions
- Generates concise answers with numbered source citations
- Returns the source PDF and page number for each citation

## Project Structure

```text
ingest.py          PDF loading and text chunking
embeddings.py      Google Gemini embeddings and local cache
vector_store.py    FAISS vector index and persistence
rag.py             Conversation rewriting and answer generation
test_ingest.py     Tests PDF extraction and chunk overlap
test_embed.py      Tests semantic embedding and document search
test_faiss.py      Builds and searches a saved FAISS index
test_rag.py        Runs interactive RAG questions
test_chat.py       Runs interactive chat with conversation history
list_models.py     Lists available Groq models
.env               API keys and model configuration
.embed_cache.pkl   Local embedding cache
index_store/       Saved FAISS index and chunk metadata
```

## Requirements

- Python 3.9 or newer
- A Google Gemini API key
- A Groq API key

## Installation

From PowerShell in the project directory:

```powers
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install pypdf numpy faiss-cpu python-dotenv google-genai groq
```

If script execution is disabled by PowerShell, activate the environment with Command Prompt instead:

```bat
.venv\Scripts\activate.bat
```

## Configuration

Create a `.env` file in the project root:

```env
GOOGLE_API_KEY=your_google_api_key
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=openai/gpt-oss-120b
```

`GROQ_MODEL` is optional and defaults to `openai/gpt-oss-120b`.

Keep API keys out of source control. `.env`, embedding caches, the FAISS index, virtual environments, and Python cache files should remain ignored by Git.

To view models available through your Groq account:

```powershell
python list_models.py
```

## Usage

### 1. Inspect PDF extraction

This loads `introduction-to-ai.pdf` and prints the chunking result:

```powershell
python test_ingest.py
```

### 2. Build and search the vector index

Place the PDF you want to index in the project root, update the filename in `test_faiss.py`, and run:

```powershell
python test_faiss.py
```

The script creates:

- `index_store/index.faiss` - the FAISS index
- `index_store/chunks.pkl` - the text and source metadata
- `.embed_cache.pkl` - cached embeddings

Generated files can be rebuilt and should not be committed.

### 3. Ask questions

After building `index_store`, run:

```powershell
python test_rag.py
```

For a chat-style session that retains recent conversation context:

```powershell
python test_chat.py
```

Enter a blank line to exit either interactive session.

## How It Works

1. `ingest.py` reads PDF pages and splits each page into overlapping text chunks.
2. `embeddings.py` converts chunks into normalized Gemini embeddings.
3. `vector_store.py` stores embeddings in a FAISS inner-product index.
4. `rag.py` converts the user's question into a standalone question when needed.
5. The system retrieves the most relevant chunks and sends them to Groq as context.
6. The answer includes numbered citations such as `[1]`, and the source PDF and page are returned with it.

## Example

```text
You (blank to quit): What is artificial intelligence?
(searched for: What is artificial intelligence?)

Artificial intelligence is the field concerned with building systems that perform tasks requiring intelligence. [1]
   [1] introduction-to-ai.pdf, page 3
```

The exact answer depends on the PDF contents and the configured models.

## Notes

- Blank or scanned PDF pages are skipped because they may contain no extracted text.
- Questions are limited by a minimum retrieval score of `0.55`.
- The default RAG retrieval count is four chunks.
- The embedding cache and FAISS index are local generated artifacts.
