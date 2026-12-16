# Code Q&A with citations

Ask questions about a Python code base (or your own files) and get answers that cite file and line numbers.
Built from scratch: AST-based code chunking, sentence-transformer embeddings in ChromaDB, BM25 keyword search,
rank fusion, and a local LLM (Ollama). Work in progress: a full write-up with evaluation results is coming.

## Run it

1. Create the environment: `python -m venv venv`, then `venv\Scripts\activate`
2. Install libraries: `pip install -r requirements.txt`
3. Download the demo code base: `git clone --depth 1 https://github.com/psf/requests.git`
4. Build the search index: `python embed_store.py`
5. Install Ollama from ollama.com, then run: `ollama pull llama3.2`
6. Start the website: `streamlit run app.py`

The `requests` library is a separate project and is not included in this repository.