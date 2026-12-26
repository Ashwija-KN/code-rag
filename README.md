# Code Q&A with citations

Ask questions about a Python code base, or about your own files, and get an answer that cites the file and line numbers it came from.

This is a retrieval-augmented generation (RAG) system built from scratch, without LangChain or similar frameworks: AST-based code chunking, sentence-transformer embeddings stored in ChromaDB, BM25 keyword search, weighted rank fusion, and a local LLM (Ollama). It includes an evaluation harness, and this README reports what worked and what did not.

## What it does

- Answers questions about a code base (the Python `requests` library is the built-in demo) with `[1]`, `[2]` citations that map to a Sources list showing the real code, file path and line numbers.
- Lets you upload your own `.py`, `.md`, `.txt`, `.pdf` and `.docx` files and ask about them (PDFs are cited by page). Nothing is saved.
- Lets you switch between vector, keyword and hybrid search in the sidebar, so you can compare them yourself.
- Runs a basic check on every answer: each sentence must cite an existing source, and code names in backticks must appear in that source.
- Suggests a correction when a word in the question looks misspelled.

## How it works

1. **Chunking** (`chunker.py`): Python files are parsed with `ast` and split into one chunk per function or method, plus module-level code such as constants. Other files are split by size.
2. **Embedding** (`embed_store.py`): each chunk is turned into a vector with `all-MiniLM-L6-v2` and stored in ChromaDB.
3. **Retrieval** (`retriever.py`, `hybrid.py`): a vector search and a BM25 keyword search each return 20 candidates. They are merged with Reciprocal Rank Fusion, with the vector list weighted 3 to 1. The top 5 are kept.
4. **Generation** (`generate.py`): the chunks go into a prompt that tells a local LLM (`llama3.2` through Ollama) to answer only from them and cite the snippet numbers.
5. **Checking** (`verify.py`): a heuristic check flags uncited sentences and invented code names. It cannot judge whether a cited claim is true.

## Run it

1. Create the environment: `python -m venv venv`, then `venv\Scripts\activate`
2. Install libraries: `pip install -r requirements.txt`
3. Download the demo code base: `git clone --depth 1 https://github.com/psf/requests.git`
4. Build the search index: `python embed_store.py`
5. Install Ollama from ollama.com, then run: `ollama pull llama3.2`
6. Start the website: `streamlit run app.py`

The `requests` library is a separate project and is not included in this repository. Search works without Ollama; only the written answers need it.

## Evaluation

Each test question has one known correct function. A search method is scored on whether that function appears in its top 5 results.

- **Hit@5**: the share of questions where the correct function is in the top 5.
- **MRR** (mean reciprocal rank): rewards ranking it higher. First place scores 1, second 0.5, third 0.33, and so on, averaged over all questions.

Question sets (all written with help from an AI assistant, against functions that exist in the demo repo):

| Set | Questions | What they look like | Role |
|---|---|---|---|
| Plain words | 14 | "how do I shut down a session and free its connections" | used while tuning |
| Exact names | 8 | `raise_for_status` | used while tuning |
| Fresh plain words | 8 | same style, written after the settings were chosen | held out |
| Fresh exact names | 6 | same style, written after the settings were chosen | held out |
| Module-level | 9 | "what port numbers are assumed for http and https" | separate test of constants and other code outside functions |

### Results (Hit@5 / MRR)

| Method | Plain (14) | Exact (8) | Fresh plain (8) | Fresh exact (6) |
|---|---|---|---|---|
| Vector only | 0.93 / 0.729 | 0.88 / 0.812 | 1.00 / 0.875 | 1.00 / 0.889 |
| Keyword only (BM25) | 0.50 / 0.342 | 1.00 / 0.938 | 0.75 / 0.531 | 1.00 / 0.722 |
| Hybrid 1:1 | 0.93 / 0.598 | 1.00 / 0.875 | 1.00 / 0.917 | 1.00 / 1.000 |
| **Hybrid 3:1 (default)** | 0.93 / 0.746 | 0.88 / 0.812 | 1.00 / 0.875 | 1.00 / 1.000 |

Pooled over the four sets (36 questions, approximate because it is computed from rounded per-set numbers):

| Method | Hit@5 | MRR |
|---|---|---|
| Vector only | 34/36 = 0.94 | 0.81 |
| Keyword only | 27/36 = 0.75 | 0.58 |
| Hybrid 1:1 | 35/36 = 0.97 | 0.80 |
| Hybrid 3:1 | 34/36 = 0.94 | 0.83 |

Module-level questions (9): Vector found 5, Hybrid 3:1 found 5, Hybrid 1:1 found 4, Keyword found 1. Three of the nine were never found by any method.

What this shows:
- Vector search handles plain-language questions best, and keyword search handles exact identifiers best. Each fails on the other kind.
- Fusing them without weights ranked plain-language answers lower than vector search alone (MRR 0.598 vs 0.729). Weighting the vector list 3 to 1 fixed most of that (0.746).
- The 3:1 weights were chosen on the tuning sets. On the 14 held-out questions, Hybrid 1:1 was marginally ahead (MRR 0.953 vs 0.929), a difference too small to rely on.

## Experiments, including the ones that did not work

| Experiment | Outcome |
|---|---|
| Stemming for keyword search | No change in any score. The misses were vocabulary gaps ("shut down" vs `close`), not word endings. |
| Weighted rank fusion | Helped plain-language questions. Kept. |
| Rule that gives keyword search more weight when the question has no spaces | Looked good on the questions it was designed on, but did worse on held-out exact names (MRR 0.833 vs 1.000). Dropped. |
| Class-docstring chunks | Lowered retrieval scores. Off. |
| Import lines as chunks | No benefit, so import lines are not stored. |
| Splitting every long chunk at 800 characters | Mixed. Held-out plain-language MRR dropped (vector 0.875 to 0.713). Not used. |
| Splitting only long constant blocks | Found one more module-level question, but function-level scores dropped. Rejected by a decision rule set before the run. |
| Cross-encoder re-ranker (`ms-marco-MiniLM-L-6-v2`) on the top 20 | Helped exact names and constants, but plain-language MRR fell from 0.746 to 0.548. Rejected by a rule set before the run. Code is kept in `rerank.py`. |

Also measured: the embedding model reads only the first 256 tokens of each chunk, and 71 of 300 chunks (24%) are longer than that. For functions this seemed to matter little, since the signature and docstring come first.

## Limitations

- **Small tests.** The question sets are small and hand-made, and every question has one correct function. Gaps of a few percent are within noise. The tuning and held-out questions are all from one repository.
- **Answer quality is not measured.** The evaluation only scores retrieval. The 3B local model can pad answers or state wrong details with a correct-looking citation. The built-in check catches missing citations and invented names, not false claims, so open the sources to verify.
- **Constants and module-level code** are found poorly (at best 5 of 9).
- **Smart chunking is Python-only.** Other file types are split by size.
- **Misspellings** are only flagged with a "did you mean" hint, not corrected automatically.
- **Scanned PDFs** are not supported (no OCR), and tables in Word files are read at the end of the document.
- **Needs Ollama on your own machine** for written answers, so there is no public hosted demo.

## Project layout

- `app.py`: the Streamlit website
- `chunker.py`, `textutils.py`: chunking and tokenizing
- `embed_store.py`, `retriever.py`: vector database and vector search
- `hybrid.py`: BM25 keyword search and rank fusion
- `userindex.py`, `readers.py`: in-memory index and file readers for uploads
- `generate.py`: prompt and LLM call
- `verify.py`, `spellcheck.py`: answer check and "did you mean" hint
- `eval.py`, `final_test.py`, `eval_module.py`: evaluation (run them after step 4 of Run it)
- `rerank.py`, `eval_rerank.py`, `check_tokens.py`: experiments
- `load_files.py`: reads the code files

## Notes

Built as a learning project with step-by-step guidance from an AI assistant (Claude), including help writing the evaluation questions. The demo code base is the Python `requests` library (Apache-2.0), which is not part of this repository.