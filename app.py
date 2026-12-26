import os

import streamlit as st
import ollama

from generate import build_prompt, MODEL
from hybrid import get_keyword_index, hybrid_search, keyword_search
from readers import read_upload
from retriever import retrieve
from spellcheck import suggest
from userindex import DocIndex
from verify import check_answer

st.set_page_config(page_title="Q&A with citations", page_icon="🔎")
st.title("🔎 Q&A with citations")

source = st.sidebar.radio(
    "What do you want to ask about?",
    ["Python requests library (built in)", "My own files"],
)
method = st.sidebar.radio("Search method", ["Hybrid (3:1)", "Vector only", "Keyword only"])
use_llm = st.sidebar.checkbox("Write an answer with the LLM (needs Ollama running)", value=True)
top_k = st.sidebar.slider("Chunks to retrieve", 3, 8, 5)

METHODS = {"Hybrid (3:1)": "hybrid", "Vector only": "vector", "Keyword only": "keyword"}

index = None
if source == "My own files":
    st.caption("Upload .py, .md, .txt, .pdf or .docx files in the sidebar, then ask about them. Nothing is saved.")
    files = st.sidebar.file_uploader(
        "Upload your files",
        accept_multiple_files=True,
        type=["py", "md", "txt", "pdf", "docx"],
    )
    if not files:
        st.info("Upload at least one file in the sidebar to begin.")
        st.stop()

    signature = tuple((f.name, f.size) for f in files)
    if st.session_state.get("signature") != signature:
        with st.spinner("Reading and indexing your files..."):
            try:
                data = []
                for f in files:
                    data.extend(read_upload(f.name, f.getvalue()))
                st.session_state["index"] = DocIndex(data)
            except Exception as e:
                st.error(f"Could not read the uploaded files: {e}")
                st.stop()
            st.session_state["signature"] = signature
    index = st.session_state["index"]
else:
    st.caption("Ask questions about the Python `requests` library. Every answer points to a file and line numbers.")
    if not (os.path.isdir("requests/src") and os.path.isdir("chroma_db")):
        st.error(
            "The built-in library data isn't set up. Run "
            "`git clone --depth 1 https://github.com/psf/requests.git` and then "
            "`python embed_store.py`, or choose 'My own files' in the sidebar."
        )
        st.stop()


def search(q, k):
    if index is not None:
        return index.search(q, METHODS[method], k)
    if method == "Vector only":
        return retrieve(q, top_k=k)
    if method == "Keyword only":
        return keyword_search(q, top_k=k)
    return hybrid_search(q, top_k=k, vector_weight=3, keyword_weight=1)


question = st.text_input("Your question", placeholder="how does the library handle redirects")

if question:
    vocab_chunks = index.chunks if index is not None else get_keyword_index()[0]
    hint = suggest(question, vocab_chunks)
    if hint:
        st.info(f"Did you mean: **{hint}**? The results below are for what you typed.")

    chunks = search(question, top_k)

    if use_llm:
        with st.spinner("Writing the answer..."):
            try:
                prompt = build_prompt(question, chunks)
                response = ollama.chat(
                    model=MODEL,
                    messages=[{"role": "user", "content": prompt}],
                    options={"temperature": 0, "num_ctx": 8192},
                )
                answer_text = response["message"]["content"]
                st.subheader("Answer")
                st.write(answer_text)

                if "could not find" in answer_text.lower():
                    st.caption("The sources below are only the closest matches. They probably don't answer this question.")

                issues = check_answer(answer_text, chunks)
                if issues:
                    st.warning("Some sentences could not be matched to the sources:")
                    for problem, sentence in issues:
                        st.write(f"- **{problem}:** {sentence}")
                else:
                    st.caption(
                        "Basic check passed: every sentence cites an existing source, and the "
                        "code names it mentions appear in those sources. This does not prove "
                        "the explanation is correct, so open the sources to verify."
                    )
            except Exception as e:
                st.warning(f"Could not get an answer from Ollama: {e}")

    st.subheader("Sources")
    for i, c in enumerate(chunks, start=1):
        path = c["path"].replace("\\", "/")
        label = f"[{i}] {c['name']}  -  {path}:{c['start_line']}-{c['end_line']}"
        with st.expander(label.replace("_", "\\_")):
            st.code(c["text"], language="python" if path.endswith(".py") else None)