import ollama

from hybrid import hybrid_search

MODEL = "llama3.2"


def build_prompt(question, chunks):
    context = ""
    for i, c in enumerate(chunks, start=1):
        path = c["path"].replace("\\", "/")
        context += f"[{i}] {c['name']} ({path}:{c['start_line']}-{c['end_line']})\n"
        context += c["text"] + "\n\n"

    return f"""You are a careful assistant that answers questions about source code and documents.
Answer the question using only the snippets below.

Write 3 to 5 plain sentences that explain the answer in your own words.
After each sentence, add the number of the snippet it came from in square brackets.
Do not write a list of numbers on its own. Do not guess beyond what the snippets show.
Some snippets may be unrelated to the question. Ignore those and do not mention them.
Only if the snippets contain nothing relevant to the question, reply with just: I could not find this in the provided files. Never add that sentence after an answer.

Example of a good answer:
The prepare_cookies method turns a cookie jar into a Cookie header [2]. If no jar is given, it does nothing [2].

SNIPPETS:
{context}
QUESTION: {question}

ANSWER (write sentences, each followed by a snippet number):"""


def answer(question, top_k=5):
    chunks = hybrid_search(question, top_k=top_k, vector_weight=3, keyword_weight=1)
    prompt = build_prompt(question, chunks)

    response = ollama.chat(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": 0, "num_ctx": 8192},
    )
    return response["message"]["content"], chunks


if __name__ == "__main__":
    while True:
        question = input("\nAsk a question (or type 'quit'): ")
        if question.strip().lower() == "quit":
            break

        text, chunks = answer(question)

        print("\nANSWER:")
        print(text)

        print("\nSOURCES:")
        for i, c in enumerate(chunks, start=1):
            path = c["path"].replace("\\", "/")
            print(f"[{i}] {c['name']}  {path}:{c['start_line']}-{c['end_line']}")