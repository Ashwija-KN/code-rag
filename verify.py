import re

IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_.]*(\(\))?$")


def split_sentences(text):
    text = text.replace("\n", " ")
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z`\"])", text.strip())
    return [p.strip() for p in parts if p.strip()]


def check_answer(answer, chunks):
    issues = []
    for sentence in split_sentences(answer):
        if "could not find" in sentence.lower():
            continue

        cited = [int(n) for n in re.findall(r"\[(\d+)\]", sentence)]
        if not cited:
            issues.append(("No citation", sentence))
            continue

        missing = [n for n in cited if n < 1 or n > len(chunks)]
        if missing:
            issues.append((f"Cites source {missing}, which does not exist", sentence))
            continue

        evidence = " ".join(
            chunks[n - 1]["name"] + " " + chunks[n - 1]["text"] for n in cited
        )
        for word in re.findall(r"`([^`]+)`", sentence):
            word = word.strip()
            if not IDENT.match(word):
                continue
            core = word.replace("()", "").split(".")[-1]
            if core and core not in evidence:
                issues.append((f"`{word}` does not appear in the cited source", sentence))
    return issues