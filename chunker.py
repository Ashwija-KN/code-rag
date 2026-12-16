import ast
import os

from load_files import load_code_files

FUNCS = (ast.FunctionDef, ast.AsyncFunctionDef)
IMPORTS = (ast.Import, ast.ImportFrom)

# Switches (chosen by experiments)
INCLUDE_MODULE_LEVEL = True     # constants and other code outside functions
INCLUDE_CLASS_HEADERS = False   # lowered retrieval scores in the ablation
INCLUDE_IMPORT_CHUNKS = False   # import lines: set True to keep them in chunks
MAX_CHUNK_CHARS = None           # split longer chunks into pieces (None = never split)


def start_of(node):
    # first line of a function or class, including its @decorators
    lines = [node.lineno] + [d.lineno for d in node.decorator_list]
    return min(lines)


def is_stub(node):
    # a function whose whole body is "..." (used for type-hint overloads)
    if len(node.body) != 1:
        return False
    stmt = node.body[0]
    return (
        isinstance(stmt, ast.Expr)
        and isinstance(stmt.value, ast.Constant)
        and stmt.value.value is Ellipsis
    )


def make_chunk(path, lines, name, start, end):
    return {
        "path": path,
        "name": name,
        "start_line": start,
        "end_line": end,
        "text": "\n".join(lines[start - 1:end]),
    }


def split_chunk(chunk, max_chars):
    # cut a long chunk into pieces of whole lines, each at most max_chars long
    if max_chars is None or len(chunk["text"]) <= max_chars:
        return [chunk]

    lines = chunk["text"].split("\n")
    pieces = []
    start = 0
    while start < len(lines):
        end = start
        size = 0
        while end < len(lines) and (end == start or size + len(lines[end]) + 1 <= max_chars):
            size += len(lines[end]) + 1
            end += 1
        pieces.append({
            "path": chunk["path"],
            "name": chunk["name"],
            "start_line": chunk["start_line"] + start,
            "end_line": chunk["start_line"] + end - 1,
            "text": "\n".join(lines[start:end]),
        })
        start = end
    return pieces


def chunk_class(path, lines, node):
    class_start = start_of(node)
    methods = [n for n in node.body if isinstance(n, FUNCS) and not is_stub(n)]

    if not methods:
        return [make_chunk(path, lines, node.name, class_start, node.end_lineno)]

    chunks = []
    header_end = start_of(methods[0]) - 1
    if INCLUDE_CLASS_HEADERS and header_end - class_start + 1 >= 2:
        chunks.append(
            make_chunk(path, lines, f"{node.name} (class header)", class_start, header_end)
        )
    for m in methods:
        chunks.append(
            make_chunk(path, lines, f"{node.name}.{m.name}", start_of(m), m.end_lineno)
        )
    return chunks


def chunk_file(path, content):
    lines = content.split("\n")
    try:
        tree = ast.parse(content)
    except SyntaxError:
        return chunk_text(path, content)

    base = os.path.basename(path)
    chunks = []
    loose = []  # consecutive top-level statements that are not functions or classes

    def flush_loose():
        if loose:
            start, end = loose[0].lineno, loose[-1].end_lineno
            if INCLUDE_MODULE_LEVEL and end - start + 1 >= 3:
                whole = make_chunk(path, lines, "", start, end)
                for piece in split_chunk(whole, MAX_CHUNK_CHARS):
                    a, b = piece["start_line"], piece["end_line"]
                    piece["name"] = f"{base} (module-level, lines {a}-{b})"
                    chunks.append(piece)
            loose.clear()

    for node in tree.body:
        if isinstance(node, FUNCS):
            flush_loose()
            if not is_stub(node):
                chunks.append(
                    make_chunk(path, lines, node.name, start_of(node), node.end_lineno)
                )
        elif isinstance(node, ast.ClassDef):
            flush_loose()
            chunks.extend(chunk_class(path, lines, node))
        elif isinstance(node, IMPORTS) and not INCLUDE_IMPORT_CHUNKS:
            flush_loose()  # imports act as a separator and are not stored
        else:
            loose.append(node)
    flush_loose()

    if not chunks and INCLUDE_MODULE_LEVEL:
        has_code = any(not isinstance(n, IMPORTS) for n in tree.body)
        if has_code or INCLUDE_IMPORT_CHUNKS:
            return chunk_text(path, content)

    return chunks


def chunk_text(path, content, max_chars=900):
    lines = content.split("\n")
    chunks = []
    start = 0
    part = 1
    while start < len(lines):
        end = start
        size = 0
        while end < len(lines) and (end == start or size + len(lines[end]) < max_chars):
            size += len(lines[end]) + 1
            end += 1
        text = "\n".join(lines[start:end]).strip()
        if text:
            chunks.append({
                "path": path,
                "name": f"{os.path.basename(path)} part {part}",
                "start_line": start + 1,
                "end_line": end,
                "text": text,
            })
            part += 1
        start = end
    return chunks


def chunk_document(path, content):
    if path.endswith(".py"):
        return chunk_file(path, content)
    return chunk_text(path, content)


def chunk_all(folder):
    all_chunks = []
    for file in load_code_files(folder):
        all_chunks.extend(chunk_file(file["path"], file["content"]))
    return all_chunks


if __name__ == "__main__":
    chunks = chunk_all("requests/src")
    module_level = [c for c in chunks if "(module-level" in c["name"]]
    longest = max(len(c["text"]) for c in chunks)

    print("Total chunks:", len(chunks))
    print("Module-level chunks:", len(module_level))
    print("Longest chunk (characters):", longest)