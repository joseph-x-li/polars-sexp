from __future__ import annotations

import ast
import io
import subprocess
import sys
import tokenize
from pathlib import Path

PROSE_FILES_FOR_PACKAGE_USERS = {"README.md", "CHANGELOG.md", "LICENSE"}
HASH_COMMENT_SUFFIXES = {".toml", ".yml", ".yaml", ".cfg", ".ini"}


def python_prose(source: str) -> list[int]:
    comments = [
        token.start[0]
        for token in tokenize.generate_tokens(io.StringIO(source).readline)
        if token.type == tokenize.COMMENT
    ]
    documentable = (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
    docstrings = [
        node.body[0].lineno
        for node in ast.walk(ast.parse(source))
        if isinstance(node, documentable)
        and node.body
        and isinstance(node.body[0], ast.Expr)
        and isinstance(node.body[0].value, ast.Constant)
        and isinstance(node.body[0].value.value, str)
    ]
    return comments + docstrings


def rust_char_literal_length(source: str, quote: int) -> int:
    if source.startswith("\\", quote + 1):
        return source.index("'", quote + 3) - quote + 1
    after = quote + 1 + len(source[quote + 1 : quote + 2])
    return after - quote + 1 if source.startswith("'", after) else 1


def rust_raw_string_end(source: str, start: int) -> int | None:
    prefix_end = start + 1
    while source.startswith("#", prefix_end):
        prefix_end += 1
    if not source.startswith('"', prefix_end):
        return None
    closing = '"' + "#" * (prefix_end - start - 1)
    return source.index(closing, prefix_end + 1) + len(closing)


def rust_prose(source: str) -> list[int]:
    lines = []
    i = 0
    while i < len(source):
        if source.startswith(("//", "/*"), i):
            lines.append(source.count("\n", 0, i) + 1)
            i += 2
        elif source[i] == '"':
            i += 1
            while source[i] != '"':
                i += 2 if source[i] == "\\" else 1
            i += 1
        elif source[i] == "r" and (i == 0 or not source[i - 1].isalnum() and source[i - 1] != "_"):
            i = rust_raw_string_end(source, i) or i + 1
        elif source[i] == "'":
            i += rust_char_literal_length(source, i)
        else:
            i += 1
    return lines


def hash_prose(source: str) -> list[int]:
    return [n for n, line in enumerate(source.splitlines(), 1) if line.lstrip().startswith("#")]


def prose_in(path: Path) -> list[str]:
    if path.suffix in {".md", ".rst", ".txt"} or path.name.upper().startswith("README"):
        return [] if path.name in PROSE_FILES_FOR_PACKAGE_USERS else [f"{path}: prose file"]
    source = path.read_text(encoding="utf-8")
    if path.suffix == ".py":
        lines = python_prose(source)
    elif path.suffix == ".rs":
        lines = rust_prose(source)
    elif path.suffix in HASH_COMMENT_SUFFIXES:
        lines = hash_prose(source)
    else:
        lines = []
    return [f"{path}:{line}: comment or docstring" for line in lines]


def main() -> int:
    tracked = subprocess.run(["git", "ls-files"], capture_output=True, text=True, check=True)
    findings = [f for name in tracked.stdout.split() for f in prose_in(Path(name))]
    print("\n".join(findings))
    return 1 if findings else 0


if __name__ == "__main__":
    sys.exit(main())
