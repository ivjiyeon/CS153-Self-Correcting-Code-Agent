"""Turn a raw model reply into runnable code."""
import ast
import re
import warnings
from typing import Tuple

FENCED_BLOCK = re.compile(r"```[ \t]*(?:python|py|Python|python3)?[ \t]*\n(.*?)```", re.S)
OPEN_FENCED_BLOCK = re.compile(r"```[ \t]*(?:python|py|Python|python3)?[ \t]*\n(.*)$", re.S)


def extract_code(reply_text: str) -> str:
    """Pick the code block out of a model reply.

    Input:  reply_text (str) - raw model reply.
    Output: str - the last fenced block that defines a function; falls back to the last
            block, an unclosed block (reply cut off), or the raw text.
    """
    blocks = FENCED_BLOCK.findall(reply_text)
    blocks_with_definition = [block for block in blocks if "def " in block]
    if blocks_with_definition:
        return blocks_with_definition[-1]
    if blocks:
        return blocks[-1]
    open_block = OPEN_FENCED_BLOCK.search(reply_text)
    return open_block.group(1) if open_block else reply_text


def sanitize_code(code: str) -> str:
    """Keep only imports, functions, classes and module-level constants (as EvalPlus does),
    so stray test code, prints or `if __name__` blocks cannot break a solution.

    Input:  code (str).
    Output: str - cleaned code; unchanged if it has a syntax error (so the error reaches feedback).
    """
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            syntax_tree = ast.parse(code)
    except SyntaxError:
        return code
    kept_node_types = (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.AsyncFunctionDef,
                       ast.ClassDef, ast.Assign, ast.AnnAssign)
    source_parts = [ast.get_source_segment(code, node) for node in syntax_tree.body
                    if isinstance(node, kept_node_types)]
    return "\n\n".join(part for part in source_parts if part) + "\n"


def split_thought_and_code(reply_text: str) -> Tuple[str, str]:
    """Separate the reasoning from the code in a reply.

    Input:  reply_text (str).
    Output: (thought, code) - the text before the first code fence (a leading 'Thought:'
            label removed) and the extracted code.
    """
    fence_position = reply_text.find("```")
    text_before_fence = reply_text[:fence_position] if fence_position >= 0 else ""
    thought = re.sub(r"^\s*[*_#\s]*thought\s*[*_]*\s*:\s*[*_]*", "", text_before_fence.strip(),
                     flags=re.I).strip()
    return thought, extract_code(reply_text)
