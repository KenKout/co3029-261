"""Strict RTF text reader for CSV exports, with no third party dependency.

Parses group state, destinations, control words, code pages, hex byte runs,
escaped newlines and UTF-16 Unicode escapes/fallbacks. Rejects binary content
and unsupported font codepages instead of silently corrupting a CSV.
This reads text exports; it is not a general RTF layout renderer.
"""

import codecs
import re


def rtf_to_text(source):
    source = source.lstrip()
    if not source.startswith("{\\rtf"):
        raise ValueError("Not an RTF document")
    out, stack = [], []
    ignored, uc, encoding = False, 1, "cp1252"
    fallback, i = 0, 0
    destinations = {"fonttbl", "colortbl", "stylesheet", "info", "pict", "object",
                    "header", "footer", "filetbl", "listtable", "listoverridetable",
                    "generator", "fldinst"}
    specials = {"par": "\n", "line": "\n", "tab": "\t", "emdash": "—",
                "endash": "–", "lquote": "‘", "rquote": "’", "ldblquote": "“",
                "rdblquote": "”", "bullet": "•"}

    def emit(value):
        nonlocal fallback
        if fallback:
            fallback -= 1
        elif not ignored:
            out.append(value)

    while i < len(source):
        c = source[i]
        i += 1
        if c == "{":
            stack.append((ignored, uc, encoding))
        elif c == "}":
            if not stack:
                raise ValueError("Unbalanced RTF closing brace")
            ignored, uc, encoding = stack.pop()
            if not stack:
                if source[i:].strip():
                    raise ValueError("Text after RTF document")
                break
        elif c in "\r\n":
            continue
        elif c != "\\":
            emit(c)
        else:
            if i >= len(source):
                raise ValueError("Truncated RTF escape")
            c = source[i]
            i += 1
            if c == "'":
                raw = bytearray()
                while True:
                    token = source[i:i + 2]
                    if len(token) != 2 or not re.fullmatch("[0-9a-fA-F]{2}", token):
                        raise ValueError("Malformed RTF hex escape")
                    raw.append(int(token, 16))
                    i += 2
                    if fallback:
                        fallback -= 1
                        raw.pop()
                    if source[i:i + 2] != "\\'":
                        break
                    i += 2
                if not ignored and raw:
                    out.append(raw.decode(encoding, errors="strict"))
            elif c in "\\{}":
                emit(c)
            elif c == "*":
                ignored = True
            elif c in "\r\n":
                if c == "\r" and source[i:i + 1] == "\n":
                    i += 1
                emit("\n")
            elif not c.isascii() or not c.isalpha():
                if c in {"~", "_", "-"}:
                    emit({"~": "\u00a0", "_": "‑", "-": "\u00ad"}[c])
                else:
                    raise ValueError(f"Unsupported RTF control symbol: {c}")
            else:
                start = i - 1
                while i < len(source) and source[i].isascii() and source[i].isalpha():
                    i += 1
                word = source[start:i]
                match = re.match(r"-?\d+", source[i:])
                arg = int(match[0]) if match else None
                if match:
                    i += len(match[0])
                if source[i:i + 1] == " ":
                    i += 1
                if word == "bin":
                    raise ValueError("Binary RTF is unsupported")
                if word in destinations:
                    ignored = True
                if word == "ansicpg":
                    encoding = "cp" + str(arg)
                    codecs.lookup(encoding)
                elif word == "fcharset" and arg not in (0, 1):
                    raise ValueError(f"Unsupported font charset {arg}")
                elif word == "uc":
                    if arg is None or arg < 0:
                        raise ValueError("Invalid Unicode fallback length")
                    uc = arg
                elif word == "u":
                    if arg is None or not -32768 <= arg <= 65535:
                        raise ValueError("Invalid Unicode escape")
                    if not ignored:
                        out.append(chr(arg % 65536))
                    fallback = uc
                elif word in specials:
                    emit(specials[word])
    if stack:
        raise ValueError("Unclosed RTF group")
    return "".join(out).encode("utf-16-le", "surrogatepass").decode("utf-16-le")
