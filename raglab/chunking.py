"""Two ways to cut the Acts into chunks, so the eval can compare them.

fixed   - 1,000-character windows over the whole Act, ignoring section boundaries.
section - one chunk per section (long sections split at line breaks), each starting
          with the Act title, section number and heading.
"""
import json
from dataclasses import dataclass

from raglab.config import CORPUS_DIR

CHUNK_CHARS = 1000
OVERLAP_CHARS = 150
# A fixed window "contains" a section if it holds this much of it (or all of it).
MIN_SECTION_OVERLAP = 200


@dataclass(frozen=True)
class Chunk:
    doc_id: str
    title: str
    sections: tuple[str, ...]
    text: str

    @property
    def refs(self) -> set[str]:
        return {f"{self.doc_id}#{section}" for section in self.sections}


def load_acts() -> list[dict]:
    return [json.loads(path.read_text(encoding="utf-8")) for path in sorted(CORPUS_DIR.glob("*.json"))]


def section_header(act: dict, section: dict) -> str:
    return f"{act['title']} - Section {section['section']}. {section['heading']}"


def whole_section(act: dict, section: dict) -> Chunk:
    """The full section, which is what the answering model reads."""
    text = f"{section_header(act, section)}\n{section['text']}"
    if section.get("state_amendments"):
        text += "\n(Some states have amended this section. Those amendments are not shown here.)"
    return Chunk(act["doc_id"], act["title"], (section["section"],), text)


def section_chunks(act: dict) -> list[Chunk]:
    chunks = []
    for section in act["sections"]:
        header = section_header(act, section)
        parts, current = [], ""
        for line in section["text"].split("\n"):
            if current and len(current) + len(line) > CHUNK_CHARS:
                parts.append(current)
                current = ""
            current = f"{current}\n{line}" if current else line
        parts.append(current)
        chunks += [Chunk(act["doc_id"], act["title"], (section["section"],), f"{header}\n{part}") for part in parts]
    return chunks


def fixed_chunks(act: dict) -> list[Chunk]:
    text, spans = "", []
    for section in act["sections"]:
        start = len(text)
        text += f"{section['section']}. {section['heading']}\n{section['text']}\n"
        spans.append((section["section"], start, len(text)))
    chunks = []
    for start in range(0, len(text), CHUNK_CHARS - OVERLAP_CHARS):
        end = min(start + CHUNK_CHARS, len(text))
        held = tuple(
            number for number, a, b in spans
            if min(b, end) - max(a, start) >= min(MIN_SECTION_OVERLAP, b - a)
        )
        chunks.append(Chunk(act["doc_id"], act["title"], held, text[start:end]))
        if end == len(text):
            break
    return chunks


CHUNKERS = {"fixed": fixed_chunks, "section": section_chunks}


def build_chunks(strategy: str) -> list[Chunk]:
    return [chunk for act in load_acts() for chunk in CHUNKERS[strategy](act)]
