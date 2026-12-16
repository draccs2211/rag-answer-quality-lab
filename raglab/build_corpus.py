"""Build data/corpus/*.json (one file per Act) from the Zenodo Central Acts dataset.

Source: S. Parashar, "An annotated dataset of Central Acts enacted by the Indian
Parliament for legal research", doi:10.5281/zenodo.5088102, CC-BY-4.0.

The output is committed, so this only needs to be re-run to reproduce the corpus:
    python -m raglab.build_corpus
"""
import hashlib
import http.client
import io
import json
import re
import urllib.request
import zipfile

from raglab.config import CORPUS_DIR, ROOT

URL = "https://zenodo.org/api/records/5088102/files/annotatedCentralActs.zip/content"
RAW_ZIP = ROOT / "data" / "raw" / "annotatedCentralActs.zip"
MD5 = "e382eec2d08728be2bd19b02ba442b8e"

# slug -> file name inside the zip
ACTS = {
    "contract-1872": "A1872-9.json",
    "negotiable-instruments-1881": "A1881-26.json",
    "sale-of-goods-1930": "193003.json",
    "payment-of-wages-1936": "a1936-4.json",
    "minimum-wages-1948": "A1948-11.json",
    "special-marriage-1954": "195443.json",
    "hindu-marriage-1955": "a1955__25.json",
    "copyright-1957": "a1957-14.json",
    "dowry-prohibition-1961": "196128.json",
    "maternity-benefit-1961": "A1961-53.json",
    "limitation-1963": "A1963-36.json",
    "gratuity-1972": "a1972-39.json",
    "equal-remuneration-1976": "A1976-25.json",
    "consumer-protection-1986": "A1986-68.json",
    "legal-services-1987": "198739.json",
    "arbitration-1996": "A1996-26.json",
    "trade-marks-1999": "A1999-47.json",
    "information-technology-2000": "A2000-21.json",
    "competition-2002": "A2003-12.json",
    "right-to-information-2005": "200522.json",
    "domestic-violence-2005": "200543.json",
    "food-safety-2006": "a2006-34.json",
    "senior-citizens-2007": "200756.json",
    "sexual-harassment-workplace-2013": "201314.json",
    "real-estate-2016": "A2016-16.json",
    "consumer-protection-2019": "a2019-35.json",
}


def flatten(node) -> list[str]:
    """Turn nested {"text": ..., "contains": {...}} paragraphs into ordered lines."""
    if isinstance(node, str):
        return [node]
    if "text" in node or "contains" in node:
        head = [node["text"]] if node.get("text") else []
        return head + flatten(node.get("contains") or {})
    return [line for child in node.values() for line in flatten(child)]


def clean(text: str) -> str:
    text = re.sub(r"\b\d{0,2}\*{3}", "", text)  # "2***" marks words omitted by an amendment
    text = re.sub(r"\b\d{1,2}\[", "[", text)  # "4[...]" is a footnote number, not statute text
    return re.sub(r"\s+", " ", text).strip()


# State amendments follow the national text, usually under a heading. Section 22A of the
# Minimum Wages Act has no heading, only the state name on its own line.
STATE_AMENDMENT = re.compile(
    r"STATE AMENDMENTS?\b|^[A-Z][A-Za-z ]+\n(?=(?:Amendment|Substitution|Insertion) of )", re.MULTILINE
)


def split_state_amendments(text: str) -> tuple[str, str]:
    """Return (national text, state amendments)."""
    match = STATE_AMENDMENT.search(text)
    if not match:
        return text, ""
    return text[: match.start()].strip(), text[match.start():].strip()


def find_sections(node, chapter=""):
    """Yield (chapter, label, section); Sections may sit under Chapters, Parts or Subheadings."""
    if isinstance(node, list):  # "Subheadings" is a list, unlike every other level
        for item in node:
            yield from find_sections(item, chapter)
        return
    if not isinstance(node, dict):
        return
    if node.get("ID") or node.get("Name"):
        chapter = clean(f"{node.get('ID', '')} {node.get('Name', '')}")
    for key, value in node.items():
        if key == "Sections":
            for label, section in value.items():
                yield chapter, label, section
        elif isinstance(value, (dict, list)):
            yield from find_sections(value, chapter)


def parse_act(slug: str, raw: dict) -> dict:
    sections = []
    for chapter, label, section in find_sections(raw):
        number = re.search(r"\d+(-?[A-Z]+)?", label)
        text = "\n".join(filter(None, map(clean, flatten(section.get("paragraphs") or {}))))
        if not number or not text:
            continue
        text, state_amendments = split_state_amendments(text)
        sections.append({
            "section": number.group().replace("-", ""),  # "53-O" -> "53O"
            "heading": clean(section.get("heading", "")),
            "chapter": chapter,
            "text": text,
            **({"state_amendments": state_amendments} if state_amendments else {}),
        })
    return {
        "doc_id": slug,
        "title": clean(raw["Act Title"]).title().replace("'S", "'s"),
        "act_id": clean(raw["Act ID"]),
        "enacted": clean(raw["Enactment Date"]).strip("[]. "),
        "sections": sections,
    }


def download(attempts: int = 3) -> bytes:
    """Return the dataset zip, from data/raw/ if a verified copy is already there."""
    if RAW_ZIP.exists() and hashlib.md5(RAW_ZIP.read_bytes()).hexdigest() == MD5:
        return RAW_ZIP.read_bytes()
    for attempt in range(1, attempts + 1):
        print(f"Downloading dataset (13 MB), attempt {attempt}...")
        try:
            blob = urllib.request.urlopen(URL, timeout=300).read()
        except (OSError, http.client.HTTPException) as error:
            print(f"  failed: {error}")
            continue
        if hashlib.md5(blob).hexdigest() != MD5:
            raise SystemExit("Checksum mismatch: the upstream dataset changed.")
        RAW_ZIP.parent.mkdir(parents=True, exist_ok=True)
        RAW_ZIP.write_bytes(blob)
        return blob
    raise SystemExit("Download failed.")


def main():
    archive = zipfile.ZipFile(io.BytesIO(download()))
    paths = {name.split("/")[-1]: name for name in archive.namelist()}
    CORPUS_DIR.mkdir(parents=True, exist_ok=True)
    for slug, filename in ACTS.items():
        act = parse_act(slug, json.loads(archive.read(paths[filename]).decode("utf-8")))
        out = CORPUS_DIR / f"{slug}.json"
        out.write_text(json.dumps(act, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"{slug:35} {len(act['sections']):4} sections")


if __name__ == "__main__":
    main()
