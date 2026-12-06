"""
Segment Országgyűlési napló PDFs (parlament.hu transcripts) into one row per speech.

    python parse_naplo.py                        # naplo/2025/*.pdf -> naplo_speeches_2025.csv
    python parse_naplo.py --pdf-dir naplo/2025 --out naplo_speeches_2025.csv

Columns:
    Date            sitting date, from the file name (nyYYMMDD[-n])
    session_id      file name stem, e.g. ny260527-1
    speech_order    1, 2, ... order of the speech within the session
    Speaker_name    e.g. "Dr. Hegedűs Zsolt Csaba"; for "ELNÖK" turns, the chair at that moment
    Speaker_role    "MP" for MPs, "Chairperson" for the chair, otherwise the role as printed
                    (e.g. "egészségügyi miniszter", "jegyző", "nemzetiségi szószóló")
    Speaker_party   party in the heading, e.g. "Fidesz", "TISZA"; empty for ministers, the chair, etc.
    Party_orientation  "Left" / "Right" like the original dataset's merged label; empty when there is no party
    speech          the speech text, with page headers, time stamps, hyphenation and
                    parenthesised notes (applause, interjections) removed

Needs pypdf. Extracted text is cached in <pdf-dir>/.text/ so reruns are fast.
"""
import argparse
import re
from datetime import datetime
from pathlib import Path

import pandas as pd
from pypdf import PdfReader

# Same two classes as the original dataset: ParlaMint-HU's party orientation, merged into Left/Right the way
# Project 1 does it (Centre is dropped, so Momentum gets no label; independents have no party).
#   Fidesz: Right to far-right, KDNP: Right, Mi Hazánk: Far-right, Jobbik: Centre-right,
#   DK, MSZP: Centre-left, Párbeszéd: Centre-left to left, LMP: Centre to centre-left, Momentum: Centre
# TISZA is not in the ParlaMint data; labelled Right by decision of the project team.
PARTY_ORIENTATION = {
    "Fidesz": "Right", "KDNP": "Right", "Mi Hazánk": "Right", "Jobbik": "Right", "TISZA": "Right",
    "DK": "Left", "MSZP": "Left", "Párbeszéd": "Left", "LMP": "Left",
}
NO_ORIENTATION = {"Momentum", "független"}

UP = "A-ZÁÉÍÓÖŐÚÜŰ"
LOW = "a-záéíóöőúüű"

# a speaker heading starts with at least two upper-case name words (DR., V. and hyphenated names allowed)
HEADING_START = re.compile(rf"^((?:DR\. |[{UP}]\. )?[{UP}][{UP}\-]+(?: [{UP}][{UP}\-]+)+)(?=[ ,:(]|$)")
PAGE_HEADER = re.compile(r"^\d+ Az Országgyűlés .*20\d\d\..* \d+\s*$")  # "287 Az Országgyűlés ... 2026. június 1-jén, hétfőn 288"
TIME_MARK = re.compile(r"^\(\d{1,2}[.:]\d{2}\)$")
CHAIR = re.compile(r"Elnök: (.+?)\s*$")
SESSION_START = re.compile(r"^\(\d{1,2}\.\d{2} óra - Elnök:")
SESSION_END = re.compile(r"ért véget\.?\)")
# notes in parentheses that start with a capital letter: (Taps a ... soraiban.) (Rétvári Bence: ...) (Szavazás.)
NOTE = re.compile(rf"\s*\([{UP}][^()]*\)")


def pdf_text(pdf, cache_dir):
    cache = cache_dir / (pdf.stem + ".txt")
    if cache.exists():
        return cache.read_text(encoding="utf-8")
    text = "\n".join(page.extract_text() or "" for page in PdfReader(pdf).pages)
    cache.write_text(text, encoding="utf-8")
    return text


def join_lines(lines):
    """Join wrapped lines, undoing end-of-line hyphenation (kö-\\nszöntik -> köszöntik)."""
    out = ""
    for line in (l.strip() for l in lines):
        if not line:
            continue
        if re.search(rf"[{LOW}{UP}]-$", out) and re.match(rf"[{LOW}]", line):
            out = out[:-1] + line
        else:
            out = f"{out} {line}" if out else line
    return out


def clean_speech(text):
    prev = None
    while prev != text:  # notes can be nested: (Közbeszólás: (...))
        prev, text = text, NOTE.sub("", text)
    return re.sub(r"\s+", " ", text).strip()


def parse_heading(heading, chair):
    """'DR. MÁTHÉ ZSUZSA (KDNP)' -> (name, role, party)."""
    m = HEADING_START.match(heading)
    caps, rest = m.group(1), heading[m.end():].strip(" ,")
    name = caps.title()
    party = ""
    if pm := re.match(r"\(([^)]+)\)", rest):
        party, rest = pm.group(1).strip("( "), rest[pm.end():].strip(" ,")  # "((DK)" typo in one PDF
    elif pm := re.search(r"\b[Aa]z? (.+?) képviselőcsoportja", rest):  # "a Fidesz ..." / "az MSZP ..."
        party = pm.group(1).strip()
    party = {"FIDESZ": "Fidesz", "MI HAZÁNK": "Mi Hazánk"}.get(party.upper(), party)
    role = "MP" if party else (rest or "MP")
    return name, role, party


def segment(text, session_id):
    lines = text.splitlines()
    # the body starts at the first page header (everything before is the cover and table of contents)
    start = next((i for i, l in enumerate(lines) if PAGE_HEADER.match(l.strip())), None)
    if start is None:
        raise ValueError(f"{session_id}: no page header found")
    end = next((i for i, l in enumerate(lines) if i > start and SESSION_END.search(l)), len(lines))

    # chair at the start: the last "Elnök: X" before the body (cover page or opening time stamp)
    chair = None
    for l in lines[:start]:
        if m := CHAIR.search(l.strip()):
            chair = m.group(1).replace("dr. ", "Dr. ")
    rows, cur, prev_blank = [], None, True
    i = start
    while i <= min(end, len(lines) - 1):
        s = lines[i].strip()
        i += 1
        if m := CHAIR.search(s):
            chair = m.group(1).replace("dr. ", "Dr. ")
        if (not s or PAGE_HEADER.match(s) or TIME_MARK.match(s) or s.startswith(("Jegyzők:", "Elnök:"))
                or SESSION_START.match(s) or s.startswith("(Szünet")):
            prev_blank = prev_blank or not s
            continue
        # a heading follows a blank line, starts with an upper-case name and reaches ':' within 3 lines
        if prev_blank and (s.startswith(("ELNÖK:", "ELNÖK ")) or HEADING_START.match(s)):
            block = [s]
            while ":" not in " ".join(block) and len(block) < 3 and i < len(lines):
                block.append(lines[i].strip())
                i += 1
            joined = join_lines(block)
            if ":" in joined:
                heading, first = joined.split(":", 1)
                if cur:
                    rows.append(cur)
                if heading.strip() == "ELNÖK":
                    name, role, party = chair, "Chairperson", ""
                elif heading.startswith("ELNÖK "):  # "ELNÖK DÚRÓ DÓRA:" names the chair directly
                    chair = name = heading[6:].strip().title()
                    role, party = "Chairperson", ""
                else:
                    name, role, party = parse_heading(heading.strip(), chair)
                    if "a továbbiakban ELNÖK" in heading:  # opening chair (korelnök) of the inaugural sitting
                        chair, role, party = name, "Chairperson", ""
                cur = {"Speaker_name": name, "Speaker_role": role, "Speaker_party": party, "lines": [first]}
                prev_blank = False
                continue
            i -= len(block) - 1  # not a heading: treat the first line as speech text
        if cur:
            cur["lines"].append(s)
        prev_blank = False
    if cur:
        rows.append(cur)

    for n, r in enumerate(rows, 1):
        r["speech_order"] = n
        r["speech"] = clean_speech(join_lines(r.pop("lines")))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pdf-dir", type=Path, default=Path("naplo/2025"))
    p.add_argument("--out", type=Path, default=Path("naplo_speeches_2025.csv"))
    args = p.parse_args()

    cache_dir = args.pdf_dir / ".text"
    cache_dir.mkdir(exist_ok=True)
    frames = []
    for pdf in sorted(args.pdf_dir.glob("*.pdf")):
        sid = re.search(r"ny\d{6}(?:-\d+)?", pdf.stem).group(0)
        date = datetime.strptime(sid[2:8], "%y%m%d").date().isoformat()
        rows = segment(pdf_text(pdf, cache_dir), sid)
        df = pd.DataFrame(rows).assign(Date=date, session_id=sid)
        frames.append(df)
        print(f"{sid}: {len(df)} speeches")

    out = pd.concat(frames, ignore_index=True)
    out["Party_orientation"] = out["Speaker_party"].map(PARTY_ORIENTATION).fillna("")
    unmapped = set(out.loc[(out["Speaker_party"] != "") & (out["Party_orientation"] == ""), "Speaker_party"]) - NO_ORIENTATION
    if unmapped:
        print(f"warning: no orientation for parties {sorted(unmapped)}")
    cols = ["Date", "session_id", "speech_order", "Speaker_name", "Speaker_role", "Speaker_party",
            "Party_orientation", "speech"]
    out = out[cols]
    out = out[out["speech"].str.len() > 0].reset_index(drop=True)
    out.to_csv(args.out, index=False)
    print(f"{len(out)} speeches from {len(frames)} sessions -> {args.out}")


if __name__ == "__main__":
    main()
