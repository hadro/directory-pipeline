"""Join side-by-side pieces of one printed row before alignment.

Measured in docs/evidence/2026-11-17-indra-lines/ (the "row join") and in the
column roadmap's Phase 0 error budget (PR #17): on Surya lines it cuts Tulsa's
street pages from 15.8% to 7.9% wrong boxes and lifts the Green Books, with no
picture mask. The evidence scripts import this module, so
what was measured and what ships cannot drift.
"""
from __future__ import annotations

import re

JOIN_SHARE = 0.75   # share of each piece's words that must appear in the one Gemini line


def _words(text: str) -> set[str]:
    return set(re.sub(r"[^a-z0-9]+", " ", (text or "").lower()).split())


def join_rows(lines: list[dict], gl: list[str]) -> list[dict]:
    """Join side-by-side pieces of one printed row that Gemini wrote as one line.

    Detectors box a house number apart from its name (Tulsa's street pages), and a
    name apart from its address across a dot leader (the Green Book). Gemini writes
    each row as one line, and alignment pairs one line with one box. Two pieces on
    the same row, with no box between them, are joined when most of each piece's
    words appear together in a single Gemini line. Two columns' pieces rarely share
    a Gemini line, but they can: where Gemini read across the columns (Guard 2
    pages), or where two one-word pieces both occur in some line. Checked by eye on
    Guard 2 pages (2026-12-08): 2 of the 24 widest-gap joins crossed a gutter, 0 of
    36 random joins.

    Returns the lines sorted left to right; the joined line keeps the first piece's
    other keys.
    """
    gem = [_words(g) for g in gl]
    by_word: dict[str, set[int]] = {}
    for i, ws in enumerate(gem):
        for w in ws:
            by_word.setdefault(w, set()).add(i)

    def together(a: set, b: set) -> bool:
        if not a or not b:
            return False
        cands = set().union(*(by_word.get(w, set()) for w in a | b))
        return any(len(a & gem[i]) >= JOIN_SHARE * len(a) and len(b & gem[i]) >= JOIN_SHARE * len(b)
                   for i in cands)

    lines = sorted(lines, key=lambda ln: (ln["bbox"][0], ln["bbox"][1]))
    out, used = [], set()
    for i, ln in enumerate(lines):
        if i in used:
            continue
        cur = dict(ln)
        while True:
            x0, y0, x1, y1 = cur["bbox"]
            right = [j for j, m in enumerate(lines) if j not in used and j != i and m["bbox"][0] >= x1 - 2
                     and min(y1, m["bbox"][3]) - max(y0, m["bbox"][1])
                     >= 0.6 * min(y1 - y0, m["bbox"][3] - m["bbox"][1])]
            if not right:
                break
            j = min(right, key=lambda j: lines[j]["bbox"][0])
            nxt = lines[j]
            if not together(_words(cur.get("text", "")), _words(nxt.get("text", ""))):
                break
            used.add(j)
            b = nxt["bbox"]
            cur["bbox"] = [x0, min(y0, b[1]), max(x1, b[2]), max(y1, b[3])]
            cur["text"] = f"{cur.get('text', '')} {nxt.get('text', '')}".strip()
        out.append(cur)
    return out
