"""Find the reference lists in an attachment's text, to leave them out of the passage index.

Used when ``semantic_search.chunking.strip_reference_lists`` is on. Pure functions: no I/O,
no model. A bibliography indexed as passages is clutter in search results (its passages
match a query by the titles they list, not by what the document says) and costs index space
and embedding calls.

Detection works on density, not on line structure, because text extracted from PDFs often
runs the entries of a list together. Endnote sections are kept: they often hold the
author's own argument. Numbering alone does not mark notes, since bibliographies are
numbered too (``1.``, ``1)``, ``[1]``); what tells the two apart is that nearly every entry
of a bibliography has a year, while notes include ``Ibid.``, short forms and discursive
text without one.
"""

from __future__ import annotations

import bisect
import re

#: Width of the window that is tested, and the step between windows, in characters.
WINDOW = 1500
STEP = 250
#: Windows that must look like references, of the (up to) WINDOW // STEP covering a block.
MIN_FLAGGED = 4
#: Shorter stretches are kept as text.
MIN_SPAN = 2000
#: Kept text shorter than this (a page number, a title line) leaves the list-only file whole.
MIN_KEPT = 200
#: A numbered segment is notes when at least NOTES_MIN_NO_YEAR of its entries have no
#: year, when at least NOTES_MIN_FORMULA open with a citation formula only notes use
#: (``Ibid.``, ``See``, ``Cf.``), or when at least NOTES_MIN_NOTE_OPENING open the way notes
#: do in general (also ``On this``, ``I``, ``It``, which can open a title too). On the
#: evaluation library no numbered reference list had an entry opening with a formula, while
#: endnote sections made almost wholly of dated full citations had one in 5 to 20.
NOTES_MIN_NO_YEAR = 0.2
NOTES_MIN_FORMULA = 0.03
NOTES_MIN_NOTE_OPENING = 0.2

_YEAR = re.compile(r"\b(?:1[89]|20)\d\d[a-z]?\b")
# A page range ends an entry ("123–145.", also glued to a comma: "(1987),114-139."); a
# decimal range ("0.31-0.53", "0,31-0,53") is no cue.
_CUE = re.compile(
    r"\b[Pp]p?\.(?=\s*\d)|\b[Dd][Oo][Ii]\b|University Press|\bPress\b|\b[Vv]ol\.|\bVerlag\b"
    r"|(?<![.\d])(?<!\d,)\d{1,6}\s*[–-]\s*\d{1,6}\.(?!\d)|\([Ee]ds?\.\)|\bJournal of\b"
    r"|\b\d{1,4}\s?\(\d{1,4}\):\s?\d{1,6}\s*[–-]\s*\d"
    r"|(?<![\w.&-])[A-Z][\w.&-]{0,30}\s\d{1,4}\s?\(\d{1,4}\):\s?\d"
    r"|\barXiv\b|\bIn Proc(?:eedings|\.)",
)
# A line that ends with a year, as entries without page numbers do ("..., 31, 2018.").
_YEAR_AT_LINE_END = re.compile(r"\b(?:1[89]|20)\d\d[a-z]?\)?\.?[ \t]*\r?\f?$", re.M)
# An entry that ends with its year, as computer-science entries do ("Authors. Title. Venue,
# 2018."): counted as a cue only on a line that also holds two sentence breaks, the first
# after a list of names, so a timeline ("Founded in Paris, 1990.") does not count.
# The authors' sentence of such an entry: "A, B, and C." or a single name ("[1] Eugene A. Asarin").
_AUTHOR_PARTICLES = frozenset("and & et al al. von van de der den du da di del la le dos bin".split())
_AUTHOR_TOKEN = re.compile(r"[^\W\d_][\w'’.\u2010\u2011-]{0,30}")
_AUTHOR_LABEL = re.compile(r"[\s*_]*(?:\[[^\]\n]{0,60}\]|\(?\d{1,3}[.)]?)?[\s.*_]*")


def _is_author_list(text: str, a: int, b: int) -> bool:
    """Whether ``text[a:b]`` is a list of names: capitalised words, initials and name
    particles ("von", "and"), after an optional number or bracketed label."""
    a = _AUTHOR_LABEL.match(text, a, b).end()
    tokens = re.split(r"[ \t,]+", text[a:b].strip(" \t,"))
    return 0 < len(tokens) <= 100 and all(
        t in _AUTHOR_PARTICLES or (t[:1].isupper() and _AUTHOR_TOKEN.fullmatch(t)) for t in tokens
    )


_YEAR_LAST = re.compile(r", (?:1[89]|20)\d\d[a-z]?\.[ \t]*(?=\r?\n|\f|\Z)")
# An author initial; place and era abbreviations (U.S., E.U., D.C., B.C.) are not initials.
_INITIAL = re.compile(
    r"(?<![A-Z]\.)\b(?!(?:U\.[SKN]|E\.U|D\.C|A\.D|B\.C|A\.M|P\.M)(?![a-z]))[A-Z]\.(?:\s?[A-Z]\.)?[,\s]"
)
# Headings stand alone on a line; a page break (form feed) also starts one.
_LINE_START = r"(?:^|(?<=\f))"
# A heading may carry its section number: "7. Notes", "VII. REFERENCES", "7.2. Bibliography",
# or after a Markdown "#" a bare one ("# 7 References"). A bare number without "#" is a
# page header ("94 References"), which must not cut the list it runs over.
_SECTION_NUMBER = r"(?:\d{1,2}(?:\.\d{1,2})*|[IVXLC]{1,6})"
_HEAD_START = (
    _LINE_START + r"(?:[ \t]*#+[ \t]*[*_]*(?:" + _SECTION_NUMBER + r"\.?[ \t]+[*_]*)?"
    r"|[#*_ \t]*(?:(?:" + _SECTION_NUMBER + r"\.|\d{1,2}(?:\.\d{1,2})+)[ \t]+[*_]*)?)"
)
# A heading line is not followed by a lower-case line: that is a wrapped entry ("51. Notes" /
# "on method.", "Translation and" / "Notes" / "by A. Bloom").
_HEAD_END = r"[*_ \t:.#]*\r?(?:$|(?=\f))(?!\r?\n[ \t]*(?-i:[a-z]))"
_LIST_HEADING = re.compile(
    _HEAD_START + r"(?:references|bibliography|works cited|literature cited"
    r"|literatur(?:verzeichnis)?)" + _HEAD_END,
    re.I | re.M,
)
_NOTES_HEADING = re.compile(_HEAD_START + r"(?:notes|endnotes|anmerkungen)" + _HEAD_END, re.I | re.M)
# A heading that names both: where a stretch starts and where it is cut, but whether it is
# kept is left to its content (it may hold notes or only citations).
_MIXED_HEADING = re.compile(_HEAD_START + r"(?:notes and references|references and notes)" + _HEAD_END, re.I | re.M)
# An entry number at a line start or after whitespace: 1.  1)  [1]  or a bare 1, before a
# capital (any script) or a note's lower-case opening (vgl., ebd., cf., ibid., id., see).
_ENTRY_MARK = re.compile(
    r"(?:^|(?<=\s))(?:\[?(\d{1,3})[\].)]?|\(?<sup>(\d{1,3})</sup>\)?)\s+"
    r"(?=[^\W\d_a-z]|[\"“‘*(\[]|(?:vgl|ebd|cf|ibid|id|see|siehe)\b)",
    re.M,
)
# A date for the notes test: any year from 1500 (notes cite old works too), or the marks a
# reference list uses for a work without one, so "n.d." entries do not read as notes.
_ANY_YEAR = re.compile(r"\b(?:1[5-9]|20)\d\d[a-z]?\b|\bn\.\s?d\.|\bforthcoming\b|\bin press\b", re.I)


# A citation formula that opens notes and never a bibliography entry or a title
# ("See, J." is an author named See).
_NOTE_FORMULA = re.compile(
    r"\s*[*_]*(?:see\b(?!,)|but see\b|cf\.|ibid\b|id\.|op\.\s?cit|compare\b|quoted\b|cited\b"
    r"|for (?:example|instance|further|more on|discussions?|an overview|a (?:discussion|critique|review|survey|summary))\b"
    r"|vgl\.|siehe\b|ebd\.)",
    re.I,
)
# How a note opens and a bibliography entry (author or title first) does not.
_NOTE_OPENING = re.compile(
    r"\s*[*_]*(?:see\b|cf\.|ibid\b|id\.|op\.\s?cit|compare\b|quoted\b|cited\b|note\b"
    r"|for (?:a|an|the|further|more|discussion|example|instance)\b|on (?:this|the|that)\b"
    r"|as\b|this\b|that\b|these\b|i\b(?!\.)|it\b|in (?:this|the|my|his|her|their)\b"
    r"|here\b|there\b|but\b|thus\b|vgl\.|siehe\b|ebd\.)",
    re.I,
)


def _block_counts(pattern: re.Pattern[str], text: str, n_blocks: int) -> list[int]:
    """Matches of ``pattern`` per STEP-character block, by start position."""
    counts = [0] * n_blocks
    for m in pattern.finditer(text):
        counts[min(m.start() // STEP, n_blocks - 1)] += 1
    return counts


class _Counts:
    """Years, citation cues and initials per STEP-character block of a text."""

    def __init__(self, text: str) -> None:
        self.n = len(text)
        self.n_blocks = (self.n + STEP - 1) // STEP
        self.years = _block_counts(_YEAR, text, self.n_blocks)
        self.cues = _block_counts(_CUE, text, self.n_blocks)
        for m in _YEAR_LAST.finditer(text):
            floor = max(0, m.start() - _LONG_LINE)
            ls = max(text.rfind("\n", floor, m.start()), text.rfind("\f", floor, m.start())) + 1
            if not ls:  # a long line: drop the name cut by the window
                cut = re.compile(r"[ \t,]+").search(text, floor, m.start())
                ls = cut.end() if cut and floor else floor
            first = text.find(". ", _AUTHOR_LABEL.match(text, ls, m.start()).end(), m.start())
            if first != -1 and text.count(". ", first + 2, m.start()) >= 1 and _is_author_list(text, ls, first):
                self.cues[min(m.start() // STEP, self.n_blocks - 1)] += 1
        self.initials = _block_counts(_INITIAL, text, self.n_blocks)

    def any_signal(self, blk: int) -> bool:
        return bool(self.years[blk] or self.cues[blk] or self.initials[blk])


def _candidate_stretches(c: _Counts) -> list[tuple[int, int]]:
    """Stretches where most windows covering each block look like a reference list."""
    n, n_blocks = c.n, c.n_blocks
    per_window = WINDOW // STEP
    # Window w covers blocks w .. w+per_window-1; windows start at every block that leaves
    # a full window, plus the first block when the text is shorter than one window.
    last_start = max(0, n_blocks - per_window)
    flagged = []
    for w in range(last_start + 1):
        sl = slice(w, w + per_window)
        flagged.append(sum(c.years[sl]) >= 6 and (sum(c.cues[sl]) >= 4 or sum(c.initials[sl]) >= 10))
    out: list[tuple[int, int]] = []
    cur: list[int] | None = None
    for blk in range(n_blocks):
        covering = flagged[max(0, blk - per_window + 1) : min(blk, last_start) + 1]
        is_ref = bool(covering) and sum(covering) >= min(MIN_FLAGGED, len(covering))
        if is_ref and cur is None:
            cur = [blk, blk]
        elif is_ref and cur is not None:
            cur[1] = blk
        elif cur is not None:
            out.append((cur[0], cur[1]))
            cur = None
    if cur is not None:
        out.append((cur[0], cur[1]))
    # The vote reaches a little past a dense stretch: edge blocks without a year, a cue or
    # an initial are not part of a list. _snap_end then cuts the end back to the list's
    # last line, so a short dense footnote does not grow past MIN_SPAN with the body text
    # after it. (Requiring a cue or initial at the start too would lose lists whose entries
    # give full first names and no page numbers.)
    trimmed = []
    for first, last in out:
        while first <= last and not c.any_signal(first):
            first += 1
        while last >= first and not c.any_signal(last):
            last -= 1
        if first <= last:
            trimmed.append((first * STEP, n if last == n_blocks - 1 else (last + 1) * STEP))
    return trimmed


def _line_matches(pattern: re.Pattern[str], text: str, lo: int, hi: int) -> list[re.Match[str]]:
    """Matches of a line-anchored ``pattern`` that start in ``[lo, hi)``, tested against their
    whole line: ``finditer``'s ``endpos`` would let ``$`` match in the middle of a line."""
    n = len(text)
    out = []
    # A heading or an entry's last line is short: a line running past hi + 200 is not one.
    for m in pattern.finditer(text, lo, min(n, hi + 200)):
        if m.start() >= hi:
            break
        if m.end() == n or text[m.end()] in "\r\n\f":
            out.append(m)
    return out


def _headings(pattern: re.Pattern[str], text: str, lo: int, hi: int) -> list[int]:
    """Starts of the headings in ``[lo, hi)``."""
    return [m.start() for m in _line_matches(pattern, text, lo, hi)]


def _snap_start(text: str, a: int, c: _Counts, floor: int = 0) -> int:
    """Move a stretch's start to a list heading close before it, else to the next line start.

    Never before ``floor``, the end of the previous candidate (kept or not), so a stretch
    cannot reach back into one that was kept as notes; and never back across a block with
    no year, cue or initial, which is body text, not a preamble to the list. (Only the
    last heading is tried: an earlier one lies behind the same blocks and more.)
    """
    lo, hi = max(floor, a - WINDOW), min(len(text), a + STEP)
    headings = sorted(_headings(_LIST_HEADING, text, lo, hi) + _headings(_MIXED_HEADING, text, lo, hi))
    if headings:
        h = headings[-1]
        if h >= a or all(c.any_signal(k) for k in range(h // STEP + 1, a // STEP)):
            return h
    if a == 0 or text[a - 1] in "\n\f":
        return a
    # Forward, not back: a few entries left in cost less than body text taken out.
    nl = _LINE_BREAK.search(text, a, a + STEP)
    return nl.end() if nl else a


# A line that looks like the heading of what follows a list: short, after a blank line or a
# page break, with no closing full stop or comma ("Appendix", "## Chapter 2").
_HEADING_LIKE = re.compile(
    r"(?:(?<=\n\n)|(?<=\f)|(?<=\n\r\n))[ \t#*_]*[A-Z0-9](?:[^\n]{0,77}[^\s.,;:*_])?[ \t*_]*\r?$", re.M
)
# Where a paragraph starts: after a blank line or a page break.
_PARAGRAPH_BREAK = re.compile(r"\n[ \t\r]*\n|\f")
#: A line longer than this is run-together text, cut at sentences instead of lines.
_LONG_LINE = 400


_RUN_GAP = 300  # most chars between two signs inside run-together entries
_LINE_BREAK = re.compile(r"[\n\f]")
# The end of a sentence in run-together text: a full stop before a space or a line's end.
_SENTENCE_STOP = re.compile(r"\.(?:[ \t]|\r?\n|\f)")
# How the wrapped tail of an entry starts on its own line: lower case, a digit, a bracket.
_WRAPPED_TAIL = re.compile(r"[a-z\d(\[–-]")
# Prose, not a citation: a word that titles and author lists rarely use, or four lower-case
# words in a row.
_PROSE_WORD = re.compile(
    r"\b(?:is|are|was|were|that|this|not|we|it|which|but|they|would|can|could|has|have|there|because|if)\b"
)
_PROSE_RUN = re.compile(
    r"\b(?:is|are|was|were|that|this|not|we|it|which|but|they|would|can|could|has|have|there|because|if)\b"
    r"|\b[a-z]+(?:[ \t]+[a-z]+){3}\b"
)
# A full stop that ends no entry: after an initial ("J. ") or an abbreviation ("pp.").
_NO_STOP_BEFORE = re.compile(r"(?:\b[A-Z]|\b(?:pp?|eds?|vols?|nos?|trans|cf|vgl|Hg|Hrsg))$")


def _entry_stop(text: str, lo: int, hi: int) -> int:
    """End of the first full stop in ``[lo, hi)`` that ends an entry, or -1."""
    for m in _SENTENCE_STOP.finditer(text, lo, hi):
        if not _NO_STOP_BEFORE.search(text, max(0, m.start() - 6), m.start()):
            return m.end()
    return -1


# A line that stops mid-entry: after a comma, "&", "in", "pp.", "doi:" and the like.
_UNFINISHED = re.compile(r"(?:[,&:;(\[–-]|\b(?:and|in|of|eds?\.|pp\.))[ \t]*\r?$")
_ENTRY_START = re.compile(
    r"[ \t*_]*(?:\[?\d{1,3}[\].)]|\d{1,3}\s+[A-Z][\w'’\u2010\u2011-]+\s[A-Z]{1,3}\b|[A-Z][\w'’\u2010\u2011-]+,\s|[A-Z][\w'’.\u2010\u2011-]+(?: [A-Z][\w'’.\u2010\u2011-]+){1,3},|[—–-]{2,}|_{3,}|—)"
)
_SENTENCE_LINE = re.compile(r"[ \t]*[A-Z][^\n]*[.!?][\"”’)]?[ \t]*\r?\n?$")
# A year as an entry carries it: "(2001)" or "..., 2018." (not "in 2020.").
_ENTRY_YEAR = re.compile(r"\(\s?(?:1[89]|20)\d\d[a-z]?\s?\)|, (?:1[89]|20)\d\d[a-z]?\.")


def _line_end(text: str, pos: int) -> int:
    """End of the line at ``pos``: after its newline or page break, or the text's end.

    Past :data:`_LONG_LINE` characters the line counts as long and the search stops."""
    m = _LINE_BREAK.search(text, pos, pos + _LONG_LINE + 1)
    return m.end() if m else min(len(text), pos + _LONG_LINE + 1)


def _entry_line(text: str, ls: int, le: int, a: int) -> bool:
    """Whether the line ``text[ls:le]`` reads as part of a list entry.

    It needs a cue, an initial, or a year closing the line, and its paragraph needs a year:
    a sentence after a list that cites a page, or ends with a year, is prose. A line whose
    only sign is a closing year also needs the commas or quotes of a citation.
    """
    line = text[ls:le]
    cue = _CUE.search(line) or _INITIAL.search(line)
    if not cue and not _YEAR_AT_LINE_END.search(line):
        return False
    if not cue and line.count(",") < 2 and not any(q in line for q in '*"“”'):
        return False
    lo = max(a, ls - 600)
    breaks = [m.end() for m in _PARAGRAPH_BREAK.finditer(text, lo, ls + 1)]
    para = text[breaks[-1] if breaks else lo : le]
    return bool(_ANY_YEAR.search(para))


def _snap_end(text: str, a: int, b: int) -> int:
    """Move a stretch's end to the end of the list: the end of its last entry line.

    The vote and the block grid reach past a list, or stop a line short of its end. What
    follows a list (a heading, the next chapter's first lines, a sentence that cites a page
    or mentions a year) stays as text. Run-together text is cut after the last sentence
    with a citation sign. When in doubt the end stays where it is or moves back.
    """
    n = len(text)
    # Finish the line the block edge cut, if it ends within a block, then take the lines
    # after it that read as entries (the vote can stop an entry or two short).
    # An entry's continuation lines carry no sign ("of voting',"), so up to two lines
    # without one may come between entry lines.
    eol = _LINE_BREAK.search(text, b, min(n, b + STEP)) if b < n else None
    hi = n if b >= n else (eol.end() if eol else b)
    pos, gap = hi, 0
    while pos < min(n, b + 2 * STEP):
        nle = _line_end(text, pos)
        if nle - pos > _LONG_LINE:
            break
        if _entry_line(text, pos, nle, a):
            hi, gap = nle, 0
        elif text[pos:nle].strip():
            if _SENTENCE_LINE.match(text, pos, nle) and not _entry_starts(text, nle, a):
                break  # a whole sentence without a sign is prose
            gap += 1
            if gap > 2:
                break
        pos = nle
    lo = max(a, b - WINDOW)
    end = None
    le = hi
    while le > lo:
        ls = max(text.rfind("\n", lo, le - 1), text.rfind("\f", lo, le - 1)) + 1 if le - 1 > lo else lo
        ls = max(ls, lo)
        if le - ls > _LONG_LINE:
            # Run-together entries: the end of the last sentence holding a sign. A cue may
            # have taken the full stop itself ("123-145."), so look from just before it.
            # Signs past the block edge still count while they come as close as entries do.
            signs = sorted(
                m.end() for pat in (_CUE, _INITIAL, _ENTRY_YEAR) for m in pat.finditer(text, max(ls, lo), le)
            )
            last = -1
            for at in signs:
                if at > b and (last == -1 or at - last > _RUN_GAP or at > b + 2 * STEP):
                    break
                last = at
            if last != -1:
                # The entry ends at the next full stop on its line. Past the line's end only
                # its wrapped tail counts ("2000.", "(4), 214–239."), never the next paragraph.
                limit = min(n, max(b, last) + STEP)
                br = _LINE_BREAK.search(text, last - 1, limit)
                stop = _entry_stop(text, last - 1, br.end() if br else limit)
                if stop != -1:
                    end = stop
                elif br:
                    ns = br.end()
                    while ns < limit and text[ns] in " \t\r\n\f":
                        ns += 1
                    end = br.end()
                    # The tail goes on the next line; past a blank line only when the line
                    # stopped mid-entry or the tail line does not read as prose.
                    unfinished = bool(_UNFINISHED.search(text, max(lo, last - 8), br.start()))
                    next_line = not _PARAGRAPH_BREAK.search(text, br.start(), ns)
                    tail_end = min(_line_end(text, ns), limit)
                    stop = _entry_stop(text, ns, tail_end)
                    first = stop if stop != -1 else tail_end
                    if ns < limit and (
                        unfinished
                        or (_WRAPPED_TAIL.match(text, ns) and (next_line or not _PROSE_RUN.search(text, ns, tail_end)))
                    ):
                        # The whole tail line, unless what follows its first full stop is prose (four
                        # lower-case words alone are not: titles have them).
                        end = first if _PROSE_WORD.search(text, first, tail_end) else tail_end
                elif limit == n and not _PROSE_WORD.search(text, max(b, last), n):
                    end = n  # the line runs to the end of the text
                else:
                    end = min(b, le)
            break
        if _entry_line(text, ls, le, a) and (_entry_starts(text, ls, a) or not _after_prose(text, lo, ls)):
            end = le
            break
        le = ls
    if end is None:
        return min(b, n)
    # A heading in the last block or past it starts what follows the list.
    # A heading in the last block or past it starts what follows the list, unless the line
    # after it reads as an entry (then it was the wrapped first line of one).
    for m in _line_matches(_HEADING_LIKE, text, max(a, b - STEP), end):
        if _YEAR.search(m.group()):
            continue
        ns = _line_end(text, m.start())
        while ns < n and text[ns] in "\r\n\f":  # blank lines after a running head
            ns += 1
        if ns < n and _entry_line(text, ns, _line_end(text, ns), a):
            continue
        return m.start()
    return end


def _after_prose(text: str, lo: int, ls: int) -> bool:
    """Whether the nearest non-blank line before ``ls`` (not before ``lo``) is a whole
    sentence without a citation sign: a line that follows it and cites a page or a year
    ("As J. K. Abbott showed (p. 5), ...") is prose after the list, not an entry."""
    end = ls
    while end > lo and text[end - 1] in "\r\n\f \t":
        end -= 1
    if end <= lo:
        return False
    start = max(text.rfind("\n", lo, end), text.rfind("\f", lo, end)) + 1 or lo
    line = text[max(start, lo) : end]
    if not _SENTENCE_LINE.match(line) or _CUE.search(line) or _INITIAL.search(line) or _YEAR.search(line):
        return False
    # A title in title case ("Ada Lovelace. A Study of Committees.") is no prose.
    words = re.findall(r"[^\W\d_]+", line)
    return len(words) >= 2 and sum(w[0].islower() for w in words) * 2 >= len(words)


def _entry_starts(text: str, ls: int, a: int) -> bool:
    """Whether a list entry starts on the line at ``ls``: it begins as entries do (a number,
    "Surname, ", "First Last, ", a dash for the same author) and reads as an entry."""
    stop = min(len(text), ls + 200)
    while ls < stop and text[ls] in "\r\n\f":  # blank lines between entries
        ls += 1
    if ls >= len(text) or not _ENTRY_START.match(text, ls):
        return False
    # The entry may wrap before its first sign: look a little past its first line.
    return _entry_line(text, ls, _line_end(text, ls), a) or bool(
        _YEAR.search(text, ls, ls + 300) and (_CUE.search(text, ls, ls + 300) or _INITIAL.search(text, ls, ls + 300))
    )


def _chain_marks(marks: list[re.Match[str]]) -> list[re.Match[str]]:
    """The longest chain of entry numbers n, n+1, n+2 ... among ``marks``.

    A number that does not continue a chain (a page cited in a note, a volume, a day of
    the month) is skipped. A link longer than two windows starts a new chain, and a chain
    whose entries average over a window apart is page numbers or volumes, not a list.
    Marks are taken in text order; the same number again replaces the earlier one only
    when it continues a longer chain.
    """
    chains: dict[int, list[re.Match[str]]] = {}
    for m in marks:
        num = int(m.group(1) or m.group(2))
        prev = chains.get(num - 1)
        if prev and m.start() - prev[-1].start() > 2 * WINDOW:
            prev = None
        chain = [*prev, m] if prev else [m]
        if len(chain) > len(chains.get(num, ())):
            chains[num] = chain
    good = [ch for ch in chains.values() if len(ch) >= 4 and (ch[-1].start() - ch[0].start()) / (len(ch) - 1) <= WINDOW]
    return max(good, key=len, default=[])


def _numbered_entries(segment: str) -> list[str]:
    """The entries of the longest chain of entry numbers 1, 2, 3 ..., or [] below 4 entries.

    Numbers at line starts are tried first, so a number inside an entry that happens to
    continue the count ("Accessed 3 May") does not take the place of the real mark.
    """
    marks = list(_ENTRY_MARK.finditer(segment))
    at_line_start = [m for m in marks if m.start() == 0 or segment[m.start() - 1] in "\n\f"]
    best = _chain_marks(at_line_start) or _chain_marks(marks)
    entries = []
    for i, m in enumerate(best):
        end = best[i + 1].start() if i + 1 < len(best) else len(segment)
        entries.append(segment[m.end() : end])
    return entries


def _has_entries(text: str, a: int, b: int) -> bool:
    """Whether ``text[a:b]`` holds entries as densely as a list: an entry start ("Surname,
    ", "First Last, ") at a line start, or an entry number, for every 400 characters."""
    line_starts = sum(
        1
        for m in re.finditer(r"(?:^|(?<=[\n\f]))[ \t]*(?=\S)", text[a:b], re.M)
        if _ENTRY_START.match(text, a + m.end())
    )
    marks = sum(1 for _ in _ENTRY_MARK.finditer(text, a, b))
    return max(line_starts, marks) * 400 >= b - a


def _entry_number_range(segment: str) -> tuple[int, int] | None:
    """First and last number of the segment's longest entry-number chain."""
    marks = list(_ENTRY_MARK.finditer(segment))
    at_line_start = [m for m in marks if m.start() == 0 or segment[m.start() - 1] in "\n\f"]
    best = _chain_marks(at_line_start) or _chain_marks(marks)
    if not best:
        return None
    first, last, at = int(best[0].group(1) or best[0].group(2)), int(best[-1].group(1) or best[-1].group(2)), best[-1]
    for m in marks:  # entries run together after the last line-start mark
        if (
            m.start() > at.start()
            and int(m.group(1) or m.group(2)) == last + 1
            and m.start() - at.start() <= 2 * WINDOW
        ):
            last, at = last + 1, m
    return first, last


def _is_notes(text: str, a: int, b: int) -> bool:
    """Whether ``text[a:b]`` is an endnote section rather than a reference list."""
    lo, hi = max(0, a - WINDOW), min(b, a + STEP)
    notes_heads = _headings(_NOTES_HEADING, text, lo, hi)
    if notes_heads:
        # A notes heading counts unless a list heading follows it before the segment.
        after = notes_heads[-1] + 1
        if not _headings(_LIST_HEADING, text, after, hi) and not _headings(_MIXED_HEADING, text, after, hi):
            return True
    entries = [e for e in _numbered_entries(text[a:b]) if len(e.strip()) >= 3]
    if len(entries) < 4:
        return False
    n = len(entries)
    no_year = sum(not _ANY_YEAR.search(e) for e in entries)
    formula = sum(bool(_NOTE_FORMULA.match(e)) for e in entries)
    opening = sum(bool(_NOTE_OPENING.match(e)) for e in entries)
    return no_year / n >= NOTES_MIN_NO_YEAR or formula / n >= NOTES_MIN_FORMULA or opening / n >= NOTES_MIN_NOTE_OPENING


def _segments(text: str, a: int, b: int) -> list[tuple[int, int]]:
    """Cut ``[a, b)`` at the list and notes headings inside it."""
    cuts = sorted(
        set(_headings(_LIST_HEADING, text, a + 1, b))
        | set(_headings(_NOTES_HEADING, text, a + 1, b))
        | set(_headings(_MIXED_HEADING, text, a + 1, b))
    )
    bounds = [a, *cuts, b]
    return [(x, y) for x, y in zip(bounds, bounds[1:]) if y > x]


def _after_break(text: str, pos: int) -> bool:
    """Whether the line at ``pos`` follows a blank line or a page break, or starts the text."""
    before = text[max(0, pos - 200) : pos].rstrip(" \t*#_")
    return pos == 0 or not before or before.endswith("\f") or bool(re.search(r"\n[ \t]*\r?\n$", before))


def _stands_as_heading(text: str, pos: int) -> bool:
    """Whether the heading line at ``pos`` stands apart: after a blank line or a page break,
    or capitalised after a line that ends a sentence or an entry."""
    if _after_break(text, pos):
        return True
    before = text[max(0, pos - 200) : pos].rstrip(" \t*#_")
    first = re.match(r"[\s#*_]*(\w)", text[pos : pos + 40])
    return bool(first and first.group(1).isupper() and re.search(r"[.)\]][ \t]*\r?\n$", before))


#: A stretch is running text, however many citations it holds, when at least this share of
#: its words are ones that titles and author lists rarely use ("is", "that", "we", "not").
PROSE_MIN = 0.06
_PROSE_WORD = re.compile(
    r"\b(?:is|are|was|were|that|this|not|we|it|which|but|they|would|can|could|has|have|there|because|if)\b"
)
_WORD = re.compile(r"\b\w+\b")


def _reads_as_prose(text: str, a: int, b: int) -> bool:
    """Whether ``text[a:b]`` is citation-dense body text rather than a list."""
    words = sum(1 for _ in _WORD.finditer(text, a, b))
    return words > 0 and sum(1 for _ in _PROSE_WORD.finditer(text, a, b)) >= PROSE_MIN * words


def find_reference_spans(text: str, section_marks: list[tuple[int, str | None]] | None = None) -> list[tuple[int, int]]:
    """The ``[start, end)`` ranges of ``text`` that are reference lists, sorted and disjoint.

    Endnote sections and stretches shorter than :data:`MIN_SPAN` are not included.
    ``section_marks`` is ``semantic_search._section_offsets(text)``, when the caller has it.
    """
    if not text or len(text) < MIN_SPAN:
        return []
    counts = _Counts(text)
    candidates = _candidate_stretches(counts)
    if not candidates:
        return []
    if section_marks is None:
        from .semantic_search import _section_offsets

        section_marks = _section_offsets(text)
    # A recognised section heading other than "References" (Appendix, a new chapter) ends
    # a list.
    # The section parser also labels a lone word inside a list ("introduction" in an entry
    # split one word per line), so the heading must stand apart from the lines before it.
    stops = sorted(
        pos
        for pos, label in section_marks
        if label not in (None, "References")
        and _stands_as_heading(text, pos)
        and (_after_break(text, pos) or not _entry_starts(text, _line_end(text, pos), max(0, pos - WINDOW)))
    )
    spans: list[tuple[int, int]] = []
    floor = 0
    notes_end = -1  # end of the last stretch found to be notes
    notes_last = 0  # the last note number in it
    for a, raw_b in candidates:
        a = max(_snap_start(text, a, counts, floor), floor)
        b = _snap_end(text, a, raw_b)
        floor = max(floor, b, raw_b)
        # Notes or list is decided on the whole stretch, before its end is refined: the
        # last note ("Ibid.") may be what shows it is notes.
        for x, y in _segments(text, a, max(b, raw_b)):
            i = bisect.bisect_right(stops, x)
            y_cut = min(y, b, stops[i] if i < len(stops) else y)
            # The size test is on the stretch before its end is refined, so a list just
            # over MIN_SPAN is not lost to an end moved back by a line or two. Trimmed by more
            # than a block, it must show entries as densely as a list: else the trimmed
            # text, not a list, made the stretch long enough.
            # A notes section can break into several dense stretches; one that starts
            # soon after a notes stretch and goes on with its numbering (its first entry
            # follows the last note, up to ten notes missed between), with no list heading
            # between, is notes too.
            carried = (
                0 <= notes_end
                and (notes_last > 0 or (_entry_number_range(text[x:y]) or (0, 0))[0] > 1)
                and x - notes_end <= 2 * WINDOW
                and notes_last < (_entry_number_range(text[x:y]) or (0, 0))[0] <= notes_last + 10
                and not _headings(_LIST_HEADING, text, notes_end, x + STEP)
                and not _headings(_MIXED_HEADING, text, notes_end, x + STEP)
            )
            notes = carried or _is_notes(text, x, y)
            # A short piece is too little to start a notes run on, but goes on with one.
            if notes and (carried or y - x >= MIN_SPAN):
                notes_end = y
                notes_last = (_entry_number_range(text[x:y]) or (0, notes_last))[1]
            if (
                y - x >= MIN_SPAN
                and (y_cut - x >= MIN_SPAN - STEP or (y_cut - x >= MIN_SPAN // 2 and _has_entries(text, x, y_cut)))
                and not notes
                and not _reads_as_prose(text, x, y_cut)
            ):
                if spans and spans[-1][1] == x:
                    spans[-1] = (spans[-1][0], y_cut)
                else:
                    spans.append((x, y_cut))
    return spans


def kept_chars(text: str, spans: list[tuple[int, int]]) -> int:
    """Non-space characters of ``text`` outside ``spans``."""
    total, at = 0, 0
    for a, b in [*spans, (len(text), len(text))]:
        total += len(text[at:a].strip())
        at = b
    return total


def split_into_passages_excluding(
    text: str,
    spans: list[tuple[int, int]],
    chunk_size: int,
    overlap: int,
    max_chunks: int,
) -> list[tuple[str, int, int]]:
    """Split the parts of ``text`` outside ``spans`` into passages, with offsets into ``text``.

    Each part between spans is split by ``split_into_passages`` on its own, so no passage
    crosses a span. ``max_chunks`` caps the total.
    """
    from .semantic_search import split_into_passages

    passages: list[tuple[str, int, int]] = []
    bounds = [0]
    for a, b in spans:
        bounds.extend((a, b))
    bounds.append(len(text))
    for start, end in zip(bounds[::2], bounds[1::2]):
        if len(passages) >= max_chunks:
            break
        region = text[start:end]
        if not region.strip():
            continue
        base = start + (len(region) - len(region.lstrip()))
        for chunk, c0, c1 in split_into_passages(region, chunk_size, overlap, max_chunks - len(passages)):
            passages.append((chunk, base + c0, base + c1))
    return passages
