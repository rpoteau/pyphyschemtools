#!/usr/bin/env python3
"""
add_labels_styles — Insert or update a coloured, bold label + icon at the start of
styled <div> blocks in a Jupyter notebook, so the label stays visible AND
coloured even where the CSS is not loaded (e.g. Google Colab).

For each <div ...> whose class is in LABELS:
  - if a label with the same TEXT is already there but styled differently
    (old markdown **, other colour...), it is REPLACED by the current version;
  - if no label is present, the current label is inserted after the opening tag;
  - if the exact current label is already there, nothing changes.
A blank line always separates the opening <div> from the label.
Other attributes (style=, id=...) and multiple classes are handled.
  - a former label listed in LEGACY (e.g. after a label was renamed) is also
    REPLACED by the current version, instead of being left in place;

Also numbers section headings (## to ######) with an A., A.1., A.1.1.,
A.1.1.a., A.1.1.a.i. scheme (uppercase letter, numeric, numeric, lowercase
letter, lowercase roman), followed by the title: "#### B.5.2. Implementation".
No brackets, which would be confused with concentrations ([B]). An existing
number at the start of a heading, in this format or in the former bracketed
one ([B.5.2]), is replaced, not duplicated, so the script is safe to re-run
after sections are reordered, added or removed.

<div class="ex"> and <div class="exE"> blocks (exercises) share a single
counter numbered A.1, A.2... reset to 1 at each new top-level (##)
section. Their label is computed, not fixed, and is inserted/replaced the
same way as the other labels.

The CONTENT of each labelled box (everything between the label and </div>) is
then framed, for the same reason. Label and content form a single table, so
that no gap can appear between them: the label on a first row, then a thin
coloured band on the left and a pale background on the right, in the colours
of the label (see FRAMES). Colab keeps the bgcolor of table cells, not the CSS, so the box
stays identifiable there. An existing frame is recognised and replaced, never
nested, so re-running the script changes nothing; changing a colour in FRAMES
and re-running updates every box. A box may contain other <div> (a centred
image with its caption...): its end is found by counting them.

At the end of the run, every <div class="..."> whose class is covered by no
label rule (rqT, introT, a typo...) is reported with its occurrence count and,
when it has one, its title= attribute. Those boxes stay silent wherever the
CSS is not loaded, so the warning is there to make sure none is forgotten.

By default the notebook is updated IN PLACE, after a timestamped backup
(name_YYYYMMDD_HHMMSS.bak) is written next to it. If an output path is given,
the result is written there instead — the backup of the original is still kept.
"""
import json, re, sys, shutil
from collections import Counter
from datetime import datetime

LABELS = {
    "hintE": '<table width="100%" cellpadding="6"><tr><td bgcolor="#ededb6"><span style="color:#8B4513">💡 <b>Hint</b></span></td></tr></table>',
    "hint": '<table width="100%" cellpadding="6"><tr><td bgcolor="#ededb6"><span style="color:#8B4513">💡 <b>Indice(s)</b></span></td></tr></table>',
    "rqE": '<table width="100%" cellpadding="6"><tr><td bgcolor="#fde9e9"><span style="color:#B71C1C">⚠️ <b>Pay Attention</b></span></td></tr></table>',
    "rq": '<table width="100%" cellpadding="6"><tr><td bgcolor="#fde9e9"><span style="color:#B71C1C">⚠️ <b>Remarque</b></span></td></tr></table>',
    "appE": '<table width="100%" cellpadding="6"><tr><td bgcolor="#d8edf4"><span style="color:#0D47A1">🚀 <b>Application</b></span></td></tr></table>',
    "app": '<table width="100%" cellpadding="6"><tr><td bgcolor="#d8edf4"><span style="color:#0D47A1">🚀 <b>Application</b></span></td></tr></table>',
    "solE": '<table width="100%" cellpadding="6"><tr><td bgcolor="#ddf4db"><span style="color:#1B5E20">🔑 <b>Answer</b></span></td></tr></table>',
    "sol": '<table width="100%" cellpadding="6"><tr><td bgcolor="#ddf4db"><span style="color:#1B5E20">🔑 <b>Réponse</b></span></td></tr></table>',
    "intro": '<table width="100%" cellpadding="6"><tr><td bgcolor="#e6e6e6"><span style="color:#000000">📖 <b>En bref</b></span></td></tr></table>',
    "introE": '<table width="100%" cellpadding="6"><tr><td bgcolor="#e6e6e6"><span style="color:#000000">📖 <b>In a nutshell</b></span></td></tr></table>',
}

# Exercise classes: numbered, so the label is a template, built at runtime.
EX_TEMPLATES = {
    "exE": '<table width="100%" cellpadding="6"><tr><td bgcolor="#d8edf4"><span style="color:#0D47A1">📝 <b>Exercise {num}</b></span></td></tr></table>',
    "ex":  '<table width="100%" cellpadding="6"><tr><td bgcolor="#d8edf4"><span style="color:#0D47A1">📝 <b>Exercice {num}</b></span></td></tr></table>',
}
# Frame of the box content: (band on the left, background), per class.
# Same hue as the label, a stronger band and a paler background.
FRAMES = {
    "hintE":  ("#d4c34a", "#fbfbea"),
    "hint":   ("#d4c34a", "#fbfbea"),
    "rqE":    ("#e57373", "#fff5f5"),
    "rq":     ("#e57373", "#fff5f5"),
    "appE":   ("#5fa8d3", "#f1f8fc"),
    "app":    ("#5fa8d3", "#f1f8fc"),
    "exE":    ("#5fa8d3", "#f1f8fc"),
    "ex":     ("#5fa8d3", "#f1f8fc"),
    "solE":   ("#66bb6a", "#f3fbf2"),
    "sol":    ("#66bb6a", "#f3fbf2"),
    "introE": ("#9e9e9e", "#f7f7f7"),
    "intro":  ("#9e9e9e", "#f7f7f7"),
    # frame only, no label (references, side notes...): a slightly lighter grey
    "empty":  ("#bdbdbd", "#fafafa"),
}
# The label and the framed content form ONE table, so that no gap can appear
# between them, whatever the CSS (or its absence):
#   row 1: the label, over the two columns
#   row 2: the band (narrow cell) | the content (pale background)
# <colgroup> fixes the column widths: JupyterLab lays tables out with
# table-layout: fixed, where widths come from the FIRST row; that row spans the
# two columns, so without <colgroup> they would be split half and half.
BOX_TOP = ('<table width="100%" cellpadding="8" cellspacing="0">'
           '<colgroup><col width="6"><col></colgroup>'
           '<tr><td colspan="2" bgcolor="{head}">{label}</td></tr>')
BOX_MID = '<tr><td bgcolor="{band}" width="6">&nbsp;</td><td bgcolor="{bg}">'
BOX_END = '</td></tr></table>'
# a stand-alone label table: <table ...><tr><td bgcolor="X">LABEL</td></tr></table>
LABEL_TD_RE = re.compile(
    r'^\s*<table\b[^>]*>\s*<tr>\s*<td\b[^>]*?\bbgcolor\s*=\s*"([^"]*)"[^>]*>(.*?)</td>'
    r'\s*</tr>\s*</table>[ \t]*\n?', re.S)
# a framed box (current format): label row + band/content row, one table
FRAMED_RE = re.compile(
    r'^\s*<table\b[^>]*>\s*(?:<colgroup>.*?</colgroup>\s*)?<tr>\s*<td\b[^>]*\bcolspan\s*=\s*"2"[^>]*?\bbgcolor\s*=\s*"([^"]*)"[^>]*>'
    r'(.*?)</td>\s*</tr>\s*<tr>\s*<td\b[^>]*\bwidth\s*=\s*"6"[^>]*>\s*&nbsp;\s*</td>'
    r'\s*<td\b[^>]*>(.*)</td>\s*</tr>\s*</table>\s*$', re.S)
# a framed box (former format, v1): label table, then a separate band/content table
OLD_FRAME_OPEN_RE = re.compile(
    r'^\s*<table\b[^>]*>\s*(?:<colgroup>.*?</colgroup>\s*)?<tr>\s*<td\b[^>]*\bwidth\s*=\s*"6"[^>]*>\s*&nbsp;\s*</td>'
    r'\s*<td\b[^>]*>[ \t]*\n?')
OLD_FRAME_CLOSE_RE = re.compile(r'\n?[ \t]*</td>\s*</tr>\s*</table>\s*$')
LABEL_TABLE = '<table width="100%" cellpadding="6"><tr><td bgcolor="{head}">{label}</td></tr></table>'

# Former label texts, recognised and replaced by the current label, so that
# renaming a label does not leave the old one behind in already-labelled boxes.
LEGACY = {
    "intro":  ["📖 Introduction"],
    "introE": ["📖 Introduction"],
}
# Matches an existing exercise label (either language, any bracketed number),
# so it can be stripped before the fresh one is inserted.
EX_LABEL_RE = re.compile(
    r'^<table\b.*?(?:Exercice|Exercise)\b(?:\s*\[[^\]]*\])?.*?</table>[ \t]*\n?', re.S
)

# Every class the script knows how to label. Anything else found in a
# <div class="..."> is reported at the end of the run: such boxes stay silent
# where the CSS is not loaded, which is precisely what this script avoids.
KNOWN_CLASSES = set(LABELS) | set(EX_TEMPLATES) | {"empty"}

DIV_RE   = re.compile(r'<div\b[^>]*?\bclass\s*=\s*(["\'])([^"\']*)\1[^>]*>', re.I)
TITLE_RE = re.compile(r'\btitle\s*=\s*(["\'])([^"\']*)\1', re.I)

USAGE = "usage: add_labels_styles input.ipynb [output.ipynb]"

HELP = f"""{__doc__}
{USAGE}

Arguments:
  input.ipynb    notebook to label (updated in place by default)
  output.ipynb   optional: write result here instead of in place

Options:
  -h, --help     show this help message and exit

Labels currently inserted (edit the LABELS / EX_TEMPLATES dicts to change them):
""" + "\n".join(f'  <div class="{cls}">  ->  {re.sub(r"<[^>]+>", "", lab)}' for cls, lab in LABELS.items()) + """
  <div class="ex">/"exE">  ->  numbered, e.g. 📝 Exercice A.1

Frames of the box contents (edit FRAMES): band on the left, pale background.
  <div class="empty">  ->  frame only, no label (references, side notes...)

Section numbering (## to ######):
  ##      A. Title
  ###     A.1. Title
  ####    A.1.1. Title
  #####   A.1.1.a. Title
  ######  A.1.1.a.i. Title

Exercise numbering (<div class="ex"> / "exE">, shared counter):
  reset to 1 at each new ## section -> A.1, A.2...

Examples:
  add_labels_styles PPCL.ipynb                    # in place, with backup
  add_labels_styles PPCL.ipynb PPCL-labelled.ipynb
"""

def bare(s):
    """Strip HTML tags and markdown emphasis, collapse spaces -> comparable text."""
    return re.sub(r"\s+", " ", re.sub(r"[*_`]", "", re.sub(r"<[^>]+>", "", s))).strip()

def open_tag(cls):
    """Regex for an opening <div ...> whose class list contains cls."""
    return (r'<div\b[^>]*\bclass\s*=\s*["\'][^"\']*\b'
            + re.escape(cls) + r'\b[^"\']*["\'][^>]*>[ \t]*\n?')

def backup(path):
    """Copy path to name_YYYYMMDD_HHMMSS.bak next to it, return the backup name."""
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    root = path[:-6] if path.endswith(".ipynb") else path
    bak = f"{root}_{stamp}.bak"
    shutil.copy2(path, bak)
    return bak

# ---------------------------------------------------------------------------
# Section + exercise numbering (single ordered pass: exercise numbers depend
# on the top-level section counter, so headings and exercises must be
# processed together, in document order, cell by cell).
# ---------------------------------------------------------------------------

HEADING_RE  = re.compile(r'^(#{2,6})[ \t]+(.*)$', re.M)
# an existing section number: current format (B.5.2.) or former one ([B.5.2])
NUM_LABEL_RE = re.compile(r'^(?:\[[^\]\n]*\]|[A-Z]{1,2}(?:\.[0-9a-z]+)*\.)[ \t]+')

def to_letter(n, upper=True):
    """1 -> A, 26 -> Z, 27 -> AA... (spreadsheet-style). Lowercase if upper=False."""
    s = ""
    while n > 0:
        n, r = divmod(n - 1, 26)
        s = chr(65 + r) + s
    return s if upper else s.lower()

def to_roman(n):
    """Lowercase roman numeral, n <= ~50 (plenty for subsection counts)."""
    vals = [(10, "x"), (9, "ix"), (5, "v"), (4, "iv"), (1, "i")]
    s = ""
    for v, sym in vals:
        while n >= v:
            s += sym
            n -= v
    return s

def number_sections_and_exercises(nb):
    """Walks all markdown cells in order. Numbers ## to ###### headings, and
    numbers <div class="ex"/"exE"> labels against the current top-level (##)
    section letter, resetting the exercise counter at each new one."""
    sec_counters = [0, 0, 0, 0, 0]   # ## ### #### ##### ######
    top_letter = "0"
    ex_counter = 0
    n_sections = n_exercises = 0

    # opening <div> for an exercise class, plus any existing label
    # (old or new format) immediately following it — matched as ONE block,
    # so it can be replaced without touching the rest of the content.
    ex_full_tags = {
        cls: (r'(' + open_tag(cls) + r')'
              + r'(?:\s*<table\b.*?(?:Exercice|Exercise)\b(?:\s*\[[^\]]*\])?.*?</table>[ \t]*\n?)?')
        for cls in EX_TEMPLATES
    }

    for c in nb["cells"]:
        if c["cell_type"] != "markdown":
            continue
        src = "".join(c["source"])

        def heading_repl(m):
            nonlocal n_sections, top_letter, ex_counter
            hashes, text = m.group(1), m.group(2)
            idx = len(hashes) - 2
            sec_counters[idx] += 1
            for j in range(idx + 1, 5):
                sec_counters[j] = 0
            parts = []
            for j in range(idx + 1):
                n = sec_counters[j]
                if j == 0:
                    parts.append(to_letter(n, upper=True))
                elif j in (1, 2):
                    parts.append(str(n))
                elif j == 3:
                    parts.append(to_letter(n, upper=False))
                else:
                    parts.append(to_roman(n))
            if idx == 0:
                top_letter = parts[0]
                ex_counter = 0
            label = ".".join(parts) + "."
            text = NUM_LABEL_RE.sub("", text)
            n_sections += 1
            return f"{hashes} {label} {text}"

        src = HEADING_RE.sub(heading_repl, src)

        for cls, pattern in ex_full_tags.items():
            def ex_repl(m):
                nonlocal ex_counter, n_exercises
                ex_counter += 1
                n_exercises += 1
                num = f"{top_letter}.{ex_counter}"
                label = EX_TEMPLATES[cls].format(num=num)
                opening = m.group(1).rstrip("\n")
                return opening + "\n\n" + label + "\n"
            src = re.sub(pattern, ex_repl, src, flags=re.S)

        c["source"] = src.splitlines(keepends=True)

    return n_sections, n_exercises

# ---------------------------------------------------------------------------

DIV_TOKEN_RE = re.compile(r'<div\b|</div\s*>', re.I)

def _matching_close(src, start):
    """Position of the </div> that closes the <div> opened just before start,
    counting the <div> nested inside (a centred image with its caption...).
    -1 if the box is not closed."""
    depth = 1
    for t in DIV_TOKEN_RE.finditer(src, start):
        depth += 1 if t.group(0)[1] != "/" else -1
        if depth == 0:
            return t.start()
    return -1

def _boxes(src):
    """Yields (start, end, cls, cls) for each labelled box of a markdown source:
    src[start:end] is the inside of the box, between <div ...> and its own
    </div>; nested <div> are allowed and stay inside the box."""
    pos = 0
    for m in DIV_RE.finditer(src):
        if m.start() < pos:              # nested inside a box already yielded
            continue
        cls = next((k for k in m.group(2).split() if k in FRAMES), None)
        if cls is None:
            continue
        close = _matching_close(src, m.end())
        if close == -1:
            continue
        pos = close
        yield m.end(), close, cls, cls

def _rewrite(src, fn):
    """Applies fn(inner, cls) to the inside of every labelled box."""
    out, pos = [], 0
    for start, end, cls, _ in _boxes(src):
        if cls is None:
            continue
        out.append(src[pos:start] + fn(src[start:end], cls))
        pos = end
    out.append(src[pos:])
    return "".join(out)

def unframe(inner, cls):
    """Framed box -> plain box (stand-alone label, then the content), so that the
    label rules see the label exactly as they wrote it."""
    m = FRAMED_RE.match(inner)
    if m:
        label = LABEL_TABLE.format(head=m.group(1), label=m.group(2).strip())
        return "\n\n" + label + "\n\n" + m.group(3).strip("\n") + "\n\n"
    if OLD_FRAME_OPEN_RE.match(inner):      # framed box without label ("empty")
        body = OLD_FRAME_CLOSE_RE.sub("", OLD_FRAME_OPEN_RE.sub("", inner, count=1))
        return "\n\n" + body.strip("\n") + "\n\n"
    lab = LABEL_TD_RE.match(inner)
    if lab:
        body = inner[lab.end():]
        if OLD_FRAME_OPEN_RE.match(body):
            body = OLD_FRAME_CLOSE_RE.sub("", OLD_FRAME_OPEN_RE.sub("", body, count=1))
            return "\n\n" + lab.group(0).strip() + "\n\n" + body.strip("\n") + "\n\n"
    return inner

def frame(inner, cls):
    """Plain box -> one table: label row, then band | content."""
    band, bg = FRAMES[cls]
    lab = LABEL_TD_RE.match(inner)
    if lab:
        top = BOX_TOP.format(head=lab.group(1), label=lab.group(2).strip())
        body = inner[lab.end():]
    else:                                   # no label: frame only
        top = ('<table width="100%" cellpadding="8" cellspacing="0">'
               '<colgroup><col width="6"><col></colgroup>')
        body = inner
    return ("\n\n" + top + "\n" + BOX_MID.format(band=band, bg=bg) + "\n\n"
            + body.strip("\n") + "\n\n" + BOX_END + "\n\n")

def unframe_boxes(nb):
    """First pass: removes the frames, whatever their format."""
    for c in nb["cells"]:
        if c["cell_type"] == "markdown":
            c["source"] = _rewrite("".join(c["source"]), unframe).splitlines(keepends=True)

def frame_boxes(nb):
    """Last pass: frames every labelled box. Returns (n_boxes, skipped), both
    Counters by class."""
    n_boxes, skipped = Counter(), Counter()
    for c in nb["cells"]:
        if c["cell_type"] != "markdown":
            continue
        src = "".join(c["source"])
        for _, _, cls, raw_cls in _boxes(src):
            if cls is None:
                skipped[raw_cls] += 1
            else:
                n_boxes[cls] += 1
        c["source"] = _rewrite(src, frame).splitlines(keepends=True)
    return n_boxes, skipped

# ---------------------------------------------------------------------------

def report_unknown_classes(nb):
    """Count the <div> classes no label rule covers, and collect their title=
    attribute when they have one (rqT, introT... carry their heading there, and
    Colab renders it no more than it renders the CSS). Returns (counter, titles)."""
    unknown = Counter()
    titles  = {}
    for c in nb["cells"]:
        if c["cell_type"] != "markdown":
            continue
        for m in DIV_RE.finditer("".join(c["source"])):
            tag = m.group(0)
            for cls in m.group(2).split():
                if cls in KNOWN_CLASSES:
                    continue
                unknown[cls] += 1
                t = TITLE_RE.search(tag)
                if t:
                    titles.setdefault(cls, []).append(t.group(2))
    return unknown, titles

# ---------------------------------------------------------------------------

def process(nbpath, outpath):
    bak = backup(nbpath)
    print(f"backup saved:   {bak}")
    print(f"output written: {outpath}")

    nb = json.load(open(nbpath))
    before = json.dumps(nb["cells"], ensure_ascii=False)
    unframe_boxes(nb)        # back to plain boxes: the label rules work on those
    inserted = {cls: 0 for cls in LABELS}
    updated  = {cls: 0 for cls in LABELS}

    for c in nb["cells"]:
        if c["cell_type"] != "markdown":
            continue
        src = "".join(c["source"])
        for cls, label in LABELS.items():
            want = bare(label)
            tag = open_tag(cls)

            olds = {want} | set(LEGACY.get(cls, []))

            def update_sub(m):
                if bare(m.group(2)) in olds and m.group(2) != label:
                    updated[cls] += 1
                    opening = m.group(1).rstrip("\n")
                    return opening + "\n\n" + label
                return m.group(0)
            src = re.sub(r'(' + tag + r')\s*([^\n]+)', update_sub, src)

            def insert_sub(m):
                start = m.end()
                close = src.find("</div>", start)
                block = src[start:close] if close != -1 else src[start:]
                first = next((l for l in block.split("\n") if l.strip()), "")
                if bare(first) == want:
                    return m.group(0)
                inserted[cls] += 1
                opening = m.group(0).rstrip("\n")
                return opening + "\n\n" + label + "\n"
            src = re.sub(tag, insert_sub, src)

        c["source"] = src.splitlines(keepends=True)

    n_sections, n_exercises = number_sections_and_exercises(nb)
    n_framed, frame_skipped = frame_boxes(nb)
    changed = json.dumps(nb["cells"], ensure_ascii=False) != before

    json.dump(nb, open(outpath, "w"), ensure_ascii=False, indent=1)

    ti, tu = sum(inserted.values()), sum(updated.values())
    print()
    print(f"labels inserted: {ti}, updated: {tu}")
    for cls in LABELS:
        txt = re.sub(r"<[^>]+>", "", LABELS[cls]).strip()
        print(f"  {cls:6s} ({txt}): +{inserted[cls]} inserted, {updated[cls]} updated")
    print(f"\nsection headings numbered: {n_sections}")
    print(f"exercises numbered: {n_exercises}")
    print(f"boxes framed: {sum(n_framed.values())}"
          + ("" if changed else "   (notebook unchanged)"))
    for cls in FRAMES:
        if n_framed[cls]:
            kind = "frame only, no label" if cls not in LABELS and cls not in EX_TEMPLATES else "label + frame"
            print(f"  {cls:6s} ({kind}): {n_framed[cls]}")
    for cls, n in frame_skipped.items():
        print(f"  ⚠️  {cls}: {n} box(es) left unframed (they contain another <div>)")

    unknown, titles = report_unknown_classes(nb)
    if unknown:
        print("\n⚠️  div classes with no label rule (these boxes stay silent on Colab):")
        for cls, n in unknown.most_common():
            seen = list(dict.fromkeys(titles.get(cls, [])))   # unique, order kept
            extra = ""
            if seen:
                extra = "   title= " + ", ".join(f'"{t}"' for t in seen[:3])
                if len(seen) > 3:
                    extra += f", ... ({len(seen)} distinct)"
            print(f"  {cls:10s} x{n}{extra}")
    else:
        print("\nno unlabelled div class")

def main(argv=None):
    """Entry point of the add_labels_styles command (see pyproject.toml)."""
    args = sys.argv[1:] if argv is None else argv
    if any(a in ("-h", "--help") for a in args):
        print(HELP)
        return 0
    if len(args) not in (1, 2):
        sys.exit(USAGE)
    inp = args[0]
    out = args[1] if len(args) == 2 else inp
    process(inp, out)
    return 0

if __name__ == "__main__":
    sys.exit(main())
