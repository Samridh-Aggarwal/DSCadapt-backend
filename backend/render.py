"""Two documents: a transcript of a session, and a briefing derived from one.

The transcript is mechanical — turns in, turns out. The briefing is not: a
model consolidates the session into four sections, then a second pass audits
that draft against the session and deletes anything the session does not
support. The audit only ever removes; it is not allowed to add or rephrase.

The parts that must not be invented are built in Python and never by a model.
The list of questions comes from the message objects. So does the list of
sources. A briefing that fabricated either would be worse than no briefing,
and the only way to be sure it cannot is not to ask.
"""

import hashlib
import html as html_
import re
import tempfile
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, select_autoescape
from markupsafe import Markup, escape

import ecdc
import labels
import logos
import ontology
import prompts
import translate

TEMPLATE_DIR = Path(__file__).parent / "templates"

# Printed in the closing band of every document. Need to change it here and both
# documents change; there is nowhere else it is written down (except on frontend, where I added it as a placeholder at the bottom of the landing page).
CONTACT_EMAIL = "[CONTACT EMAIL]"
SUBSTANTIVE_ROUTES = ("domain", "both", "web")
MIN_TURNS_FOR_BRIEFING = 2

# The model writes the briefing as named blocks rather than JSON. A schema
# would have to be filled before the sentence is thought through, and the
# measured cost of that lands on exactly this kind of writing. Headings cost
# nothing and this pattern is already proven by the parser it replaces.
BRIEFING_BLOCK = re.compile(
    r"(?im)^[ \t]*#{0,4}[ \t]*(TITLE|AIM|LOCATION|KEY[ \t]+MESSAGES|"
    r"PATHWAY|EXAMPLE|LOCAL)[ \t]*:?[ \t]*([^\n]*)\n")
EXAMPLE_SOURCE = re.compile(r"(?im)^[ \t]*(?:source|refs?)[ \t]*:[ \t]*(.+)$")
NOT_STATED = "Not stated in the session"
NOT_DISCUSSED = "The session did not discuss this pathway."

SOURCE_GROUPS = [("evidence", "Evidence base and IDAlert publications"),
                 ("ecdc", "Surveillance data (ECDC)"),
                 ("web", "Web sources")]


@dataclass
class Prose:
    """Everything on the briefing that a model wrote.

    Keyed by pathway rather than gathered into one co-benefits blob, because
    the page sets each pathway's paragraph under its own row, and because a
    paragraph tied to a named mechanism is a far tighter thing to audit than
    a section tied to a heading.
    """
    title: str = ""
    aim: str = ""
    location: str = ""
    key_messages: list = field(default_factory=list)
    pathways: dict = field(default_factory=dict)
    examples: list = field(default_factory=list)
    local: list = field(default_factory=list)

    def empty(self):
        return not any((self.title, self.key_messages, self.pathways,
                        self.examples, self.local))

    def as_text(self):
        """Back to the block format, for the audit to read and the log to keep."""
        out = [f"### TITLE\n{self.title}", f"### AIM\n{self.aim}",
               f"### LOCATION\n{self.location}"]
        if self.key_messages:
            out.append("### KEY MESSAGES\n" + "\n".join(
                f"- {m['lead']} {m['text']}".strip() for m in self.key_messages))
        for name, body in self.pathways.items():
            out.append(f"### PATHWAY: {name}\n{body}")
        for example in self.examples:
            body = example["summary"]
            if example.get("refs"):
                body += f"\nSource: {example['refs']}"
            out.append(f"### EXAMPLE: {example['place']}\n{body}")
        for row in self.local:
            out.append(f"### LOCAL: {row['topic']}\n{row['text']}")
        return "\n\n".join(out)

    def translated(self, render_in):
        """A copy with every sentence the model wrote put through render_in.

        The headings, the pathway names and the disease names are not here:
        they are fixed vocabulary and are translated once, in labels.py and
        the ontology, rather than paid for on every download.
        """
        return Prose(
            title=render_in(self.title), aim=render_in(self.aim),
            location=render_in(self.location),
            key_messages=[{"lead": render_in(m["lead"]), "text": render_in(m["text"])}
                          for m in self.key_messages],
            pathways={name: render_in(body) for name, body in self.pathways.items()},
            examples=[{"place": e["place"], "summary": render_in(e["summary"]),
                       "refs": e.get("refs", "")} for e in self.examples],
            local=[{"topic": r["topic"], "text": render_in(r["text"])}
                   for r in self.local])


# --- escaping ----------------------------------------------------------------

def as_line(content):
    return html_.escape(re.sub(r"<[^>]+>", "", content)).strip().replace("\n", "<br>")


def as_paragraphs(content):
    content = re.sub(r"(?i)</p>\s*<p[^>]*>", "\n\n", content)
    content = re.sub(r"(?i)<br\s*/?>", "\n", content)
    content = re.sub(r"(?i)</?p[^>]*>", "\n\n", content)
    content = html_.escape(re.sub(r"<[^>]+>", "", content))
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", content) if p.strip()]
    return "".join(f"<p>{p}</p>" for p in
                   (p.replace("\n", "<br>") for p in paragraphs))


# --- deterministic sections --------------------------------------------------

def meta_line(country, audience, language):
    fields = [f"Generated {datetime.now().strftime('%d %B %Y')}", f"Country: {country}",
              f"Mode: {audience}", f"Language: {language}"]
    return '<span class="sep">|</span>'.join(
        f"<span>{html_.escape(f)}</span>" for f in fields)


def questions_html(messages):
    asked = [as_line(m.get("content", "")) for m in messages
             if m.get("role") == "user" and m.get("content", "").strip()]
    if not asked:
        return "<p>No questions recorded.</p>"
    return "<ul class='q-list'>" + "".join(f"<li>{q}</li>" for q in asked) + "</ul>"


def sources_html(messages):
    """Built from the message objects, so it cannot contain a source that was
    never retrieved."""
    seen, groups = set(), {kind: [] for kind, _ in SOURCE_GROUPS}
    for message in messages:
        for source in message.get("sources") or []:
            key = (source.get("title", ""), source.get("origin", ""))
            if key in seen:
                continue
            seen.add(key)
            groups.setdefault(source.get("type", "evidence"), []).append(source)

    out = []
    for kind, label in SOURCE_GROUPS:
        if not groups.get(kind):
            continue
        out.append(f"<div class='src-group'><div class='src-label'>{label}</div>")
        for source in groups[kind]:
            out.append(f"<div class='src-item'>{html_.escape(source.get('title',''))}"
                       f"<span class='src-origin'> — "
                       f"{html_.escape(source.get('origin',''))}</span></div>")
        out.append("</div>")
    return "".join(out) or "<p>No sources were retrieved during this session.</p>"


def turns_html(history):
    blocks, i, n = [], 0, len(history)
    while i < n:
        role = history[i].get("role", "")
        content = history[i].get("content", "")
        if role == "user":
            question, answer = as_line(content), ""
            if i + 1 < n and history[i + 1].get("role") == "assistant":
                answer = as_paragraphs(history[i + 1].get("content", ""))
                i += 2
            else:
                i += 1
            block = ""
            if question:
                block += f'<div class="label q">Query</div><div class="q-text">{question}</div>'
            if answer:
                block += ('<div class="label a" style="margin-top:5mm">Response</div>'
                          f'<div class="a-text">{answer}</div>')
            if block:
                blocks.append(f'<div class="turn">{block}</div>')
        elif role == "assistant":
            answer = as_paragraphs(content)
            if answer:
                blocks.append('<div class="turn"><div class="label a">Response</div>'
                              f'<div class="a-text">{answer}</div></div>')
            i += 1
        else:
            i += 1
    return "".join(blocks)


def session_text(messages):
    lines = []
    for message in messages:
        content = re.sub(r"<[^>]+>", "", message.get("content", "")).strip()
        if not content:
            continue
        if message.get("role") == "user":
            lines.append("USER QUESTION: " + content)
        elif message.get("role") == "assistant":
            lines.append("TOOL RESPONSE: " + content)
    return "\n\n".join(lines)


# --- briefing synthesis ------------------------------------------------------

def parse_briefing(text):
    """The model's blocks into a Prose.

    Tolerant on purpose: the heading may carry any number of hashes, any
    capitalisation, a colon or none, and its value may sit on the heading line
    or the line below. An output with no headings at all becomes the title, so
    a run that ignored the format still leaves something on the page.
    """
    text = (text or "").replace("**", "")
    marks = list(BRIEFING_BLOCK.finditer(text))
    if not marks:
        return Prose(title=text.strip())

    out = Prose()
    for i, mark in enumerate(marks):
        kind = re.sub(r"\s+", " ", mark.group(1).upper())
        name = mark.group(2).strip()
        end = marks[i + 1].start() if i + 1 < len(marks) else len(text)
        body = text[mark.end():end].strip()
        if kind == "TITLE":
            out.title = body or name
        elif kind == "AIM":
            out.aim = body or name
        elif kind == "LOCATION":
            out.location = body or name
        elif kind == "KEY MESSAGES":
            for line in body.splitlines():
                line = re.sub(r"^\s*[-\u2022*]\s*", "", line).strip()
                if not line:
                    continue
                parts = re.split(r"(?<=\.)\s+", line, maxsplit=1)
                out.key_messages.append({"lead": parts[0].strip(),
                                         "text": parts[1].strip() if len(parts) > 1 else ""})
        elif kind == "PATHWAY" and name:
            out.pathways[name] = body
        elif kind == "EXAMPLE" and name:
            refs = ""
            found = EXAMPLE_SOURCE.search(body)
            if found:
                refs = found.group(1).strip()
                body = body[:found.start()].strip()
            out.examples.append({"place": name, "summary": body, "refs": refs})
        elif kind == "LOCAL" and name:
            out.local.append({"topic": name, "text": body})
    return out if not out.empty() else Prose(title=text.strip())


@dataclass
class BriefingResult:
    prose: Prose = field(default_factory=Prose)
    draft: Prose = field(default_factory=Prose)
    audited: bool = False
    turns: int = 0


class Briefing:
    """Write, then audit. The audit is the point."""

    def __init__(self, chat, model="mistral-medium-latest"):
        self.chat = chat
        self.model = model

    def synthesise(self, session, items):
        """One call for the whole briefing.

        The pathways are handed over rather than asked for: the retrieval and
        the ontology already settled which ones belong, so the model cannot
        invent one or quietly drop one, and each paragraph it writes is tied
        to a row that already exists on the page. They are written together in
        one call so the paragraphs can differ from each other.
        """
        listing = "\n\n".join(
            item["name"]
            + f"\n    a {item['type']} of this measure"
            + (f"; the session named these diseases for it: "
               f"{', '.join(item['diseases'])}" if item["diseases"] else "")
            for item in items) or "(none)"
        completion = self.chat(
            model=self.model,
            messages=[{"role": "system", "content": prompts.BRIEFING_SYNTHESIS},
                      {"role": "user",
                       "content": f"SESSION:\n\n{session}\n\n---\n\n"
                                  f"PATHWAYS RETRIEVED. Write one PATHWAY block "
                                  f"for each, in this order, heading it with the "
                                  f"name exactly as it appears on its own line "
                                  f"here:\n\n{listing}"}],
            temperature=0.2, max_tokens=3000)
        return parse_briefing(completion.text)

    def audit(self, prose, session):
        """Second pass. Removes what the session does not support, nothing else.

        The draft is handed over as a document to check against the session,
        not as the model's own last turn. A model catches far more in content
        it reads as someone else's, and that framing is the whole reason this
        pass earns its cost.

        Returns the draft unchanged if it fails: an unaudited briefing is worse
        than an audited one, and no briefing at all is worse than both.
        """
        try:
            completion = self.chat(
                model=self.model,
                messages=[{"role": "system", "content": prompts.BRIEFING_AUDIT},
                          {"role": "user",
                           "content": f"SESSION:\n\n{session}\n\n---\n\nDRAFT BRIEFING:"
                                      f"\n\n{prose.as_text()}"}],
                temperature=0.1, max_tokens=3000)
        except Exception as err:
            print(f"[BRIEFING] audit failed, keeping the unaudited draft: {err}")
            return prose, False
        audited = parse_briefing(completion.text)
        return (audited, True) if not audited.empty() else (prose, False)

    def build(self, messages):
        substantive = [m for m in messages
                       if m.get("role") == "assistant" and m.get("route") in SUBSTANTIVE_ROUTES]
        if len(substantive) < MIN_TURNS_FOR_BRIEFING:
            return None

        session = session_text(messages)
        draft = self.synthesise(session, briefing_items(messages))
        prose, audited = self.audit(draft, session)
        return BriefingResult(prose=prose, draft=draft, audited=audited,
                              turns=len(substantive))


# --- PDF ---------------------------------------------------------------------

# Applied to the last page only. Giving up the bottom margin lets the band,
# which is ordinary content in the flow, reach the paper edge; in-flow content
# may not paint inside a margin, so the margin has to go rather than be
# painted into. The page number goes with it: there is nowhere left to put it,
# and every other page keeps its own. @page :nth() is the only way to reach
# the last page, CSS having no :last, and which page that is cannot be known
# until the document has been laid out once.
LAST_PAGE_OPEN = """<style>
@page :nth(%d) { margin-bottom: 0; @bottom-right { content: none; } }
</style></head>"""

# The push is a transparent border, not a margin. A margin at the top of a
# page fragment is discarded by the fragmentation rules, so on the runs where
# the band happens to start the last page a margin does nothing at all. A
# border survives, and background-clip keeps the navy off it.
BAND_DROP = """<style>
@page :nth(%d) { margin-bottom: 0; @bottom-right { content: none; } }
.band { border-top: %dpx solid transparent; background-clip: padding-box; }
</style></head>"""


def _boxes(box):
    """Every box in a rendered page, depth first."""
    for child in getattr(box, "children", []):
        yield child
        yield from _boxes(child)


def _slack(page):
    """How much unused height is left on this page, in CSS pixels.

    The page box knows where its usable area ends and the body box knows where
    the text actually stopped, so the difference is the gap under the content.
    Both are WeasyPrint internals rather than documented API, which is the
    reason weasyprint is pinned in requirements.txt; a version bump has to be
    checked against this.
    """
    box = page._page_box
    bodies = [b for b in _boxes(box) if getattr(b, "element_tag", None) == "body"]
    if not bodies:
        return 0
    body = bodies[0]
    return (box.content_box_y() + box.height) - (body.content_box_y() + body.height)


def _write_pdf(html, stem, template_dir, band_to_foot=False):
    """Write the PDF, optionally bleeding the closing band off the bottom edge.

    Left alone the band stops wherever the text stopped, with a field of white
    under it. CSS cannot fix that on its own: there is no selector for the
    last page, and in-flow content may not paint inside a page margin. So the
    document is laid out first to find out how many pages it has, the last
    page is told to give up its bottom margin, and the band is pushed down by
    whatever room is then left on it.

    Three passes, because each answer depends on the one before: the page
    count decides which page to open up, and opening it up decides how much
    room there is to push into. The band stays in the flow throughout, which
    is what keeps the page count from moving underneath the rule. Any pass
    that changes the count is discarded and the document comes out as it
    would have anyway.
    """
    import weasyprint
    path = Path(tempfile.gettempdir()) / f"{stem}_{datetime.now():%Y%m%d_%H%M%S}.pdf"

    def render_with(rule):
        return weasyprint.HTML(string=html.replace("</head>", rule, 1),
                               base_url=str(template_dir)).render()

    document = weasyprint.HTML(string=html, base_url=str(template_dir)).render()
    if band_to_foot:
        last = len(document.pages)
        opened = render_with(LAST_PAGE_OPEN % last)
        if len(opened.pages) == last:
            gap = int(_slack(opened.pages[-1]))
            dropped = render_with(BAND_DROP % (last, max(0, gap)))
            document = dropped if len(dropped.pages) == last else opened
    document.write_pdf(str(path))
    return str(path)


REFERENCE_HEADING = re.compile(
    r"(?im)^[ \t]*#{0,4}[ \t]*\**[ \t]*references?[ \t]*:?[ \t]*\**[ \t]*$")

# The answer reaching this module is already HTML: pipeline.py wraps it in
# paragraphs and attribution.py marks each sentence with where it came from,
# so the colour a reader sees in the app is provenance, not decoration. The
# transcript keeps it. Anything outside this list is dropped rather than
# trusted, because part of the markup was written by the model.
ALLOWED_TAGS = {"p": set(), "br": set(), "ul": set(), "ol": set(), "li": set(),
                "strong": {"class"}, "b": set(), "em": {"class"}, "i": set(),
                "span": {"class"}}
ALLOWED_CLASSES = {"highlight", "web-highlight", "ecdc-highlight", "disease-term"}
TAG = re.compile(r"<(/?)([a-zA-Z][a-zA-Z0-9]*)([^>]*)>")
CLASS_ATTR = re.compile(r'class\s*=\s*"([^"]*)"')
IS_HTML = re.compile(r"(?i)</?(?:p|span|strong|em|br|ul|ol|li)\b")


def sanitise(markup):
    """Keep the tags and classes the answer is allowed to carry, escape the rest.

    Whitelisting rather than stripping, because the highlight spans are the
    only record of which sentence came from the evidence base, which from the
    web and which from surveillance data. Stripping them, which is what this
    module used to do, threw that away and left the reader unable to tell.
    """
    out, pos = [], 0
    for match in TAG.finditer(markup):
        out.append(str(escape(markup[pos:match.start()])))
        pos = match.end()
        closing, name, attrs = match.group(1), match.group(2).lower(), match.group(3)
        if name not in ALLOWED_TAGS:
            continue
        if closing:
            out.append(f"</{name}>")
        elif name == "br":
            out.append("<br>")
        else:
            kept = ""
            if "class" in ALLOWED_TAGS[name]:
                found = CLASS_ATTR.search(attrs)
                if found:
                    names = [c for c in found.group(1).split() if c in ALLOWED_CLASSES]
                    if names:
                        kept = ' class="' + " ".join(names) + '"'
            out.append(f"<{name}{kept}>")
    out.append(str(escape(markup[pos:])))
    return "".join(out)

def inline(text):
    """One line of answer text, however it arrived.

    Already HTML, which is the normal case, so it is whitelisted. Plain text,
    which is what the older sessions in a saved history hold, so *italics* and
    **bold** are honoured and everything else is escaped.
    """
    text = text or ""
    if IS_HTML.search(text):
        return Markup(sanitise(text))
    out = str(escape(text))
    out = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", out)
    return Markup(re.sub(r"\*([^*\n]+)\*", r"<em>\1</em>", out))


def rich(text):
    """A whole response, however it arrived.

    Already HTML, so it is whitelisted and the highlighting survives. Plain
    text, so a blank line starts a paragraph and a block whose every line
    opens with a dash becomes a list, because a block with one stray dash in
    it is prose about a range, not a list.
    """
    text = text or ""
    if IS_HTML.search(text):
        return Markup(sanitise(text))
    out = []
    for block in re.split(r"\n\s*\n", text.strip()):
        lines = [line.strip() for line in block.splitlines() if line.strip()]
        if lines and all(line.startswith(("- ", "\u2022 ")) for line in lines):
            out.append("<ul>" + "".join(f"<li>{inline(line[2:])}</li>"
                                        for line in lines) + "</ul>")
        elif lines:
            out.append(f"<p>{inline(' '.join(lines))}</p>")
    return Markup("".join(out))


def css_str(text):
    """Quote a label for a CSS content: property, which the page numbers use."""
    return Markup('"' + str(text).replace("\\", "\\\\").replace('"', '\\"') + '"')


def _env(template_dir):
    """Jinja for the PDF templates. Autoescaping on: the model writes this text."""
    env = Environment(loader=FileSystemLoader(str(template_dir)),
                      autoescape=select_autoescape(["html"]))
    env.filters["inline"] = inline
    env.filters["italics"] = inline      # the briefing template's name for it
    env.filters["rich"] = rich
    env.filters["css_str"] = css_str
    return env

def split_references(text):
    """Separate a response from the reference list it closes with.

    The transcript sets the two differently, so they cannot stay in one blob.
    By the time an answer reaches here the list is a final paragraph reading
    References followed by one line break per entry, so the split is on that
    paragraph rather than on the blank line attribution.py looks for upstream.
    Plain text is handled too, for a history saved before any of this.
    """
    text = text or ""
    if re.search(r"(?i)<p[\s>]", text):
        blocks = re.split(r"(?i)(?=<p[\s>])", text)
        for i, block in enumerate(blocks):
            if not re.match(r"(?i)\s*references?\b",
                            re.sub(r"<[^>]+>", " ", block).strip()):
                continue
            inner = re.sub(r"(?is)^\s*<p[^>]*>\s*(?:<[^>]+>\s*)*references?\s*:?\s*",
                           "", block)
            inner = re.sub(r"(?is)</p>\s*$", "", inner)
            items = [re.sub(r"^\s*(?:[-\u2022*]|\d{1,2}[.)])\s*", "", piece).strip()
                     for piece in re.split(r"(?i)<br\s*/?>", inner)]
            return "".join(blocks[:i]).strip(), [item for item in items if item]
        return text.strip(), []
    match = REFERENCE_HEADING.search(text)
    if not match:
        return text.strip(), []
    body = text[:match.start()].strip()
    items = [re.sub(r"^\s*(?:[-\u2022*]|\d{1,2}[.)])\s+", "", line).strip()
             for line in text[match.end():].splitlines() if line.strip()]
    return body, [item for item in items if item]


def exchanges(history):
    """Pair every question with the response that followed it.

    An assistant message with nothing before it still gets an entry rather
    than being dropped, with an empty question; the template leaves the
    question box out when there is nothing to put in it.
    """
    rows, i, size = [], 0, len(history)
    while i < size:
        role = history[i].get("role", "")
        content = history[i].get("content", "") or ""
        if role == "user":
            question = re.sub(r"\s+", " ", content).strip()
            response = ""
            if i + 1 < size and history[i + 1].get("role") == "assistant":
                response = history[i + 1].get("content", "") or ""
                i += 2
            else:
                i += 1
        elif role == "assistant":
            question, response = "", content
            i += 1
        else:
            i += 1
            continue
        body, references = split_references(response)
        if question or body:
            rows.append({"question": question, "response": body,
                         "references": references})
    return rows


def session_ref(history):
    """A fallback name for a conversation that arrived without its session id.

    Only a fingerprint of the text, so it changes the moment another question
    is asked and is no use for finding anything. The real session id is what
    the logs are keyed by, so transcript_html prefers it and falls back here
    only for a request that predates the frontend sending it.
    """
    joined = "\n".join(f"{m.get('role', '')}:{m.get('content', '')}"
                       for m in history)
    return hashlib.sha1(joined.encode("utf-8")).hexdigest()[:8].upper()


def _lang_code(language):
    """The html lang attribute. DeepL's codes serve once lowercased."""
    code = translate.LANGUAGES.get(language)
    return code.split("-")[0].lower() if code else "en"


def transcript_html(history, audience="Policymaker", country="All Europe",
                    language="English", length="Standard", session_id="",
                    template_dir=TEMPLATE_DIR):
    rows = exchanges(history)
    if not rows:
        return None
    now = datetime.now()
    return _env(template_dir).get_template("transcript.html").render(
        lang=_lang_code(language),
        date=f"{now.day} {now:%B %Y}",
        session_ref=session_id or session_ref(history),
        contact=CONTACT_EMAIL,
        logos=logos.LOGOS,
        settings={"country": country, "mode": audience,
                  "language": language, "length": length},
        exchanges=rows,
        L=labels.transcript(language),
    )


# A chunk's section is the heading as the pathway document writes it, which is
# a numbered heading and not the ontology's name for the mechanism: "1.6.5
# Trade-off of ecological disruption" against "Ecological disruption". The two
# are matched on a flattened key rather than kept in step by hand, because the
# documents and the diagram are authored separately and already disagree about
# ampersands, about "floodwater" against "flood water", and about whether a
# trade-off is of creating a habitat or of the habitat itself.
SECTION_NUMBER = re.compile(r"^\s*(?:\d+(?:\.\d+)*|D\d+\.\d+\s*\u00a7\s*[\d.]*)\s*")
SECTION_KIND = re.compile(r"^(?:trade[\s-]?off|co[\s-]?benefit)s?\s+of\s+", re.I)
SECTION_LEAD = re.compile(r"^creating\s+", re.I)
# A model handed "Ecological disruption (trade-off)" in a list will write it
# back with the qualifier attached, because that is the name it was shown. No
# mechanism in the ontology has brackets in it, so dropping them costs nothing
# and makes the lookup survive a decorated name.
SECTION_QUALIFIER = re.compile(r"\s*\([^)]*\)\s*$")
MEASURE_ID = re.compile(r"^\s*(?:pathway\s+summary\s+)?(\d+\.\d+)")


def _mechanism_key(text):
    """Flatten a heading to something the ontology can be looked up by."""
    out = (text or "").lower().replace("&", " and ")
    out = SECTION_NUMBER.sub("", out)
    out = SECTION_QUALIFIER.sub("", out)
    out = SECTION_KIND.sub("", out)
    out = SECTION_LEAD.sub("", out)
    return re.sub(r"[^a-z0-9]", "", out)


MECHANISM_BY_KEY = {_mechanism_key(name): name for name in ontology.MECHANISM_TYPE}


def _measure_of(source):
    """The measure a retrieved chunk belongs to, by its number.

    Matched on the number and not the name. The documents call measure 4.1
    "Increasing green and blue spaces" where the diagram calls it "Increase
    green & blue spaces", measure 1.1 is misspelt in the document's own
    filename, and 3.3 is worded differently again. The number is the one thing
    the two agree on.
    """
    for text in (source.get("title") or "", (source.get("origin") or "").split("\u00b7")[-1]):
        found = MEASURE_ID.match(text.strip())
        if found and found.group(1) in ontology.MEASURE_BY_ID:
            return ontology.MEASURE_BY_ID[found.group(1)]
    return ""


def _glance(kind, groups):
    """The one-line risk statement under a name in At a glance.

    Composed from the mechanism's direction and the disease categories it
    reaches, so it cannot disagree with the row underneath it.
    """
    if not groups:
        return ""
    words = [re.sub(r"\s*\(.*\)", "", re.sub(r"(?i)\s+diseases?$", "", g)).strip().lower()
             for g in groups]
    joined = (" and ".join(words) if len(words) < 3
              else ", ".join(words[:-1]) + " and " + words[-1])
    verb = "Can decrease" if kind == "co-benefit" else "Can increase"
    return f"{verb} {joined} disease risk"


def _named_diseases(groups, named):
    """The row's diseases, in the order the categories give them, once each.

    A disease can sit under more than one category: hepatitis A is both
    water-borne and food-borne, so a row reaching both would otherwise print
    it twice.
    """
    out = []
    for group, sub in groups:
        for disease in ontology.CATEGORY_DISEASES.get(sub or group, []):
            if disease in named and disease not in out:
                out.append(disease)
    return out


def briefing_references(messages):
    """The reference lists the answers closed with, each cited once.

    The session already carries them: every answer ends in a References block
    that split_references pulls off for the transcript. Reusing it here means
    the briefing cites what the session cited, rather than a second list
    assembled some other way that could disagree with it.
    """
    kept = []
    for message in messages:
        if message.get("role") != "assistant":
            continue
        for item in split_references(message.get("content", ""))[1]:
            plain = re.sub(r"<[^>]+>", "", item).strip()
            # "Web sources" arrives as an entry of its own with nothing after
            # it. A heading is not a reference.
            if len(plain.split()) < 3 and not re.search(r"\d", plain):
                continue
            key = re.sub(r"[^a-z0-9]", "", plain.lower())
            if not key:
                continue
            # The same work is cited at different lengths across turns, once as
            # a short title and once with the journal, so one key is a prefix
            # of the other. The fuller wording wins and keeps the place the
            # first mention held, so the list stays in the order it was cited.
            for i, (other, _) in enumerate(kept):
                if key.startswith(other):
                    kept[i] = (key, item)
                    break
                if other.startswith(key):
                    break
            else:
                kept.append((key, item))
    return [item for _, item in kept]


def briefing_measure(messages):
    """The measure this briefing is about.

    A session pulls the same mechanism out of several measures' documents, so
    the briefing has to settle on one: the page has a single Measure field and
    a title to fill. The one cited most often is the session's subject, and
    ties fall to whichever came back first.
    """
    counts = {}
    for message in messages:
        for source in message.get("sources") or []:
            if source.get("type") != "evidence":
                continue
            measure = _measure_of(source)
            if measure:
                counts[measure] = counts.get(measure, 0) + 1
    return max(counts, key=counts.get) if counts else ""


def briefing_items(messages):
    """The co-benefits and trade-offs this session actually retrieved.

    Every retrieved chunk is one mechanism inside one measure's document, so
    which items belong in the briefing was already decided by the retrieval;
    nothing here is chosen by a model. The ontology supplies the rest of the
    row: whether the mechanism is a co-benefit or a trade-off, and which
    disease categories it reaches. A chunk whose heading is not a mechanism at
    all, a case study or a section of the scoping review, is passed over.

    Every row carries the session's measure, not the document the chunk was
    filed under, and a mechanism the ontology does not tie to that measure is
    left out. The page has one Measure field, so a briefing about storm drains
    reads as one subject rather than as five documents.

    The diseases column is the ontology's diseases for the row's categories,
    narrowed to the ones the session actually names. ecdc.scan_text does the
    naming, so the briefing and the surveillance block agree about what counts
    as a mention, and a row the session named no disease for keeps the
    template's "None named in the session" rather than borrowing the
    category's full list.
    """
    named = ecdc.scan_text(session_text(messages))
    measure = briefing_measure(messages)
    belongs = set(ontology.mechanisms_for(measure)) if measure else None
    seen, rows = set(), []
    for message in messages:
        for source in message.get("sources") or []:
            if source.get("type") != "evidence":
                continue
            name = MECHANISM_BY_KEY.get(_mechanism_key(source.get("title")))
            kind = ontology.MECHANISM_TYPE.get(name) if name else None
            if not kind or name in seen or (belongs is not None and name not in belongs):
                continue
            seen.add(name)
            groups = ontology.MECHANISM_GROUPS.get(name, [])
            rows.append({"type": kind, "name": name,
                         "measure_type": measure or _measure_of(source),
                         "glance": _glance(kind, [g for g, _ in groups]),
                         "disease_groups": [{"name": g, "sub": sub} for g, sub in groups],
                         "diseases": _named_diseases(groups, named),
                         "explanation": ""})
    return rows


def briefing_entries(messages):
    """The evidence base entries, each listed once.

    The same chunk comes back on several turns of a session, so the panel the
    frontend shows repeats it and the page would too without this.
    """
    seen, rows = set(), []
    for message in messages:
        for source in message.get("sources") or []:
            if source.get("type") != "evidence":
                continue
            row = (source.get("title", ""), source.get("origin", ""))
            if row in seen:
                continue
            seen.add(row)
            rows.append({"title": row[0], "section": row[1]})
    return rows


def briefing_html(prose, messages, audience="Policymaker", country="All Europe",
                  language="English", length="Standard", session_id="",
                  template_dir=TEMPLATE_DIR):
    """The briefing page.

    Two sources meet here. The structure is derived: which pathways the
    session retrieved, whether each is a co-benefit or a trade-off, the
    measure, the disease categories, the diseases the session named, the
    references the answers cited. The prose is written: the paragraph under
    each pathway, the key messages, the examples, the local context. A
    pathway the model wrote nothing for keeps an empty paragraph rather than
    borrowing one from elsewhere.
    """
    prose = prose or Prose()
    # Matched on the flattened key rather than the exact name. The model is
    # given the names and told to reuse them, and it does, but it decorates
    # them: the first run wrote "Ecological disruption (trade-off)" and every
    # exact lookup missed, so the page came out with five strips and not one
    # paragraph under any of them.
    written = {_mechanism_key(name): body for name, body in prose.pathways.items()}
    items = briefing_items(messages)
    for item in items:
        item["explanation"] = written.get(_mechanism_key(item["name"]), "")
    measure = briefing_measure(messages)
    now = datetime.now()
    return _env(template_dir).get_template("briefing_v2.html").render(
        lang=_lang_code(language),
        length=(length or "Standard").lower(),
        date=f"{now.day} {now:%B %Y}",
        year=now.year,
        session_ref=session_id or session_ref(messages),
        contact=CONTACT_EMAIL,
        logos=logos.LOGOS,
        title=prose.title or measure or "Session briefing",
        context={"measure": measure, "aim": prose.aim,
                 "location": prose.location or country},
        key_messages=prose.key_messages,
        items=items,
        examples=prose.examples,
        local_context=prose.local,
        references=briefing_references(messages),
        evidence_entries=briefing_entries(messages),
        also_retrieved="",
        L=labels.briefing(language),
    )


def render_transcript(history, audience="Policymaker", country="All Europe",
                      language="English", length="Standard", session_id="",
                      template_dir=TEMPLATE_DIR):
    html = transcript_html(history, audience, country, language, length,
                           session_id, template_dir)
    return _write_pdf(html, "idalert_transcript", template_dir, band_to_foot=True) if html else None

def render_briefing(prose, messages, audience="Policymaker", country="All Europe",
                    language="English", length="Standard", session_id="",
                    template_dir=TEMPLATE_DIR):
    html = briefing_html(prose, messages, audience, country, language, length,
                         session_id, template_dir)
    return _write_pdf(html, "idalert_briefing", template_dir, band_to_foot=True)
