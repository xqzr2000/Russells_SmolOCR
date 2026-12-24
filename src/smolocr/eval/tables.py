"""Canonical table syntax shared by conversion, scoring and reference validation."""

from html.parser import HTMLParser

from lxml import etree


# Parse explicitly. A recovering HTML parser can turn truncated generation into a perfect match.
class _TableParser(HTMLParser):
    _allowed = {
        None: {"html", "body", "table"},
        "html": {"body"},
        "body": {"table"},
        "table": {"thead", "tbody", "tfoot", "tr"},
        "thead": {"tr"},
        "tbody": {"tr"},
        "tfoot": {"tr"},
        "tr": {"td", "th"},
    }
    _inline = {"b", "i", "em", "strong", "span", "sub", "sup", "br", "p", "ul", "li"}

    def __init__(self):
        super().__init__()
        self.stack = []
        self.table = etree.Element("table")
        self.seen_table = False
        self.cell = None
        self.parts = []

    def handle_starttag(self, tag, attrs):
        parent = self.stack[-1] if self.stack else None
        if tag not in self._allowed.get(parent, self._inline):
            raise ValueError(f"Unexpected <{tag}> inside {parent}")
        if tag == "table":
            if self.seen_table:
                raise ValueError("Expected exactly one table")
            self.seen_table = True
        elif tag == "tr":
            self.row = etree.SubElement(self.table, "tr")
        elif tag in {"td", "th"}:
            self.cell = etree.SubElement(self.row, "td")
            spans = set()
            for name, value in attrs:
                if name in ("rowspan", "colspan"):
                    if name in spans or not value or not value.isdecimal() or int(value) < 1:
                        raise ValueError(f"Invalid {name}")
                    spans.add(name)
                    if int(value) > 1:
                        self.cell.set(name, str(int(value)))
        elif tag in {"br", "p", "li"}:
            self.parts.append(" ")
            if tag == "br":
                return
        self.stack.append(tag)

    def handle_startendtag(self, tag, attrs):
        self.handle_starttag(tag, attrs)
        if tag != "br":
            self.handle_endtag(tag)

    def handle_endtag(self, tag):
        if not self.stack or self.stack.pop() != tag:
            raise ValueError(f"Unmatched </{tag}>")
        if tag in {"td", "th"}:
            self.cell.text = " ".join("".join(self.parts).split())
            self.parts.clear()
            self.cell = None

    def handle_data(self, data):
        if self.cell is not None:
            self.parts.append(data)
        elif data.strip():
            raise ValueError("Text outside table cells")


def parse_table(html: str) -> etree._Element:
    parser = _TableParser()
    parser.feed(html)
    parser.close()
    if parser.stack or parser.table.find("tr/td") is None:
        raise ValueError("Expected a complete HTML table with cells")
    return parser.table


def canonical_html(html: str) -> str:
    """One table, explicit rows and cells, normalized spans and plain, escaped cell text."""
    return etree.tostring(parse_table(html), encoding="unicode", method="html")
