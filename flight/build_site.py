"""Turns the guide, the docs and the source code into local web pages.

    reference/engines/mlx/bin/python flight/build_site.py

The result, flight/site, is committed, so this only has to run after an edit. It
needs markdown-it-py and pygments, which come with the MLX environment.
"""

import html
import pathlib
import re

from markdown_it import MarkdownIt
from pygments import highlight
from pygments.formatters import HtmlFormatter
from pygments.lexers import get_lexer_by_name
from pygments.util import ClassNotFound

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "flight/site"

DOCS = ["plan", "correctness", "decisions", "quantisation", "metal", "session", "baseline"]
# In a good order to read them.
SOURCES = {
    "The model": ["src/model.rs", "src/backend.rs", "src/cache.rs", "src/config.rs"],
    "CPU": ["src/cpu.rs", "src/ops.rs", "src/simd.rs", "src/tensor.rs"],
    "GPU": ["src/metal.rs", "src/kernels.metal"],
    "Text in, text out": ["src/tokenizer.rs", "src/main.rs"],
    "4-bit weights": ["src/quantise.rs", "src/perplexity.rs"],
    "Files and checks": [
        "src/safetensors.rs", "src/verify.rs", "src/bench.rs", "src/session.rs",
        "src/memory.rs", "tests/tiny.rs", "tests/footprint.rs",
    ],
    "Examples": [
        "examples/chat.rs", "examples/sampling/mod.rs", "examples/peek.rs", "examples/lens.rs",
        "examples/worker.rs", "examples/inspect.rs",
    ],
    "Solutions (spoilers)": ["flight/solutions/lookup.rs", "flight/solutions/top_p.patch"],
}
READING = [
    ("attention-is-all-you-need", "Attention Is All You Need", 15,
     "Where the transformer comes from. Read sections 3.1 and 3.2 next to part 2."),
    ("rope", "RoFormer: Rotary Position Embedding", 14,
     "Why turning queries and keys encodes distance. Section 3 goes with <code>rotate</code>."),
    ("grouped-query-attention", "GQA: Grouped-Query Attention", 7,
     "Why several query heads share keys and values. Short, and explains the cache size in part 3."),
    ("gptq", "GPTQ: Post-Training Quantization", 16,
     "Another way to quantise. Ember tried it: see “What did not help” in the quantisation notes."),
    ("speculative-decoding", "Fast Inference via Speculative Decoding", 13,
     "The general form of part 6, where a small model makes the guesses."),
    ("qwen3", "Qwen3 Technical Report", 35, "The models that you are running."),
    ("metal-shading-language", "Metal Shading Language Specification", 383,
     "A reference, not a read. Look up what you meet in <code>kernels.metal</code>."),
]

FLAME = (
    '<svg viewBox="0 0 20 24" aria-hidden="true"><path fill="var(--accent)" d="M11 0c1 5 8 7.500 8 '
    '14.500A9 9.300 0 0 1 10 24 9 9.300 0 0 1 1 14.500C1 11 3 9 4.500 7c.3 2 1 3 2.200 3.600C6.500 '
    '6 8 2.500 11 0Z"/><path fill="var(--page)" d="M10.200 12c.5 2.500 3.300 3.300 3.300 6.300A3.500 '
    '3.500 0 0 1 10 22a3.500 3.500 0 0 1-3.500-3.700c0-2.600 2.700-3.600 3.700-6.300Z"/></svg>'
)

LAYER = """<figure><svg viewBox="0 0 720 176" role="img" aria-label="In each of 28 layers, x goes
through attention and is added back, then through feed-forward and is added back">
<defs><marker id="tip" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7"
orient="auto"><path d="M0 0 8 4 0 8Z" fill="var(--soft)"/></marker></defs>
<rect class="group" x="112" y="10" width="474" height="156" rx="12"/>
<text class="small" x="128" y="32">one layer, 28 times</text>
<g class="wire"><path d="M84 128H280"/><path d="M302 128H506"/><path d="M528 128H616"/>
<path d="M136 128V76H162"/><path d="M270 76H291V116"/><path d="M362 128V76H388"/>
<path d="M496 76H517V116"/></g>
<g class="box"><rect x="16" y="106" width="68" height="44" rx="8"/><rect x="164" y="54" width="106"
height="44" rx="8"/><rect x="390" y="54" width="106" height="44" rx="8"/><rect x="618" y="106"
width="86" height="44" rx="8"/><circle cx="291" cy="128" r="11"/><circle cx="517" cy="128" r="11"/></g>
<g class="name"><text x="50" y="133">token</text><text x="217" y="81">attention</text>
<text x="443" y="81">feed-forward</text><text x="661" y="133">logits</text>
<text x="291" y="133">+</text><text x="517" y="133">+</text></g></svg>
<figcaption>Each block adds to <code>x</code> and never replaces it. That is why
<code>lens</code> can read an unfinished answer in the middle.</figcaption></figure>"""


def cache_figure():
    cells = []
    for row in range(5):
        for col in range(5):
            if col <= row:
                kind = "new" if row == col else "kept"
                cells.append(
                    f'<rect class="{kind}" x="{110 + col * 46}" y="{34 + row * 26}" '
                    'width="40" height="20" rx="4"/>'
                )
        cells.append(f'<text x="96" y="{49 + row * 26}" text-anchor="end">step {row + 1}</text>')
    return (
        '<figure><svg viewBox="0 0 720 176" role="img" aria-label="At step five, the keys and '
        'values of four tokens come from the cache and one is new"><g class="cells">'
        + "".join(cells)
        + '</g><g class="cells"><text x="110" y="22">tokens so far</text>'
        '<rect class="new" x="400" y="60" width="40" height="20" rx="4"/>'
        '<text x="452" y="75">computed in this step</text>'
        '<rect class="kept" x="400" y="92" width="40" height="20" rx="4"/>'
        '<text x="452" y="107">same as in earlier steps</text></g></svg>'
        "<figcaption>Without a cache every cell is computed at every step. With one, only the "
        "newest is, and the rest is read from memory.</figcaption></figure>"
    )


def slug(path):
    return re.sub(r"[^a-z0-9]+", "-", str(path).lower()) + ".html"


def colour(code, language, **options):
    try:
        lexer = get_lexer_by_name(language or "text", stripnl=False)
    except ClassNotFound:
        lexer = get_lexer_by_name("text")
    return highlight(code, lexer, HtmlFormatter(nowrap=True, **options))


def deep_title(stem):
    return re.match(r"# (.+)", (ROOT / f"flight/deep/{stem}.md").read_text())[1]


def render(text):
    markdown = MarkdownIt("commonmark").enable("table")
    markdown.add_render_rule(
        "fence",
        lambda _self, tokens, i, _options, _env: (
            f'<div class="block"><pre tabindex="0"><code>'
            f"{colour(tokens[i].content, tokens[i].info.strip())}</code></pre></div>\n"
        ),
    )
    page = markdown.render(text)
    page = page.replace("<table>", '<div class="wide"><table>').replace("</table>", "</table></div>")

    # A file that has a page becomes a link to it.
    known = {name for names in SOURCES.values() for name in names}
    known |= {f"docs/{name}.md" for name in DOCS if (ROOT / f"docs/{name}.md").exists()}

    def link(match):
        name = match[1]
        for full in (name, f"src/{name}"):
            if full in known:
                return f'<a href="{slug(full)}"><code>{name}</code></a>'
        return match[0]

    page = re.sub(
        r"<code>flight/deep/([\w-]+)\.md</code>",
        lambda m: f'<a href="deep-{m[1]}.html">{deep_title(m[1])}</a>',
        page,
    )
    parts = re.split(r"(<a .*?</a>|<pre.*?</pre>)", page, flags=re.S)
    page = "".join(
        part if i % 2 else re.sub(r"<code>([\w./-]+)</code>", link, part)
        for i, part in enumerate(parts)
    )

    def local(match):
        target = match[1].split("#")[0]
        name = re.sub(r"^(\.\./|\./)+", "", target)
        for full in (name, f"docs/{name}"):
            if full in known:
                return f'href="{slug(full)}"'
        return match[0]

    page = re.sub(r'href="(?!https?:)([^"]+\.\w+(?:#[^"]*)?)"', local, page)
    # Links to files without a page would lead nowhere.
    return re.sub(
        r'<a href="(?!https?:)([^"]+)">(.*?)</a>',
        lambda m: m[0] if m[1].endswith(".html") else m[2],
        page,
    )


def side(pages, current):
    out = []
    for group, entries in pages:
        out.append(f"<h2>{group}</h2>")
        for number, title, file in entries:
            here = ' aria-current="page"' if file == current else ""
            mark = f'<span class="number">{number}</span>' if number else ""
            out.append(f'<a class="item" href="{file}"{here}>{mark}<span>{title}</span></a>')
    return "\n".join(out)


def page(title, body, pages, file, kind="", after="", head=""):
    return f"""<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width">
<title>{html.escape(title)} · Ember</title>
<link rel="stylesheet" href="../style.css">
<link rel="stylesheet" href="../learn.css">{head}
<div class="shell">
<nav class="side" aria-label="Pages">
<a class="brand" href="index.html">{FLAME}Ember</a>
<div class="tabs"><a href="/" class="served">Chat</a><a href="/inside" class="served">Inside</a><a href="index.html" aria-current="true">Learn</a></div>
{side(pages, file)}
</nav>
<main class="learn {kind}"><article>
{body}
{after}
</article></main>
</div>
<script src="../learn.js"></script>
</html>
"""


def main():
    guide = (ROOT / "flight/README.md").read_text()
    sections = re.split(r"^## ", guide, flags=re.M)
    intro = sections[0].replace("# Ember on a plane", "").strip().rstrip("-")
    start = re.sub(r"^What you have\n", "", sections[1])
    parts, answers, plan = [], "", ""
    for section in sections[2:]:
        title, text = section.split("\n", 1)
        text = text.strip().removesuffix("---").strip()
        if title.startswith("A plan"):
            plan = f"<h2>{title}</h2>{render(text)}"
        elif title == "Answers":
            answers = text
        else:
            number, title = title.split(". ", 1)
            parts.append((number, title, f"part-{number}.html", text))

    docs = []
    for name in DOCS:
        path = ROOT / f"docs/{name}.md"
        if path.exists():
            text = path.read_text()
            title = re.match(r"# (.+)", text)[1]
            docs.append(("", title.split(":")[0], slug(f"docs/{name}.md"), text))
    basics = []
    for path in sorted((ROOT / "flight/basics").glob("[0-9]*.html")):
        text = path.read_text()
        title = re.match(r"<h1>(.+)</h1>", text)[1]
        basics.append((str(int(path.name[:2])), title, f"basics-{path.name[:2]}.html", text))
    deep = []
    for path in sorted((ROOT / "flight/deep").glob("*.md")):
        text = path.read_text()
        deep.append((path.name[0], re.match(r"# (.+)", text)[1], f"deep-{path.stem}.html", text))
    pages = [
        ("From zero", [("", "Start here", "index.html")]
         + [(n, title, file) for n, title, file, _ in basics]
         + [("", "Words, in plain English", "words.html")]),
        ("Hands-on guide", [(n, title, file) for n, title, file, _ in parts]
         + [("", "Answers", "answers.html")]),
        ("Go deeper", [(n, title, file) for n, title, file, _ in deep]),
        ("Library", [("", "Papers and manuals", "reading.html"), ("", "Source code", "source.html")]),
        ("Project notes", [(n, title, file) for n, title, file, _ in docs]),
    ]

    OUT.mkdir(exist_ok=True)

    def write(file, title, body, **options):
        (OUT / file).write_text(page(title, body, pages, file, **options))

    def cards(rows):
        return '<div class="cards">' + "".join(
            f'<a href="{file}" data-part="{file}"><b>{n}</b><span>{title}</span></a>'
            for n, title, file, _ in rows
        ) + "</div>"

    write(
        "index.html",
        "Start here",
        "<h1>Learn how models work, from zero</h1><p>New to this? Do these ten short lessons in "
        "order, before anything else. They need no maths beyond adding and multiplying, explain "
        "every word, and have something to click or drag. Allow about two hours, with breaks.</p>"
        f'{cards(basics)}<p>Every term is in the <a href="words.html">word list</a>.</p>'
        f"<h2>Then get your hands on the engine</h2>{render(intro)}{cards(parts)}{plan}"
        f"<h2>What you have</h2>{render(start)}",
    )
    # Copied, so that the server only has to serve the site folder.
    for name in ("basics.css", "basics.js"):
        (OUT / name).write_text((ROOT / "flight/basics" / name).read_text())
    head = '\n<link rel="stylesheet" href="basics.css">'
    for i, (number, title, file, text) in enumerate(basics):
        following = basics[i + 1] if i + 1 < len(basics) else parts[0]
        write(
            file,
            title,
            f'<p class="part">Lesson {number} of {len(basics)}</p>{render(text)}',
            after=f'<footer><button class="done" data-part="{file}">Mark as done</button>'
            f'<a href="{following[2]}">Next: {following[1]}</a></footer>'
            '<script src="basics.js"></script>',
            head=head,
        )
    words = (ROOT / "flight/basics/words.html").read_text()
    write("words.html", "Words, in plain English", render(words), head=head)
    figures = {"2": (LAYER, "Then read <code>"), "3": (cache_figure(), "<p><strong>Read")}
    for i, (number, title, file, text) in enumerate(parts):
        body = render(text)
        if number in figures:
            figure, before = figures[number]
            at = body.find(before)
            at = body.find("<p>Then read") if at < 0 else at
            assert at >= 0, f"no place for the figure of part {number}"
            body = body[:at] + figure + body[at:]
        following = parts[i + 1] if i + 1 < len(parts) else None
        onward = (
            f'<a href="{following[2]}">Next: {following[1]}</a>'
            if following
            else '<a href="answers.html">Answers</a>'
        )
        write(
            file,
            title,
            f'<p class="part">Part {number} of {len(parts)}</p><h1>{title}</h1>{body}',
            after=f'<footer><button class="done" data-part="{file}">Mark as done</button>{onward}</footer>',
        )
    write("answers.html", "Answers", f"<h1>Answers</h1>{render(answers)}")
    for _, title, file, text in docs:
        write(file, title, render(text))
    for _, title, file, text in deep:
        done = f'<footer><button class="done" data-part="{file}">Mark as done</button></footer>'
        write(file, title, render(text), after=done)

    rows = "".join(
        f'<li><a href="../../reference/reading/{file}.pdf">{title}</a> '
        f"<small>{count} pages</small><p>{why}</p></li>"
        for file, title, count, why in READING
    )
    write(
        "reading.html",
        "Papers and manuals",
        "<h1>Papers and manuals</h1><p>All of these are on this Mac. If you read one, make it the "
        "third: it is short, and you can see its idea in the code.</p>"
        f'<ul class="reading">{rows}</ul><p>For Rust itself, run <code>rustup doc</code>: it opens '
        "the standard library and the Rust book from your own disk.</p>",
    )

    listing = ""
    for group, names in SOURCES.items():
        listing += f"<h2>{group}</h2><ul class='files'>"
        for name in names:
            code = (ROOT / name).read_text()
            about = re.match(r"//[!/]? (.+?)(?:\.\s|\.?\n\S*\n|:?\n//!?\n)", code, flags=re.S)
            about = re.sub(r"\n//!?\s*|[\[\]`]+", lambda m: " " if "/" in m[0] else "", about[1]) if about else ""
            listing += (
                f'<li><a href="{slug(name)}"><code>{name}</code></a> '
                f"<small>{len(code.splitlines())} lines</small><p>{html.escape(about)}</p></li>"
            )
            language = {".metal": "cpp", ".patch": "diff"}.get(pathlib.Path(name).suffix, "rust")
            lines = colour(code, language).rstrip("\n").split("\n")
            numbered = "\n".join(
                f'<span class="line" id="L{i}"><a href="#L{i}">{i}</a>{line}</span>'
                for i, line in enumerate(lines, 1)
            )
            write(
                slug(name),
                name,
                f"<h1><code>{name}</code></h1><p class='part'>A copy from before you changed "
                f"anything. Edit the real file in your editor.</p><pre class='source'>{numbered}</pre>",
                kind="code",
            )
        listing += "</ul>"
    write("source.html", "Source code", f"<h1>Source code</h1>{listing}")
    print(f"{len(list(OUT.glob('*.html')))} pages in {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
