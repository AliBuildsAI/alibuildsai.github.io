# /// script
# requires-python = ">=3.10"
# dependencies = ["markdown==3.10"]
# ///
"""Turn content/<name>/post.md into the site's HTML pages.

    uv run build.py

Writes index.html and posts/<name>/index.html. Commit the result: GitHub Pages serves these files as they are.
A figure called name.png gets name_phone.png on small screens, if that file exists.
"""
import datetime
import html
import re
import shutil
import struct
from pathlib import Path

import markdown

ROOT = Path(__file__).parent
SITE = "https://alibuildsai.github.io"
NAME = "Ali Mirzaei"

PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<meta name="description" content="{description}">
<link rel="canonical" href="{url}">
<meta property="og:type" content="{kind}">
<meta property="og:title" content="{title}">
<meta property="og:description" content="{description}">
<meta property="og:url" content="{url}">
{image}<link rel="icon" href="/favicon.svg" type="image/svg+xml">
<link rel="stylesheet" href="/style.css">
</head>
<body>
<header>
<a class="name" href="/">{name}</a>
<nav><a href="https://github.com/AliBuildsAI">GitHub</a> <a href="https://x.com/ali_mirzaei_en">X</a> <a href="https://www.linkedin.com/in/alibuildsai">LinkedIn</a></nav>
</header>
<main>
{body}
</main>
</body>
</html>
"""


def page(path, title, description, body, kind="website", image=None):
    url = f"{SITE}/{path}"
    tags = ""
    if image:
        tags = f'<meta property="og:image" content="{url}{image}">\n<meta name="twitter:card" content="summary_large_image">\n'
    out = ROOT / path / "index.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(PAGE.format(title=html.escape(title), description=html.escape(description), url=url, kind=kind,
                               image=tags, name=NAME, body=body))


def size(png):
    return struct.unpack(">II", png.read_bytes()[16:24])


def figure(match, folder):
    alt, src = match["alt"], match["src"]
    phone = folder / src.replace(".png", "_phone.png")
    source = ""
    if phone.exists():
        w, h = size(phone)
        source = f'<source media="(max-width: 600px)" srcset="{phone.name}" width="{w}" height="{h}">'
    w, h = size(folder / src)
    return f'<figure><picture>{source}<img src="{src}" alt="{alt}" width="{w}" height="{h}"></picture></figure>'


def build_post(folder):
    _, front, text = (folder / "post.md").read_text().split("---\n", 2)
    meta = dict(line.split(": ", 1) for line in front.strip().splitlines())
    title, subtitle, text = re.match(r"\s*# ([^\n]+)\n\s*\*([^\n]+)\*\n(.*)", text, re.S).groups()
    date = datetime.date.fromisoformat(meta["date"])

    body = markdown.markdown(text, extensions=["tables", "fenced_code", "toc"])
    body = re.sub(r'<p><img alt="(?P<alt>[^"]*)" src="(?P<src>[^"]*)" /></p>', lambda m: figure(m, folder), body)
    body = body.replace("<table>", '<div class="table"><table>').replace("</table>", "</table></div>")
    body = re.sub(r"\b\de-\d\b", r'<span class="number">\g<0></span>', body)  # never split 1e-4 over two lines
    shown = f"{date:%B} {date.day}, {date.year}"
    top = f'<h1>{html.escape(title)}</h1>\n<p class="subtitle">{html.escape(subtitle)}</p>\n<p class="date"><time datetime="{date}">{shown}</time></p>\n'

    path = f"posts/{folder.name}/"
    page(path, title, meta["description"], f"<article>\n{top}{body}\n</article>", "article", meta["image"])
    for png in folder.glob("*.png"):
        shutil.copy(png, ROOT / path)
    return date, f'<li><a href="/{path}">{html.escape(title)}</a><p>{html.escape(subtitle)}</p><time datetime="{date}">{shown}</time></li>'


posts = sorted((build_post(p.parent) for p in (ROOT / "content").glob("*/post.md")), reverse=True)
page("", NAME, "Notes and small experiments on training language models.", f"""<h1>Small experiments on training language models</h1>
<p>I'm {NAME.split()[0]}. I change one thing at a time, measure what happens, and write down what I learned.</p>
<p>I'm working through Nathan Lambert's <a href="https://rlhfbook.com">RLHF Book</a>, with one post for each chapter that comes with code.</p>
<ul class="posts">
{chr(10).join(item for _, item in posts)}
</ul>
<p class="note">This is a personal site, and the views are my own.</p>""")
print(f"Built the home page and {len(posts)} post(s)")
