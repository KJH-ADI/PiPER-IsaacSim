"""Build the HTML manual from the same Korean chapters served by the dashboard.

Use the system Python with markdown-it-py. The output is an intermediate file.
"""

import argparse
from html import escape
from pathlib import Path
import re

from markdown_it import MarkdownIt

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
HOST = "http://127.0.0.1:8740"
DOCS = sorted((PROJECT / "docs").glob("[0-9][0-9]_*.md"))
NAMES = [
    "처음 실행하기",
    "실행 환경과 재현",
    "가상 작업대와 물리",
    "강화학습의 원리",
    "AutoRL 실습",
    "대시보드 사용법",
    "비교 실험 설계",
    "문제 해결",
    "연구 노트와 참고문헌",
    "용어와 계산 예시",
    "무작위 이송 실습",
    "위치와 방향 시험",
    "크기·물성·색상 실습",
    "상자 이송 성능 분석",
]


def chapter(p, i):
    assert p.stem.startswith(f"{i:02d}_")
    md = MarkdownIt("commonmark", {"html": False}).enable("table")
    title, rest = p.read_text().split("\n",1)
    title = title.split("·",1)[1].strip()

    def img(match):
        path = p.parent / match[1]
        if not path.is_file():
            raise ValueError(path)
        return f'src="{path.as_uri()}"'

    def links(match):
        href, body = match.groups()
        if href.startswith(("http://", "https://")):
            return match[0]
        if re.match(r"[0-9]{2}_.*\.md", href):
            end = href.partition("#")[2]
            anchor = "-" + end if end else ""
            return f'<a href="#ch{href[:2]}{anchor}">{body}</a>'
        if href.startswith("../research/") and re.match(r"(placement_|level[34]_|domain_)",href[12:]) and href.endswith((".csv",".md")):
            return f'<a href="{HOST}/{href[3:]}">{body}</a>'
        if href.startswith("../experiments/gallery/") and href.endswith(".mp4"):
            return f'<a href="{HOST}/gallery/{Path(href).name}">{body}</a>'
        file = href.removeprefix("../")
        if (PROJECT / file.split("#")[0]).exists():
            if file == re.sub("<[^>]*>","",body):
                return body
            return f'{body} <span class="reference">({file})</span>'
        raise ValueError(href)

    content = md.render(rest.strip())
    content = re.sub('src="([^"]+)"',img,content)
    content = re.sub('<a href="([^"]+)">(.*?)</a>',links,content,flags=re.S)
    return (f'<article data-short="{NAMES[i-1]}" data-num="{i:02d}">'
            f'<h1>{escape(title)}</h1>\n{content}</article>')


def build(path):
    if len(DOCS)!=len(NAMES):
        raise ValueError("chapter list changed")
    chapters = "\n".join(chapter(p,i+1) for i,p in enumerate(DOCS))
    opening = (HERE/"opening.html").read_text().replace("@PROJECT@",PROJECT.as_uri())
    html = f"""<!doctype html>
<html lang="ko">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>PiPER 가상 로봇 연구 결과와 실습 매뉴얼 | 세종대학교 ADI Lab</title>
<meta name="author" content="ADI Lab · PiPER 가상 실험 기록">
<style>{(HERE / "manual.css").read_text()}</style>
</head>
<body>
<main id="manual">{opening}</main>
<div id="source">{chapters}</div>
<script>{(HERE / "manual.js").read_text()}</script>
</body>
</html>"""
    path.parent.mkdir(exist_ok=True,parents=True)
    path.write_text(html)


if __name__ == "__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("output",type=Path)
    build(ap.parse_args().output)

