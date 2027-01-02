"""Build or check the two report figures from published CSVs, with no hardware imports."""
import argparse
import csv
from collections import Counter
from datetime import datetime
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INK, DIM, GRID = '#132f47', '#405e73', '#cbdbe3'
TEAL, ORANGE, BLUE = '#00776f', '#ac4e13', '#315a97'


def read_csv(name):
    with (ROOT / name).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


class Figure:
    def __init__(self, title, height):
        self.svg = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="1040" height="{height}" '
            f'viewBox="0 0 1040 {height}" role="img">',
            f'<title>{escape(title)}</title>',
            '<g font-family="Noto Sans CJK KR, Malgun Gothic, Apple SD Gothic Neo, sans-serif">',
        ]
        self.bar(0, 0, 1040, height, '#f6f9fb')
        self.text(36, 47, title, 27, bold=True)

    def text(self, x, y, value, size=19, color=INK, anchor='start', bold=False):
        self.svg.append(
            f'<text x="{x}" y="{y}" text-anchor="{anchor}" fill="{color}" '
            f'font-size="{size}" font-weight="{700 if bold else 400}">{escape(str(value))}</text>'
        )

    def bar(self, x, y, w, h, color):
        self.svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{color}"/>')

    def key(self, x, y, label, color):
        self.bar(x, y-15, 17, 17, color)
        self.text(x+26, y, label)

    def render(self):
        return '\n'.join([*self.svg, '</g>', '</svg>', ''])


def simulation():
    rows = read_csv('outputs/Piper108/results.csv')
    modes = ('Blend', 'SoftReturn')
    sizes = range(1, 10)
    layouts = Counter((r['mode'], int(r['n'])) for r in rows)
    if layouts != Counter({(m, n): 9 for m in modes for n in sizes}):
        raise ValueError('Expected nine layouts per size and mode')
    wins = Counter((r['mode'], int(r['n'])) for r in rows if r['success'] == '1')
    fig = Figure('큐브 수에 따른 완주 기록', 414)
    fig.text(36, 82, 'Isaac Sim   /   조건별 9판   /   단위는 판', 18, DIM)
    fig.key(514, 73, '경로 연결', TEAL)
    fig.key(693, 73, '경로 연결 + 완만한 복귀', ORANGE)
    for tick in range(0, 10, 3):
        y = 351 - tick*24
        fig.text(54, y+6, tick, 18, DIM, 'end')
        fig.bar(70, y, 930, 1, GRID)
    for n in sizes:
        x = 119 + (n-1)*104
        fig.text(x, 387, f'{n}개', 19, INK, 'middle')
        for mode, offset, color in zip(modes, (-35, 3), (TEAL, ORANGE)):
            count = wins[mode, n]
            top = 351 - count*24
            fig.bar(x+offset, top, 32, count*24, color)
            fig.text(x+offset+16, top-8, count, 20, color, 'middle', True)
    return fig.render()


def physical():
    rows = read_csv('gui/docs/v4-cycles.csv')
    names = dict(red='빨강', green='초록', yellow='노랑', blue='파랑')
    fig = Figure('V4.2 실물 시험   /   요청부터 복귀 또는 중단까지', 455)
    fig.key(38, 90, '접근 · 파지', TEAL)
    fig.key(234, 90, '인양 · 운반 · 열기', BLUE)
    fig.key(500, 90, '준비 자세 복귀', INK)
    fig.key(742, 90, '접근 전 차단', ORANGE)
    origin, scale = 222, 32
    for tick in range(0, 23, 5):
        x = origin + scale*tick
        fig.bar(x, 115, 1, 290, GRID)
        fig.text(x, 435, f'{tick}초', 18, DIM, 'middle')
    for i, row in enumerate(rows):
        y = 123 + 48*i
        fig.text(38, y+23, names[row['color']], 20, bold=True)
        fig.text(104, y+23, row['start_kst'], 19, DIM)
        blocked = row['status'] == 'blocked'
        keys = ['start_kst', 'end_kst'] if blocked else [
            'start_kst', 'closed_kst', 'opened_kst', 'end_kst']
        times = [datetime.strptime(row[k], '%H:%M:%S') for k in keys]
        colors = [ORANGE] if blocked else [TEAL, BLUE, INK]
        x = origin
        for start, end, color in zip(times, times[1:], colors):
            seconds = int((end-start).total_seconds())
            width = scale*seconds
            fig.bar(x, y, width-1, 32, color)
            fig.text(x+width//2, y+23, f'{seconds}초', 18, '#ffffff', 'middle', True)
            x += width
        label = '이동 전 중단' if blocked else f'{(times[-1]-times[0]).seconds}초'
        fig.text(x+13, y+23, label, 19, ORANGE if blocked else INK, bold=True)
    return fig.render()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='compare without writing')
    args = parser.parse_args()
    for name, draw in [('isaac-completion', simulation), ('v4-cycle', physical)]:
        path = ROOT / 'media' / (name + '.svg')
        svg = draw()
        if args.check:
            if path.read_text(encoding='utf-8') != svg:
                raise SystemExit(f'Figure needs updating: {path.name}')
        else:
            path.write_text(svg, encoding='utf-8')
        print(path.name, 'OK')
