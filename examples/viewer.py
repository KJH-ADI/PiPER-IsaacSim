"""Offline report for the fixed example. No network requests or control buttons."""
import base64
from pathlib import Path

WORDS = dict(approach="접근", descend="하강", close="닫기", lift="인양", carry="운반",
             open="열기", home="복귀")
STATUS = dict(REPLAY_COMPLETE="7단계 재생 완료", HOLD_GRIP="파지 미확인 · 인양 보류",
              BLOCKED_DEPTH="깊이 누락 · 접근 차단")


def panel(step, i, last, status):
    bars = []
    for j, angle in enumerate(step["q"], 1):
        value = angle / 3.6
        bars.append(f'<div class="joint"><b>J{j}</b><div class="track"><i style="left:{50+min(value,0)}%;'
                    f'width:{abs(value)}%"></i></div><code>{angle:+.2f}°</code></div>')
    move = f'MOVE J · {step["pct"]}%' if step["pct"] else "그리퍼 · 팔 자세 유지"
    note = STATUS[status] if last else "저장된 목표각 · 실측값 아님"
    return (f'<details name="step" {"open" if last else ""}><summary>{i}　{WORDS[step["action"]]}'
            f'<span>{move}</span></summary><section>{"".join(bars)}<small>{note}</small></section></details>')


def render(result):
    data = base64.b64encode((Path(__file__).parent / "sample/rgb.png").read_bytes()).decode()
    p, steps, status = result["point"], result["steps"], result["status"]
    overlay = ""
    caption = "색상만으로는 목표를 만들지 않습니다."
    if p:
        vertices = " ".join(f"{x},{y}" for x, y in p["face"])
        overlay = f'<polygon points="{vertices}" fill="none" stroke="white" stroke-width="1.3"/>'
        caption = ("Green · {votes}/5<br>X {x:.2f} mm　Y {y:.2f} mm<br>회전 {yaw:.1f}°　"
                   "합성 기준 오차 {error:.2f} mm").format(**p)
    hint = "흰 선은 검출한 큐브 윗면입니다." if p else "작업대 깊이를 확인할 수 없습니다."
    cards = "".join(panel(step, i, i == len(steps), status) for i, step in enumerate(steps, 1))
    return """<!doctype html><html lang="ko"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'">
<title>PiPER · 모의 재생</title><style>
*{box-sizing:border-box}body{font:16px/1.6 system-ui,sans-serif;color:#183046;background:#f1f5f7;
margin:auto;padding:5vw;max-width:1100px;word-break:keep-all}header,small{color:#006c67;font-weight:650}
h1{font-size:clamp(23px,4vw,34px);margin:.3em 0}h2{font-size:18px;margin:0 0 14px}
main{display:grid;grid-template-columns:2fr 3fr;gap:18px;align-items:start}
article{background:white;border:1px solid #dce4ec;border-radius:16px;padding:22px}
svg{width:100%;border-radius:10px}details{border-top:1px solid #dce4ec}summary{padding:11px 2px;
font-weight:650;cursor:pointer}summary span{float:right;color:#496374;font-size:14px}
details[open] summary{color:#007269}section{padding:10px;background:#f5f9fb;border-radius:8px}
.joint{display:grid;grid-template-columns:30px 1fr 78px;align-items:center;gap:10px;padding:3px 0}
code{text-align:right}.track{height:9px;background:#dfe9f0;position:relative}.track:before{content:"";
position:absolute;left:50%;height:15px;top:-3px;border-left:1px solid #7994a7}i{position:absolute;height:9px;
background:#008577}small{display:block;margin-top:12px} @media(max-width:700px){main{grid-template-columns:1fr}
article{padding:15px}body{padding:4vw}summary span{font-size:12px}}
</style>""" + f"""<header>PiPER　/　OFFLINE</header><h1>{STATUS[status]}</h1>
<p>합성 영상에서 좌표를 계산하고 예제에 저장된 관절각을 표시합니다. 로봇에 명령을 보내지 않습니다.</p>
<main><article><h2>합성 RGB · 첫 프레임 확대</h2>
<svg viewBox="262 204 220 158" role="img" aria-label="초록 큐브와 검출된 윗면">
<image href="data:image/png;base64,{data}" width="640" height="2400"/>{overlay}</svg>
<p>{caption}</p><small>{hint}</small></article>
<article><h2>저장 자세 · 단계별로 펼쳐 보기</h2>{cards or '관절각 재생을 시작하지 않았습니다.'}</article></main></html>"""
