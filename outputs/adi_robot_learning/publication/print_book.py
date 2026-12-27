"""Print the composed local HTML through a Playwright Chromium installation."""

from pathlib import Path
import argparse
import json

from playwright.sync_api import sync_playwright

def render(html, output, measure=False):
    html=html.resolve()
    with sync_playwright() as pw:
        browser=pw.chromium.launch(headless=True)
        page=browser.new_page(viewport={"width":794,"height":1123}, locale="ko-KR")
        err=[]
        page.on("pageerror",lambda e:err.append(str(e)))
        page.emulate_media(media="print")
        page.goto(html.as_uri(),wait_until="load")
        page.wait_for_function("window.manual && !window.manual.busy")
        info=page.evaluate("window.manual")
        out=output.with_suffix(".json")
        out.write_text(json.dumps(info,ensure_ascii=False,indent=2))
        pages=info["pages"]
        print(len(pages),"pages", len(page.locator("img").all()),"pictures")
        print("Gaps (px)",[(p["n"],p["remain"]) for p in pages if "remain" in p and (p["remain"]>312 or p["tag"]=="연구 요약")])
        print("Warnings",err+info["faults"])
        if err or info["faults"]:raise ValueError("Layout verification failed")
        if not measure:
            page.pdf(path=output,format="A4",prefer_css_page_size=True,print_background=True,tagged=True,outline=True)
        browser.close()

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("html",type=Path)
    ap.add_argument("output",type=Path)
    ap.add_argument("--measure",action="store_true")
    opt=ap.parse_args()
    render(opt.html,opt.output,opt.measure)
