"""Read-only Playwright integration check on the same PC, using the actual study.

Install Playwright only in an isolated test environment. The dashboard itself
does not require it. This script never launches, resumes or stops a job.
"""

import argparse
import math
from pathlib import Path
import json
from playwright.sync_api import expect, sync_playwright

ROOT = Path(__file__).resolve().parents[1]


def stored(name):
    return json.loads((ROOT / name).read_text())


def tablet_and_phone(p):
    for width in (1480, 1120, 815, 510, 390, 320):
        p.set_viewport_size(dict(width=width, height=970))
        p.wait_for_timeout(180)
        assert p.evaluate("document.documentElement.scrollWidth<=innerWidth"), (
            p.url,
            width,
        )
    p.set_viewport_size(dict(width=1480, height=970))


def check_dev(p, b):
    p.locator('[data-split="dev"]').click()
    chosen = b["train"]

    def choose(name):
        key = chosen[name]
        p.locator(f'#studyHeader [data-inspect="{key}"]').click()
        expect(p.locator("#inspectRun")).to_have_value(key)
        p.locator("#traceTick").wait_for()

    choose("7-fixed")
    p.locator("#episodeNumber").fill("1")
    p.locator("#episodeNumber").blur()
    expect(p.locator("#oneCase")).to_contain_text("#1 · 파지 기준 미달")
    choose("7-xy_yaw")
    expect(p.locator("#oneCase")).to_contain_text("#1 · 이송 성공")
    p.locator('[data-sample="144"]').click()
    expect(p.locator("#sampleRead")).to_contain_text("144/672")
    p.locator("#traceTick").focus()
    p.keyboard.press("End")
    expect(p.locator("#sampleRead")).to_contain_text("672/672")
    choose("19-xy")
    p.locator("#nextChanged").click()
    expect(p.locator("#oneCase")).to_contain_text("대각 파지 허용 · 통과")
    choose("42-xy")
    p.locator("#episodeNumber").fill("8")
    p.locator("#episodeNumber").blur()
    expect(p.locator("#oneCase")).to_contain_text("#8 · 파지 기준 미달")
    p.locator("#traceTick").focus()
    p.keyboard.press("End")
    expect(p.locator("#sampleRead")).to_contain_text("148.36 mm")
    choose("42-xy_yaw")
    expect(p.locator("#oneCase")).to_contain_text("#8 · 이송 성공")
    expect(p.locator("#sampleRead")).to_contain_text("28 mm")
    tablet_and_phone(p)
    print("development examples, width comparison and 6 viewport widths OK", flush=True)


def check_test(p, b):
    report = stored("research/placement_summary.json")
    p.locator('[data-split="test"]').click()
    for criterion in ("diagonal", "stable", "original"):
        p.locator("#studyRule").select_option(criterion)
        for i, seed in enumerate(b["plan"]["seeds"]):
            for mode in b["plan"]["labels"]:
                key = b["test"][f"{seed}-{mode}"]
                score = report["gap_analysis"]["rates"][criterion][mode]["by_seed"][i]
                cell = p.locator(f'#studyHeader [data-inspect="{key}"]')
                assert "".join(cell.inner_text().split()) == f"{score}/384", (
                    criterion,
                    seed,
                    mode,
                )
    key = b["test"]["42-xy_yaw"]
    p.locator(f'#studyHeader [data-inspect="{key}"]').click()
    p.locator("#traceTick").wait_for()
    p.locator("#controlTable summary").click()
    expect(p.locator("#controlTable tbody tr")).to_have_count(9)
    for i, method in enumerate(
        [
            "policy",
            "initial",
            "mask_xy",
            "mask_yaw",
            "mask_pose",
            "zero_transfer",
            "zero_release",
            "constant",
            "geometry",
        ]
    ):
        name = "xy_yaw" if method == "policy" else method
        cell = p.locator("#controlTable tbody tr").nth(i).locator("td").last
        assert (
            abs(
                float(cell.inner_text().rstrip("%")) - report["rates"][name]["mean_pct"]
            )
            < 0.051
        )
    p.locator('[data-check-control="mask_yaw"]').click()
    expect(p.locator("#inspectMethod")).to_have_value("mask_yaw")
    p.locator("#traceTick").wait_for()
    data = stored(f"experiments/{key}/result.json")
    for method, record in {"policy": data, **data["diagnostics"]}.items():
        p.locator("#inspectMethod").select_option(method)
        p.locator("#traceTick").wait_for()
        expect(p.locator("#poseSummary")).to_contain_text(
            f"{record['successes']} / 384 성공"
        )
        expect(p.locator("#widthBox")).to_be_visible()
    p.locator("#inspectMethod").select_option("policy")
    p.locator("#traceTick").wait_for()
    p.locator("#episodeNumber").fill("383")
    p.locator("#episodeNumber").blur()
    expect(p.locator("#oneCase")).to_contain_text("#383 ·")
    p.locator("#traceTick").wait_for()
    tablet_and_phone(p)
    print("60 matrix entries, 9 controls and final trace OK", flush=True)


def check_gallery(p, b):
    assert b["gallery"] and b["release"] and b["edges"] and b["response"]
    for name, seconds in (
        ("placement", 340 / 15),
        ("comparison", 170 / 15),
        ("release", 85 / 7.5),
    ):
        p.locator(f'[data-movie="{name}"]').click()
        video = p.locator("#drawer.movieView video")
        video.wait_for()
        for _ in range(70):
            if video.evaluate("v=>v.readyState>=2"):
                break
            p.wait_for_timeout(100)
        duration = video.evaluate("v=>v.duration")
        assert duration is not None and math.isclose(duration, seconds, abs_tol=0.08), (
            name,
            duration,
        )
        video.evaluate("v=>{v.pause();v.currentTime=v.duration*0.84;}")
        for _ in range(60):
            if video.evaluate("v=>!v.seeking&&v.readyState>=2"):
                break
            p.wait_for_timeout(100)
        assert video.evaluate(
            "v=>v.readyState>=2&&v.currentTime/v.duration>0.8&&!v.error"
        )
        p.keyboard.press("Escape")
        expect(p.locator("#drawer")).not_to_be_visible()
    for option in p.locator("#reportName option").all():
        val = option.get_attribute("value")
        p.locator("#reportName").select_option(val)
        href = p.locator("#reportFile").get_attribute("href")
        assert href == f"/research/placement_{val}.csv"
        res = p.request.get(p.url.split("#")[0].rstrip("/") + href)
        assert res.ok and res.body() == (ROOT / href[1:]).read_bytes()
    p.locator("#studyHeader").get_by_role("button", name="가장자리 검증").click()
    expect(p.locator("#detail")).to_contain_text("46개 묶음 검증")
    expect(p.locator('#detail a[href$="/edge_trials.csv"]')).to_be_visible()
    p.keyboard.press("Escape")
    print(
        "all gallery clips, seeks, CSV downloads and perturbation detail OK", flush=True
    )


def check_turn(p):
    report = stored("research/placement_turn.json")
    key = report["id"]
    base = p.url.split("#")[0]
    p.locator("#studyHeader").get_by_role("button", name="360° 회전").click()
    expect(p.locator("#detail")).to_contain_text("78개 묶음 검증")
    expect(p.locator('#detail a[href$="/turn_trials.csv"]')).to_be_visible()
    expect(p.locator("#turnPair")).to_contain_text("#0 ·")
    p.locator("#turnMovie summary").click()
    movie = p.locator("#turnMovie video")
    expect(movie).to_be_visible()
    for _ in range(80):
        if movie.evaluate("v=>v.readyState>=1"):
            break
        p.wait_for_timeout(80)
    assert math.isclose(movie.evaluate("v=>v.duration"), 170 / 7.5, abs_tol=0.08)
    movie.evaluate("v=>{v.currentTime=17}")
    for _ in range(80):
        if movie.evaluate("v=>!v.seeking&&v.readyState>=2"):
            break
        p.wait_for_timeout(80)
    assert movie.evaluate("v=>v.readyState>=2&&!v.error&&v.currentTime>16")
    p.locator("#turnMovie summary").click()
    expect(movie).not_to_be_visible()
    p.locator("#turnLater").click()
    expect(p.locator("#turnNumber")).to_have_value("5")
    expect(p.locator("#turnPair")).to_contain_text("99.03°")
    p.locator("#turnRest").click()
    expect(p.locator("#turnNumber")).to_have_value("14")
    expect(p.locator("#turnPair")).to_contain_text("-19.72°")
    expect(p.locator("#turnPair")).to_contain_text("파지 기준 미달")
    for i, seed in enumerate(report["seeds"]):
        p.locator("#turnSeed").select_option(str(seed))
        expect(p.locator("#turnPair")).to_contain_text(f"시드 {seed} 모델")
        expect(p.locator("#turnNumber")).to_have_value("14")
        resp = p.request.get(base + f"api/turn/{key}/{seed}")
        assert resp.ok
        rows = resp.json()
        assert len(rows) == 384
        for arm, tag in (("raw", "raw"), ("aligned", "xy_yaw")):
            assert (
                sum(r[arm]["outcome"] == "success" for r in rows)
                == report["totals"][tag]["by_seed"][i]
            )
    p.locator("#turnNumber").fill("383")
    p.locator("#turnNumber").blur()
    expect(p.locator("#turnPair")).to_contain_text("#383 ·")
    assert p.request.get(base + f"api/turn/{key}/13").status == 404
    assert p.request.get(base + "api/turn/20261226-142852-15a3ac/7").status == 404
    tablet_and_phone(p)
    p.keyboard.press("Escape")
    expect(p.locator("#drawer")).not_to_be_visible()
    print(
        "360-degree pairs, five seeds, physical trial selection and unsupported requests OK",
        flush=True,
    )


def check_docs(p):
    p.locator('nav a[href="#docs"]').click()
    p.locator("#document h2").first.wait_for()
    names = p.locator("#guide option").evaluate_all(
        "options=>options.map(el=>el.value)"
    )
    for name in names:
        p.locator("#guide").select_option(name)
        expect(p.locator("#document h2").first).to_contain_text(name[:2])
        assert "](.." not in p.locator("#document").inner_text()
    if "12_study.md" in names:
        p.locator("#guide").select_option("12_study.md")
        expect(p.locator("#document h2").first).to_contain_text("12")
        for a in p.locator("#document a[href^='/']").all():
            uri = a.get_attribute("href")
            expect(a).to_be_visible()
            url = p.url.split("#")[0].rstrip("/") + uri
            if uri.endswith(".mp4"):
                resp = p.request.get(url, headers={"Range": "bytes=0-255"})
                assert resp.status == 206 and len(resp.body()) == 256, uri
            else:
                assert p.request.get(url).ok, uri
        videos = {
            a.get_attribute("href")
            for a in p.locator("#document a[href^='/gallery/']").all()
        }
        assert videos == {
            "/gallery/" + name + ".mp4"
            for name in ("placement", "comparison", "release", "turn")
        }
        for image in p.locator("#document img").all():
            image.scroll_into_view_if_needed()
            for _ in range(30):
                if image.evaluate("el=>el.complete&&el.naturalWidth>0"):
                    break
                p.wait_for_timeout(80)
            assert image.evaluate(
                "el=>el.naturalWidth>0&&el.naturalWidth===Number(el.getAttribute('width'))&&el.naturalHeight===Number(el.getAttribute('height'))"
            )
    p.locator("#guide").select_option("01_quickstart.md")
    p.locator('#document a[href="#docs/11"]').first.click()
    expect(p.locator("#guide")).to_have_value("11_placement.md")
    p.go_back()
    expect(p.locator("#guide")).to_have_value("01_quickstart.md")
    print(len(names), "manuals and browser history OK", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8740)
    parser.add_argument("--dev", action="store_true")
    parser.add_argument("--skip-gallery", action="store_true")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Assertions required.")
    url = f"http://127.0.0.1:{args.port}/"
    errors = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        p = browser.new_page(viewport=dict(width=1480, height=970))
        p.set_default_timeout(15000)
        p.on("pageerror", lambda e: errors.append(str(e)))
        p.on(
            "request",
            lambda r: (
                errors.append(r.url)
                if r.method != "GET" or not r.url.startswith(url)
                else None
            ),
        )
        p.goto(url + "#home")
        p.locator('#title a[href="#study"]').click()
        b = p.request.get(url + "api/study").json()
        p.locator("#traceTick").wait_for()
        check_dev(p, b)
        if not args.dev:
            check_test(p, b)
            if not args.skip_gallery:
                check_gallery(p, b)
                assert b.get("turn") and b.get("turn_movie_id")
                check_turn(p)
        check_docs(p)
        browser.close()
    assert not errors, errors


if __name__ == "__main__":
    main()
