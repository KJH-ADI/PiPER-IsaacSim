"""End-to-end local viewer test. It intercepts every launch and never starts a GPU job."""

import argparse
import csv
import json
from pathlib import Path
from playwright.sync_api import sync_playwright, expect

ROOT = Path(__file__).resolve().parents[1]
BASE = "http://127.0.0.1:8740/"


def load(path):
    return json.loads((ROOT / path).read_text())


def record(key, file="result.json"):
    return load(f"experiments/{key}/{file}")


def responsive(p):
    for w in [1480, 1110, 820, 500, 390, 320]:
        p.set_viewport_size(dict(width=w, height=950))
        assert p.evaluate(
            "document.documentElement.scrollWidth <= window.innerWidth"
        ), (p.url, w)
    p.set_viewport_size(dict(width=1480, height=950))


def go(p, part):
    p.goto(BASE + "#" + part)
    p.locator("#dShell").wait_for()
    expect(p.locator("#dError")).to_be_empty()


def form(p, requests):
    sysinfo = p.request.get(BASE + "api/state").json()
    source = load("experiments/studies/domain.json")["train"]["42-mixed"]
    p.goto(BASE)
    p.locator("#goalText").fill("큐브 질량과 상자 크기 비교")
    p.locator("#goalForm button").click()
    expect(p.locator("#dAction")).to_have_value("compare")
    expect(p.locator("#dSource")).to_have_value(source)
    expect(p.locator("#dRange")).to_contain_text("30~50 mm")
    responsive(p)
    p.locator("#dAction").select_option("train")
    p.locator("#dProfile").select_option("stress")
    expect(p.locator("#dRange")).to_contain_text("28~52 mm")
    p.locator("#dVariant").select_option("nominal")
    expect(p.locator("#dRange")).to_contain_text("40 mm")
    expect(p.locator("#dCost")).to_contain_text("6,240")
    if not sysinfo["active"]:

        def payload():
            with p.expect_response("**/api/domain/run") as response:
                p.locator("#dStart").click()
            assert response.value.status == 202
            expect(p.locator("#dStart")).to_be_enabled()
            return requests[-1]

        p.locator("#dForm [name=seed]").fill("379006")
        assert payload() == dict(
            action="train",
            profile="stress",
            variant="nominal",
            seed=379006,
            envs=128,
            iterations=65,
            lr=0.003,
        )
        p.locator("#dAction").select_option("compare")
        p.locator("#dSource").select_option(source)
        p.locator("#dForm [name=batches]").fill("2")
        assert payload() == dict(
            action="compare",
            profile="stress",
            seed=379006,
            envs=128,
            source=source,
            batches=2,
        )
        p.locator("#dAction").select_option("guard")
        expect(p.locator("#dCost")).to_contain_text("3,072")
        assert payload() == dict(
            action="guard", profile="stress", seed=379006, envs=128, source=source
        )
        p.locator("#dAction").select_option("pilot")
        assert payload() == dict(
            action="pilot", profile="stress", seed=379006, envs=128
        )
        p.locator("#dAction").select_option("resume")
        p.locator("#dSource").select_option(source)
        p.locator("#dStepsWrap input").fill("4")
        assert payload() == dict(action="resume", source=source, iterations=4)
    else:
        expect(p.locator("#dStart")).to_be_disabled()
    go(p, "domain/" + source + "/0/3")
    expect(p.locator("#dOutcome")).to_contain_text("#3")
    p.locator("#dLink button").click()
    expect(p.locator("#drawer")).to_be_visible()
    p.locator("#drawer [data-dom-resume]").click()
    expect(p.locator("#dAction")).to_have_value("resume")
    expect(p.locator("#dSource")).to_have_value(source)
    print("Form and resume controls OK", len(requests), "intercepted launches")


def inspector(p):
    tag = "domain/20261226-151440-f86f18"
    go(p, tag + "/0/2")
    expect(p.locator("#dOutcome")).to_contain_text("외부 접촉")
    expect(p.locator("#dOutcome")).to_contain_text("상자 안 정착")
    responsive(p)
    p.locator("#dPair").click()
    expect(p.locator("#dOutcome")).to_contain_text("고정 PPO")
    expect(p).to_have_url(BASE + "#" + tag + "/1/2")
    p.locator("#dNextAbort").click()
    expect(p).to_have_url(BASE + "#" + tag + "/1/3")
    expect(p.locator("#dOutcome")).to_contain_text("운반 시작 전 차단")
    expect(p.locator("#dClock")).to_contain_text("162/672")
    p.locator("#dPlay").click()
    p.wait_for_timeout(400)
    p.locator("#dPlay").click()
    assert int(p.locator("#dTick").input_value()) > 162
    p.locator("#dTick").press("End")
    expect(p.locator("#dClock")).to_contain_text("672/672")
    p.locator("#dTrace svg").click(position={"x": 20, "y": 15})
    assert int(p.locator("#dTick").input_value()) < 40
    p.locator("#dSteps button.dStopLabel").click()
    expect(p.locator("#dClock")).to_contain_text("162/672")
    p.locator("#dPair").click()
    expect(p.locator("#dOutcome")).to_contain_text("기하 제어")
    expect(p.locator("#dError")).to_be_empty()
    for suffix in ["999", "0/999", "1/999"]:
        assert p.request.get(BASE + "api/" + tag + "/" + suffix).status == 404
    print("Episode scrub, stop, pairing, URL and invalid indices OK")


def boards(p, book):
    info = load("research/domain_summary.json")
    with (ROOT / "research/domain_scenes.csv").open(encoding="utf-8-sig") as f:
        scenes = list(csv.DictReader(f))
    for part in ["primary", "stress", "faults", "factorial", "camera"]:
        go(p, "domain/" + part)
        expect(p.locator("#dBoard")).to_contain_text("검증 완료")
        active = p.locator("#dBoard .dProfiles [aria-current]")
        expect(active).to_have_attribute("href", "#domain/" + part)
        responsive(p)
        if part != "faults":
            for method in ["geometry", "ppo"]:
                v = info["panels"][part]["methods"][method]
                expect(p.locator("#dBoard")).to_contain_text(
                    f"{v['successes']:,}/{v['episodes']:,}"
                )
        if part in ("primary", "stress"):
            p.locator("#dSearch>summary").click()
            n = len([s for s in scenes if s["part"] == part])
            expect(p.locator("#dSubstats")).to_contain_text(f"{n:,}개 장면")
            p.locator("#dLater").click()
            expect(p.locator("#dSubtable")).to_contain_text("9~16")
            p.locator("#dEarlier").click()
            p.locator("#dFilter select[name=pair]").select_option("same")
            p.locator(".dIntervals>summary").click()
            p.locator("#dFilter input[name=min0]").fill("38")
            selected = [
                s
                for s in scenes
                if s["part"] == part
                and s["same_color"] == "1"
                and float(s["side_mm"]) >= 38
            ]
            expect(p.locator("#dSubstats")).to_contain_text(f"{len(selected)}개 장면")
            visible = p.locator("#dSubtable a").first
            assert (selected[0]["id"] + "/") in visible.get_attribute("href")
            responsive(p)
            p.locator("#dFilter select[name=cube]").select_option("0")
            p.locator("#dFilter select[name=tray]").select_option("1")
            expect(p.locator("#dSubstats")).to_contain_text("없습니다")
            p.locator("#dFilter button[type=reset]").click()
            expect(p.locator("#dSubstats")).to_contain_text(f"{n:,}개 장면")
        elif part == "camera":
            for i in range(2):
                image = p.locator(".dCamera img").nth(i)
                expect(image).to_be_visible()
                image.evaluate("i=>i.decode()")
                assert image.evaluate("i=>i.naturalWidth===800")
            p.locator("#dBoard tbody a").first.click()
            expect(p.locator("#dSwatch")).to_contain_text("깊이로 추정")
            p.locator("#dGaze").click()
            expect(p.locator("#dSwatch")).to_contain_text("정확한 초기 상태 사용")
            p.locator("#dGaze").click()
            expect(p.locator("#dSwatch")).to_contain_text("깊이로 추정")
            p.locator("#dTwin").click()
            expect(p.locator("#dOutcome")).to_contain_text("#1")
            p.locator("#dPair").click()
            expect(p.locator("#dOutcome")).to_contain_text("기하 제어")
            expect(p.locator("#dIndex")).to_have_value("1")
            responsive(p)
        elif part == "faults":
            key = next(iter(book["faults"].values()))
            index = next(
                i
                for i, g in enumerate(record(key)["groups"])
                if g["fault"] == "miss" and g["guard"] and g["method"] == "geometry"
            )
            go(p, f"domain/{key}/{index}/2")
            expect(p.locator("#dOutcome")).to_contain_text("파지 미확인")
            p.locator("#dPair").click()
            expect(p.locator("#dOutcome")).to_contain_text("빈손 출발")
            p.locator("#dPair").click()
            expect(p.locator("#dOutcome")).to_contain_text("운반 시작 전 차단")
        expect(p.locator("#dError")).to_be_empty()
    print("All report panels, filtered counts and paired conditions OK")


def supplements(p, full):
    summary = p.request.get(BASE + "api/domain").json()
    if full:
        assert all(summary[n] for n in ("transfer", "exchange", "bias", "optics"))
    if summary.get("bias"):
        go(p, "domain/faults")
        p.locator("#dExtras tbody a", has_text="25 mm").first.click()
        expect(p.locator("#dOutcome")).to_contain_text("25 mm 추가")
        expect(p.locator("#dOutcome")).to_contain_text("운반 시작 전 차단")
        p.locator("#dGuard").click()
        expect(p.locator("#dOutcome")).to_contain_text("빈손 출발")
        p.locator("#dGuard").click()
        expect(p.locator("#dOutcome")).to_contain_text("운반 시작 전 차단")
        p.locator("#dSwatch img").evaluate("img=>img.decode()")
        p.locator("#dDecisions summary").click()
        expect(p.locator("#dDecisions")).to_contain_text("실행 차단")
        responsive(p)
        print("Measured offset and interlock controls OK")
    if summary.get("optics"):
        go(p, "domain/camera")
        expect(p.locator("#dOptics")).to_contain_text("640장")
        expect(p.locator("#dOpticalImages img")).to_have_count(5)
        expect(p.locator("#dPhotoPrev")).to_be_disabled()
        p.locator("#dPhotoNext").click()
        expect(p.locator("#dOpticalPair")).to_have_value("2")
        p.locator("#dOpticalPair").fill("128")
        p.locator("#dOpticalPair").press("Tab")
        expect(p.locator("#dPhotoNext")).to_be_disabled()
        for j, image in enumerate(p.locator("#dOpticalImages img").all()):
            assert image.get_attribute("src").endswith(f"rgb_{315 + j:03}.png")
            image.evaluate("img=>img.decode()")
            assert image.evaluate("img=>img.naturalWidth===800")
        responsive(p)
        p.locator("#dLight a").click()
        expect(p.locator("#dOutcome")).to_contain_text("#126")
        expect(p.locator("#dSwatch")).to_contain_text("깊이로 추정")
        print("All five color variants and reference link OK")
    for name, family, other in [
        ("transfer", "stress", "standard"),
        ("exchange", "stress", "stress_open_standard"),
    ]:
        if not summary.get(name):
            continue
        exp = summary[name]
        item = next(v for k, v in exp["runs"].items() if k.endswith("-stress"))
        groups = record(item)["groups"]

        def model(t):
            return next(
                i for i, g in enumerate(groups) if g["family"] == t and g["seed"] == 42
            )

        go(p, "domain/stress")
        box = p.locator("#dExchange") if name == "exchange" else p.locator("#dExtras")
        expect(box).to_contain_text(
            f"{exp['results']['stress'][family]['successes']:,}/2,560"
        )
        responsive(p)
        go(p, f"domain/{item}/{model(family)}/2")
        p.locator("#dTrainSwap").click()
        expect(p).to_have_url(BASE + f"#domain/{item}/{model(other)}/2")
        expect(p.locator("#dIndex")).to_have_value("2")
        p.locator("#dTrainSwap").click()
        expect(p).to_have_url(BASE + f"#domain/{item}/{model(family)}/2")
        print(name, "paired switch OK")


def media_and_docs(p):
    for part, name in [("primary", "domain"), ("faults", "interlock")]:
        go(p, "domain/" + part)
        v = p.locator("#dExtras video")
        expect(v).to_have_attribute("src", "/gallery/" + name + ".mp4")
        v.evaluate(
            "async v=>{v.muted=true;await v.play();v.currentTime=v.duration*.55}"
        )
        p.wait_for_timeout(350)
        assert v.evaluate("v=>v.readyState>=2 && v.currentTime>1 && !v.error")
    for num in ["13", "14"]:
        p.goto(BASE + "#docs/" + num)
        expect(p.locator("#document h2").first).to_contain_text(num)
        assert "](" not in p.locator("#document").inner_text()
        for elem in p.locator('#document a[href^="/"]').all():
            uri = elem.get_attribute("href")
            res = p.request.get(
                BASE.rstrip("/") + uri,
                headers={"Range": "bytes=0-255"} if uri.endswith(".mp4") else None,
            )
            assert res.ok, uri
        responsive(p)
    print("Movies, downloads, manual and 320–1480 px layout OK")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--forms", action="store_true")
    parser.add_argument("--skip-media", action="store_true")
    args = parser.parse_args()
    held = []
    errors = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 1480, "height": 950})
        page.set_default_timeout(12000)

        def catch(route):
            held.append(route.request.post_data_json)
            route.fulfill(status=202, json=dict(id="intercepted-before-launch"))

        page.route("**/api/domain/run", catch)
        page.route("**/api/domain/movie", catch)
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on(
            "console", lambda m: errors.append(m.text) if m.type == "error" else None
        )
        form(page, held)
        inspector(page)
        if not args.forms:
            boards(page, load("experiments/studies/domain.json"))
            supplements(page, not args.skip_media)
            if not args.skip_media:
                media_and_docs(page)
        browser.close()
    assert not errors, errors
    print("OK")


if __name__ == "__main__":
    main()
