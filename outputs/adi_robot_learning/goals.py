"""Narrow Korean task vocabulary. Outputs only a supported simulation preset."""

import re

EXAMPLES = [
    "가상 관절과 카메라 확인",
    "큐브를 트레이로 옮겨 줘",
    "큐브 들어 올리기 학습",
    "큐브 들기 보상 자동 비교",
    "큐브 들기 학습률 비교",
    "무작위 큐브 트레이 이송 학습",
]


def plan(text):
    if not isinstance(text, str) or not 1 <= len(text.strip()) <= 120:
        raise ValueError("작업 목표는 1~120자로 작성하세요.")
    query = re.sub(r"[\s.?!]+", "", text.casefold())
    if re.search(
        "실물|실제|하드웨어|전송|배포|모터|전원|can|real|다층|여러|두개|디팔레|하지마|말아|취소|종료|중지|삭제|[0-9]",
        query,
    ):
        raise ValueError(
            "가상 PiPER의 단일 큐브만 지원합니다. 수치와 실행 여부는 설정 화면에서 지정하세요."
        )
    pick = re.search("트레이|옮기|옮겨|이송|운반|배치|place", query)
    lift = re.search("큐브|들기|들어|파지|집기|잡기|lift|cube", query)
    opt = re.search("자동|비교|탐색|autorl|최적화", query)
    learn = re.search("학습|ppo|보상|강화", query)
    if (
        (pick or lift or "상자" in query)
        and re.search("물성|마찰|크기|색상|질량|무게|기하제어|파지실패", query)
        and not re.search("autorl|보상|학습률", query)
    ):
        action = (
            "guard"
            if "파지실패" in query
            else "compare"
            if "비교" in query
            else "train"
        )
        return dict(mode="domain", action=action, goal=text.strip())
    patch = {}
    if pick and not (learn or opt):
        mode = "pick"
    elif pick and learn and not re.search("autorl|학습률|보상", query):
        mode = "train"
        variation = "xy_yaw"
        if "고정" in query:
            variation = "fixed"
        elif "위치만" in query:
            variation = "xy"
        elif "방향만" in query or "각도만" in query:
            variation = "yaw"
        patch.update(task="place", randomization=variation, envs=128, iterations=40)
    elif not pick and lift:
        if "학습률" in query and "보상" in query:
            raise ValueError("보상과 학습률은 한 번에 한 종류만 탐색합니다.")
        mode = "autorl" if opt or "학습률" in query or "보상" in query else "train"
        if mode == "autorl":
            patch["search"] = "lr" if "학습률" in query else "reward"
        else:
            patch.update(task="lift", envs=32)
    elif not (pick or learn or opt) and re.search(
        "관절|카메라|장면|초기화|그리퍼|scene", query
    ):
        mode = "scene"
    else:
        raise ValueError("지원하는 목표를 입력하세요. 예) " + " / ".join(EXAMPLES))
    return dict(mode=mode, goal=text.strip(), **patch)
