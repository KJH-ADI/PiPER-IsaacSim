"""Static verification. No device commands or persistent calibration changes."""
import json
import time
import numpy as np
from core import compute, estimate, tcp, MAX_CUBE_YAW, yaw_distance
from piper_a.settings import HOME

MAX_DEVIATION_MM = 5.0


def bin_check(rgb, pose, k):
    """Compare the visible white bin silhouette to V3's nominal outer corners."""
    import cv2
    from core import GEO
    # Back rim and front bottom. The front left rim is clipped in this view.
    model = GEO[3] + np.array([[x,y,z] for x,z in ((.072,.05),(-.072,0))
                              for y in (.0465,-.0465)])
    camera = (model-pose[:3,3]) @ pose[:3,:3]
    if np.any(camera[:,2] <= 0):
        return None
    uv = camera[:,:2]/camera[:,2:] * k[:2]+k[2:]
    mask = np.uint8((rgb[-1].min(axis=2)>125) & (rgb[-1,:,:,2]>165))
    contours = cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]
    for contour in sorted(contours, key=cv2.contourArea, reverse=True):
        if not 17000 < cv2.contourArea(contour) < 50000:
            continue
        corners = cv2.approxPolyDP(contour,4,True).reshape(-1,2)
        dist = np.linalg.norm(uv[:,None]-corners,axis=2)
        ids = dist.argmin(axis=1)
        if len(set(ids))!=4 or np.max(dist.min(axis=1))>25:
            continue
        seen = corners[ids]
        if np.any(seen<=1) or np.any(seen>=[638,478]):
            continue
        rays = np.c_[(seen-k[2:])/k[:2],np.ones(4)] @ pose[:3,:3].T
        xyz = pose[:3,3] + rays*((model[:,2:]-pose[2,3])/rays[:,2:])
        return dict(image_px=seen.tolist(), expected_px=uv.tolist(),
                    delta_xy_mm=((xyz-model)[:,:2]*1000).tolist())
    return None


def approach_check(current, goal, limits):
    from piper_a.checks import validate, bin_walls, scene
    from piper_a.settings import OPEN_MM, Z, SIDE
    target = np.round(goal,3)
    validate([current,target],limits,opening=OPEN_MM)
    samples = np.linspace(current,target,421)
    gap,z = scene.check(current,target,samples=samples,walls=bin_walls(),
                        half_width=OPEN_MM/2000)
    margin = np.minimum(samples-limits[:,0],limits[:,1]-samples).min(axis=0)
    return dict(samples=len(samples), target_deg=target.tolist(),
                limit_margin_deg=margin.tolist(), link_gap_mm=float(gap*1000),
                table_gap_mm=float((z-(Z-SIDE/2))*1000))


def measure(frames, limits, reference=None, *, retry=None):
    rows, retries, retry_errors = [], [], []
    def observe(data, q):
        stats = {}
        points = estimate(*data, depth_first=True, stats=stats)
        row = dict(q_deg=q.tolist(), labels=stats["labels"], bias=stats["bias"],
                   table_ok=stats["table_ok"], votes=stats["votes"], pending=stats["pending"])
        if len(points)==1 and not stats["pending"] and stats["inside"] == [True]:
            row.update(xy_mm=(points[0,:2]*1000).tolist(), yaw_deg=float(points[0,2]))
        row["bin"] = bin_check(data[0],data[2],data[3])
        return row
    for index, (data, q) in enumerate(frames, 1):
        row = observe(data, q)
        for attempt in (1, 2):
            if retry is None or "xy_mm" not in row or row["votes"] != [3]:
                break
            retries.append(dict(round=index, attempt=attempt, sample=row))
            previous = row
            row = observe(*retry(index, attempt))
            if ("xy_mm" not in row or row["labels"] != previous["labels"]
                    or not previous["table_ok"] or not row["table_ok"]
                    or (row["bias"] is None) != (previous["bias"] is None)
                    or np.linalg.norm(np.subtract(row["xy_mm"],previous["xy_mm"])) > 2
                    or yaw_distance(row["yaw_deg"], previous["yaw_deg"]) > 3):
                retry_errors.append(f"{index}회차 재촬영 중 대상 또는 깊이 변경")
                break
        rows.append(row)
    valid = [r for r in rows if "xy_mm" in r]
    report = dict(limits=limits.tolist(), samples=rows, valid=len(valid), reference_mm=reference, reasons=retry_errors, retries=retries)
    reasons = report["reasons"]
    bins = [r["bin"]["delta_xy_mm"] for r in rows if r["bin"]]
    report["bin_observations"] = len(bins)
    if len(bins) >= 3:
        delta = np.median(bins,axis=0)
        report["bin_corner_distance_mm"] = np.linalg.norm(delta,axis=1).tolist()
    if len(valid) != len(rows):
        reasons.append("단일 큐브 좌표 미확정 회차 있음")
    report["depth_corrected"] = any(r["bias"] is not None for r in rows)
    if len(rows) != 10 or not all(r["table_ok"] for r in rows):
        reasons.append("작업대가 확인된 10회 측정 필요")
    if len({r["bias"] is not None for r in rows}) > 1:
        reasons.append("깊이 보정 상태 변화")
    if any(r["labels"] not in (["Green"], ["Red"], ["Yellow"], ["Blue"]) for r in rows):
        reasons.append("색상 확인 필요")
    if reference is None:
        reasons.append("독립 실측 기준 없음 · 절대 오차 미확인")
    if len(valid)<3 or len({r["labels"][0] for r in valid})!=1:
        reasons.append("동일 색상 3회 이상 필요")
        return report
    xy = np.array([r["xy_mm"] for r in valid])
    center = np.median(xy,axis=0)
    # Include superseded observations in error bounds, not in the ten votes.
    observed = valid + [item["sample"] for item in retries]
    all_xy = np.array([r["xy_mm"] for r in observed])
    spread = np.linalg.norm(all_xy-center,axis=1).max()
    yaw = np.array([r["yaw_deg"] for r in valid])
    ref = np.angle(np.exp(4j*np.deg2rad(yaw)).mean(),deg=True)/4
    angle = float((ref+np.median((yaw-ref+45)%90-45)+45)%90-45)
    report.update(center_mm=center.tolist(), yaw_deg=angle, max_deviation_mm=float(spread),
                  yaw_span_deg=float(np.ptp((yaw-ref+45)%90-45)))
    all_yaw = np.array([r["yaw_deg"] for r in observed])
    report["yaw_span_deg"] = float(np.ptp((all_yaw-ref+45)%90-45))
    if not np.all(np.abs(all_yaw) <= MAX_CUBE_YAW):
        reasons.append(f"회전 ±{MAX_CUBE_YAW:g}° 초과")
    if any(r["votes"][0]<4 for r in valid):
        reasons.append("5장 중 4장 미만 인식 회차 있음")
    if reference is not None:
        report["error_mm"] = float(np.linalg.norm(center-reference))
        report["max_absolute_error_mm"] = float(np.linalg.norm(all_xy-reference, axis=1).max())
        if not report["max_absolute_error_mm"] <= MAX_DEVIATION_MM:
            reasons.append("실측 기준 최대 위치 오차 5 mm 초과")
    report["deviation_limit_mm"] = MAX_DEVIATION_MM
    report["deviation_ok"] = bool(spread <= MAX_DEVIATION_MM)
    if not report["deviation_ok"]:
        reasons.append(f"반복 위치 편차 {MAX_DEVIATION_MM:g} mm 초과")
    if report["yaw_span_deg"] > 6:
        reasons.append("회전 변화 6° 초과")
    if not report["deviation_ok"] or report["yaw_span_deg"] > 6:
        return report
    try:
        target = center if reference is None else np.asarray(reference, float)
        report["target_xy_mm"] = target.tolist()
        poses, _, _ = compute(np.r_[target/1000,angle],limits)
        current = np.array(rows[-1]["q_deg"])
        report["home_delta_deg"] = (current-HOME).tolist()
        report["target_deg"] = {key:q.tolist() for key,q in poses.items()}
        report["approach_delta_deg"] = (poses["above_pick"]-current).tolist()
        report["approach_model"] = approach_check(current,poses["above_pick"],limits)
        report["fk_xy_residual_mm"] = float(np.linalg.norm(tcp(poses["pick"])[:2]*1000-target))
    except (ValueError,RuntimeError) as exc:
        reasons.append(str(exc))
    return report


def summary(report):
    lines = [f"단일 큐브 3D 인식   {report['valid']} / {len(report['samples'])}회"]
    lines.append(f"인식 부족 자동 재촬영   {len(report.get('retries', []))}회")
    if "center_mm" in report:
        x,y = report["center_mm"]
        lines += [f"중앙값   X {x:.2f}   Y {y:.2f} mm   회전 {report['yaw_deg']:+.1f}°",
                  f"중앙값에서 최대 편차   {report['max_deviation_mm']:.2f} mm"]
    if "deviation_ok" in report:
        verdict = "충족" if report["deviation_ok"] else "초과"
        lines.append(f"반복 편차 기준   {report['deviation_limit_mm']:g} mm 이하 · {verdict}")
    if "max_absolute_error_mm" in report:
        lines.append(f"독립 실측 기준 최대 위치 오차   {report['max_absolute_error_mm']:.2f} mm")
    if report.get("depth_corrected"):
        lines.append("깊이 보정 적용 · 해당 위치에서만 검증")
    if report.get("reference_mm") is not None:
        x, y = report["reference_mm"]
        lines.append(f"독립 실측 목표 X {x:.2f}  Y {y:.2f} mm")
    if "error_mm" in report:
        lines.append(f"중앙값과 독립 실측값의 거리   {report['error_mm']:.2f} mm")
    if "bin_corner_distance_mm" in report:
        lines.append("상자 모델 대비 모서리 차이 (mm)   "+"  ".join(f"{n:.1f}" for n in report["bin_corner_distance_mm"]))
    else:
        lines.append("상자 모서리 비교 불가")
    if "limit_source" in report:
        lines.append("관절 제한 기준 · "+report["limit_source"])
    if "approach_model" in report:
        test = report["approach_model"]
        lines.append(f"접근 경로 모델 {test['samples']}점 · 링크 간 최소 {test['link_gap_mm']:.1f} mm · 작업대까지 최소 {test['table_gap_mm']:.1f} mm")
        edge = [f"J{i}" for i,v in enumerate(test["limit_margin_deg"],1) if v < .001]
        if edge:
            lines.append("모델 경로가 관절 한계에 닿음 · "+", ".join(edge))
    if "target_deg" in report:
        lines.append("목표 자세 4개 계산 완료 · 실제 이동 없음")
        lines.append("접근 목표 − 현재 관절각 (°)\n"+"  ".join(f"{v:+.2f}" for v in report["approach_delta_deg"]))
    return "\n".join(lines+report["reasons"])


def save_report(report, folder):
    path = folder / f"verify_{time.time_ns()}.json"
    path.write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False))
    return path
