from unittest.mock import patch
import numpy as np
import verify_pose as v
from core import HOME, LIMITS

def check(mm, reference=None):
    offsets = iter([0]*9 + [mm])
    def detect(*args, stats, **kwargs):
        stats.update(labels=["Green"], bias=None, table_ok=True, votes=[5],
                     pending=[], inside=[True])
        return np.array([[.43, next(offsets)/1000, 0.]])
    with patch.object(v, "estimate", detect), patch.object(v, "bin_check", return_value=None), \
         patch.object(v, "compute", side_effect=RuntimeError("offline")):
        return v.measure([((None,)*4, HOME)]*10, LIMITS, reference)

r = check(5, [430,-10])
assert r["deviation_ok"] and r["max_absolute_error_mm"] == 15
assert "5 mm 이하 · 충족" in v.summary(r)
assert not check(5.001)["deviation_ok"]
assert "절대 오차 미확인" in v.summary(check(.706))
print("PASS repeatability and independent reference")

def retry_case(votes, offsets):
    readings = iter(zip(votes, offsets))
    frame = ((None,)*4, HOME)
    def detect(*args, stats, **kw):
        vote, dx = next(readings, (5,0))
        stats.update(labels=["Green"], bias=.1, table_ok=True, votes=[vote],
                     pending=[], inside=[True])
        return np.array([[.43, dx/1000, 0.]])
    with patch.object(v, "estimate", detect), patch.object(v, "bin_check", return_value=None), \
         patch.object(v, "compute", side_effect=RuntimeError("offline")):
        return v.measure([frame]*10, LIMITS, [430,0], retry=lambda i,n: frame)

r = retry_case([3,5],[0,0])
assert len(r["retries"]) == 1 and r["reasons"] == ["offline"]
r = retry_case([3,3,3],[0,0,0])
assert len(r["retries"]) == 2 and "4장 미만" in r["reasons"][0]
r = retry_case([3,5],[6,0])
assert "대상" in r["reasons"][0] and r["max_absolute_error_mm"] == 6
print("PASS retry, retry cap, moved cube, retained original error")
