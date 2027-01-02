"""Offline review of one or more V3 raw joint CSV files."""
import csv
import struct
import sys

def review(path):
    count = positive = run = longest = gaps = 0
    peak = previous = None
    with open(path, encoding="ascii") as stream:
        for row in csv.DictReader(stream):
            seq = int(row["seq"])
            if previous is not None and seq != previous + 1:
                gaps += 1
                run = 0
            previous = seq
            if int(row["can_id"], 16) != 0x2A6:
                continue
            value, _ = struct.unpack(">ii", bytes.fromhex(row["raw_hex"]))
            if row["axis_a"] != "J3" or value != int(row["mdeg_a"]):
                raise ValueError(f"{path} seq {seq} J3 원본 불일치")
            count += 1
            peak = value if peak is None else max(peak, value)
            positive += value > 0
            run = run + 1 if value > 0 else 0
            longest = max(longest, run)
    if not count:
        raise ValueError(f"{path} J3 표본 없음")
    print(f"{path} J3 최대 {peak/1000:+.3f}° · 양수 {positive}/{count} · "
          f"최장 연속 {longest}개 · 순번 불연속 {gaps}회")

if __name__ == "__main__":
    if not sys.argv[1:]:
        sys.exit("python3 scripts/review_j3.py logs/feedback_*.csv")
    for filename in sys.argv[1:]:
        review(filename)
