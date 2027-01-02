"""Run with saved four-color burst paths. No device access."""
from pathlib import Path
import sys
from core import estimate, np

def replay(file):
    with np.load(file) as a:
        rgb, depth, pose, k = (a[x] for x in ('rgb', 'depth', 'pose', 'k'))
    stats = {}
    p = estimate(rgb, depth, pose, k, depth_first=True, stats=stats)
    assert len(p) == 4 and set(stats['labels']) == {'Green','Blue','Red','Yellow'}, (file, stats)
    assert not stats['pending'] and min(stats['votes']) >= 3 and stats['table_ok']
    return rgb, depth, pose, k

if __name__ == '__main__':
    if not sys.argv[1:]:
        sys.exit('Pass one or more four-color RGB-D .npz files')
    for path in sys.argv[1:]:
        rgb, depth, pose, k = replay(Path(path))
    for missing in (np.zeros_like(depth), np.concatenate([depth[:2], np.zeros_like(depth[2:])])):
        assert not len(estimate(rgb, missing, pose, k, depth_first=True, stats={}))
    print('PASS four colors', len(sys.argv)-1, 'bursts, missing depth rejected')
