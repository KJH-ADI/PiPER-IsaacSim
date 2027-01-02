from bus_probe import Probe, listeners
from pathlib import Path
from tempfile import TemporaryDirectory
p=Probe()
def test(t,tx=10,n=1,locked=False,expected=None,command=-10,valid=True):
    return p.assess(t,tx,n,locked,expected,command,valid)
assert test(0) and not test(3)
assert test(4,11) and test(5,11) and not test(8,11)
assert test(9,n=2) and test(10,n=0)
assert test(11,locked=True) and test(12,valid=False)
assert test(13,command=12) and test(14,expected=11)
assert test(15) and not test(18,11,expected=11)
with TemporaryDirectory() as d:
    root=Path(d)
    for name in ('all','eff','err','fil','inv','sff'):
        (root/('rcvlist_'+name)).write_text('(any: no entry)\n(can0: no entry)\ncan1 000 00000000 0 0 123 raw\n')
    f=root/'rcvlist_all'
    f.write_text('(any: no entry)\ncan0 000 00000000 0 0 123 raw\n')
    assert listeners(root)==1
    f.write_text('any 000 00000000 0 0 123 raw\ncan0 000 00000000 0 0 123 raw\n')
    assert listeners(root)==2
print('PASS passive occupancy')
