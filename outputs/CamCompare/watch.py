import time,subprocess
from pathlib import Path
prev=0
for i in range(350):
 n=len(list(Path().glob('B??.json')))
 if n>prev:
  for p in ('audit.py','report.py'):subprocess.run(['/opt/isaacsim/current/python.sh',p],check=True)
  prev=n
 if n==20:break
 time.sleep(7)
