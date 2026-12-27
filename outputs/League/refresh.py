from pathlib import Path
import time,subprocess
prev=-1
for _ in range(620):
 n=len(list(Path().glob('E??.json')))
 if n!=prev:
  if n:subprocess.run(['/opt/isaacsim/current/python.sh','audit_new.py'],check=True)
  subprocess.run(['python3','report.py'],check=True)
  prev=n
 if n==18:break
 time.sleep(10)
