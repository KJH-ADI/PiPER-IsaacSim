from pathlib import Path
from urllib.parse import quote
root=Path(__file__).resolve().parents[1]
rows=['# 연구 폴더 목록','', '실험 원본과 모델은 로컬 복사본에 있다.']
for sub in ['experiments','outputs','archive/GR00T/outputs','PiPER-Handoff','archive/transfer']:
 rows+=['','## '+sub,'']
 base=root/sub
 if not base.exists():continue
 for d in sorted(base.iterdir()):
  if d.name.startswith('.') or d.name=='__pycache__':continue
  target=next((d/x for x in ['stats.md','README.md','README.txt','results.csv'] if (d/x).is_file()),d)
  rows.append(f'- [{d.name}](../{quote(str(target.relative_to(root)))})')
(root/'docs/INDEX.md').write_text('\n'.join(rows)+'\n')
