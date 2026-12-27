import argparse, datetime, pathlib, re, subprocess
p=argparse.ArgumentParser()
p.add_argument("name")
args=p.parse_args()
if not re.fullmatch(r'[a-zA-Z0-9가-힣_-]{1,64}',args.name): p.error("이름은 한글, 영문, 숫자, _, -로 작성하세요.")
root=pathlib.Path(__file__).resolve().parents[1]
now=datetime.datetime.now().astimezone()
dest=root/'experiments'/(now.strftime('%Y%m%d-%H%M%S_')+args.name)
commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip()
dirty=bool(subprocess.check_output(['git','status','--porcelain'],cwd=root))
dest.mkdir(parents=True,exist_ok=False)
(dest/'README.md').write_text(f"# {args.name}\n\n{now.isoformat()} · {commit} · 미커밋 변경 {dirty}\n\n## 목적\n\n## 환경과 코드 · 시드 · 모델\n\n## 실행 위치와 명령\n\n## 판정 기준\n\n## 결과와 실패 원인\n\n## 다음 단계\n")
print(dest)
