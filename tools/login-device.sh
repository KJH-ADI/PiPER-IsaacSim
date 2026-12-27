#!/bin/bash
set -eu
umask 077
export GH_CONFIG_DIR="$HOME/.config/piper-isaacsim/gh"
unset GH_TOKEN GITHUB_TOKEN GH_HOST
gh="$HOME/.local/share/piper-isaacsim/bin/gh"
echo "PiPER-IsaacSim | KJH-ADI 전용 GitHub 연결"
echo "로그인한 크롬에서 https://github.com/login/device 를 연 뒤, 이 창에 표시된 코드를 입력하고 GitHub CLI를 승인하세요."
echo "완료될 때까지 이 창을 닫지 마세요."
if "$gh" auth login --web --hostname github.com --git-protocol https </dev/null;then
 "$gh" api user --jq .login
 echo '인증됨'
else
 echo '인증 실패. 위의 오류를 확인해 주세요.'
fi
read -rp "Enter 키로 닫기"
