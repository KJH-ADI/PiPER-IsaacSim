#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export GH_CONFIG_DIR="$HOME/.config/piper-isaacsim/gh"
unset GH_TOKEN GITHUB_TOKEN GH_HOST
gh="$HOME/.local/share/piper-isaacsim/bin/gh"
repo=KJH-ADI/PiPER-IsaacSim
test "$("$gh" api user --jq .login)" = KJH-ADI
test "$(git remote get-url --push origin)" = "https://github.com/$repo.git"
test "$("$gh" api "repos/$repo" --jq '[.full_name,.visibility,.permissions.push]|@tsv')" = $'KJH-ADI/PiPER-IsaacSim\tprivate\ttrue'
export GIT_TERMINAL_PROMPT=0
git -c credential.helper= -c "credential.https://github.com.helper=!$gh auth git-credential" push -u origin main:main
test "$(git rev-parse main)" = "$("$gh" api "repos/$repo/commits/main" --jq .sha)"
echo 'Verified KJH-ADI/PiPER-IsaacSim private main'
