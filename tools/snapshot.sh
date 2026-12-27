#!/bin/bash
set -euo pipefail
umask 077
D="$HOME/.local/share/piper-isaacsim"
export RESTIC_PASSWORD_FILE="$HOME/.config/piper-isaacsim/recovery.key"
export RESTIC_REPOSITORY="$HOME/Backups/PiPER-IsaacSim"
export GOMAXPROCS=4
r="$D/bin/restic"
cd "$HOME/projects/PiPER-IsaacSim"
exec 9>"$D/backup.lock"
flock -n 9 || exit 0
test -f README.md
test -d outputs/Piper108
test -e "$RESTIC_REPOSITORY/config"
if [[ $(df -B1 --output=avail .|tail -1) -lt 21474836480 ]];then echo '공간이 20 GiB 미만이라 이번 백업을 건너뛰었습니다.' >&2;exit 1;fi
"$r" backup . --tag piper --exclude='__pycache__' --exclude='.runtime' --exclude='*.pyc' --exclude='node_modules' --exclude='.venv' --exclude='*.sock' --exclude='**/.env' --exclude='**/.env.*' --exclude='**/.cache' --exclude='**/work/*-kit' --exclude='**/work/*-gui'
"$r" snapshots --latest 1 --json > "$D/latest.tmp"
mv "$D/latest.tmp" "$D/latest.json"

