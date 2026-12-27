# 백업 및 복구

연구용 PC에서 로그인한 사용자 단위로 하루 두 번 02시 15분과 14시 15분에 실행한다. 예약을 놓치면 사용자 서비스가 다시 활성화될 때 한 번 실행한다. 같은 SSD의 암호화된 restic 복구본이다. SSD 고장에 대비하려면 독립 NAS 또는 외장 디스크에 추가 사본과 별도 복구 키를 보관한다. 컴퓨터와 함께 키를 잃으면 복구할 수 없다.

- 저장소는 ~/Backups/PiPER-IsaacSim이다. 키는 ~/.config/piper-isaacsim/recovery.key에 있다. 절대 Git에 추가하지 않는다.
- 실행기는 ~/.local/share/piper-isaacsim/bin/snapshot이다. 원본 및 자동 백업에 포함된 tools/snapshot.sh와 동일하다.
- GitHub 저장소 대상은 KJH-ADI/PiPER-IsaacSim이다. 리모트 주소만으로 업로드 여부를 판단하지 않는다. Git 커밋과 전송은 검토 후 실행한다. 예약 작업은 로컬 백업만 수행한다.
- 새 모델과 영상은 프로젝트 내부에 저장한다. 환경 파일, 인증 정보, 런타임 캐시 등은 백업 대상에서 제외한다. 백업 기록은 자동 삭제하지 않는다. 여유 공간이 20 GiB 미만이면 작업을 중단하고 실패로 표시한다.

## 확인

```bash
systemctl --user list-timers piper-isaacsim-backup.timer
journalctl --user -u piper-isaacsim-backup.service -n 12
systemctl --user start piper-isaacsim-backup.service
```

## 새 디렉터리로 복원

```bash
export RESTIC_PASSWORD_FILE="$HOME/.config/piper-isaacsim/recovery.key"
export RESTIC_REPOSITORY="$HOME/Backups/PiPER-IsaacSim"
R="$HOME/.local/share/piper-isaacsim/bin/restic"
"$R" snapshots
"$R" check
target=$(mktemp -d "$HOME/PiPER-restore.XXXXXX")
"$R" restore latest --target "$target" --include '**/README.md'
```

전체 복원 시 디스크 여유를 확인하고 include 조건을 뺀다. 기존 연구의 Git 이력은 archive/adi_robot_learning.bundle을 새 폴더로 git clone 하여 볼 수 있다.

## GitHub 전송

본인 계정으로 인증하려면 이 PC에서 `bash tools/login-device.sh`를 실행한다. 기존 연결 계정은 사용하지 않는다. 검토한 main 커밋만 `bash tools/publish.sh`로 전송한다. 이 명령은 사용자명·대상 URL·비공개 여부·쓰기 권한을 검사하고 강제 덮어쓰기 없이 푸시한 다음 서버의 커밋과 대조한다. 기기 인증은 전용 GH_CONFIG_DIR를 사용한다. 공유 OS 계정에서 로그인한 다른 사람도 인증에 접근할 수 있으므로 사용 후 로그아웃한다.
