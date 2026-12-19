"""Run the exact deployment script with a recording fake Docker CLI. No network."""

import os
from pathlib import Path
import subprocess

import pytest


@pytest.mark.parametrize("failure", ["none", "health", "start", "rollback"])
def test_rollback(tmp_path, failure):
    docker = tmp_path / "docker"
    docker.write_text("""#!/bin/bash
echo "$APP_IMAGE $*" >>"$LOGFILE"
case "$*" in
  inspect*) echo sha256:previous ;;
  "compose up"*) [[ "$FAILURE" != start || "$APP_IMAGE" == khatavoice-rollback:local ]] ;;
  "compose exec"*) [[ "$FAILURE" == none || ( "$APP_IMAGE" == khatavoice-rollback:local && "$FAILURE" != rollback ) ]] ;;
esac
""")
    docker.chmod(0o700)
    fake_sleep = tmp_path / "sleep"
    fake_sleep.write_text("#!/bin/bash\nexit 0\n")
    fake_sleep.chmod(0o700)
    log = tmp_path / "log"
    result = subprocess.run(
        ["bash", str(Path(__file__).parents[1] / ".github/deploy.sh")],
        env={
            **os.environ,
            "APP_IMAGE": "candidate",
            "LOGFILE": str(log),
            "FAILURE": failure,
            "PATH": str(tmp_path) + ":" + os.environ["PATH"],
        },
        timeout=10,
    )
    assert result.returncode == {"none": 0, "health": 1, "start": 1, "rollback": 2}[failure]
    calls = log.read_text()
    assert ("compose up -d --no-deps --pull never app" in calls) == (failure != "none")
    assert "down" not in calls and "volume" not in calls
