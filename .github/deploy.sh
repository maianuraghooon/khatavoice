#!/usr/bin/env bash
# Change only the app image. Never reset volumes or roll database state back.
set -euo pipefail
previous=$(docker inspect --format='{{.Image}}' khatavoice-app 2>/dev/null || true)
docker compose pull app
healthy() {
  for attempt in {1..20}; do
    if docker compose exec -T app python -c 'import json,urllib.request; data=json.load(urllib.request.urlopen("http://localhost:8000/health",timeout=3)); assert data["database"]=="connected" and data["status"]=="ok"'; then
      return 0
    fi
    sleep 3
  done
  return 1
}
if docker compose up -d app && healthy; then exit 0; fi
echo "::error::Candidate failed health checks."
if [[ -n "$previous" ]]; then
  docker image tag "$previous" khatavoice-rollback:local
  export APP_IMAGE=khatavoice-rollback:local
  docker compose up -d --no-deps --pull never app
  healthy || { echo "::error::Rollback failed health checks."; exit 2; }
  echo "Restored previous app."
else
  echo "No previous image available."
fi
exit 1
