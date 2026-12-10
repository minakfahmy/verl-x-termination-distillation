#!/usr/bin/env bash
# Use only on the separately approved isolated scoring host.
set -euo pipefail
: "${QWEN_SCORING_APPROVAL:?Set the separate scoring authorization reference}"
if [[ $# != 7 ]]; then
  echo "Usage: $0 IMAGE@sha256:DIGEST PILOT_JSONL PILOT_SHA256 PAIR_EVIDENCE PAIRED_DIR NEW_OUTPUT_DIR PYTHON" >&2
  exit 2
fi
image=$1
[[ $image =~ ^[^[:space:]@]+@sha256:[0-9a-f]{64}$ ]] || { echo "A pinned image digest is required" >&2; exit 2; }
dataset=$(realpath -e "$2")
paired=$(realpath -e "$5")
helper=$(realpath -e "$(dirname "$0")/score_pilot_in_container.py")
python=$7
"$python" -B - "$dataset" "$3" "$4" "$paired" <<'PY'
import hashlib, json, sys
from pathlib import Path

dataset, expected, evidence, paired = sys.argv[1:]
def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

if digest(dataset) != expected:
    raise SystemExit("Pilot benchmark hash differs from the approved hash")
pair = json.loads(Path(evidence).read_bytes())
if pair["tasks"] != 20 or pair["slurm"] != {
    "job_id": pair["jobs"]["distilled"], "state": "COMPLETED", "exit_code": "0:0"
}:
    raise SystemExit("Missing completed paired-inference evidence")
for arm in ("baseline", "distilled"):
    if digest(Path(paired) / f"{arm}.jsonl") != pair["sha256"][f"{arm}_samples"]:
        raise SystemExit(f"{arm}: sample hash mismatch")
PY
docker info --format '{{json .SecurityOptions}}' | grep -q 'name=rootless' || {
  echo "This runner requires an approved rootless Docker daemon." >&2; exit 2;
}
docker image inspect "$image" > /dev/null
mkdir -- "$6"
output=$(realpath -e "$6")
for arm in baseline distilled; do
  mkdir "$output/$arm"
  (
    container="qwen-pilot-$arm-$$-$RANDOM"
    trap 'docker rm -f "$container" >/dev/null 2>&1 || true' EXIT
    ulimit -f 65536
    timeout --kill-after=15s 20m docker run --rm --name "$container" --pull=never \
      --network=none --ipc=private --log-driver=none --read-only --tmpfs /tmp:rw,nosuid,nodev,size=512m \
      --cap-drop=ALL --security-opt=no-new-privileges --pids-limit 128 \
      --cpus 2 --memory 4g --memory-swap 4g --ulimit fsize=67108864:67108864 \
      --mount "type=bind,src=$dataset,dst=/inputs/mbpp.jsonl,readonly" \
      --mount "type=bind,src=$paired/$arm.jsonl,dst=/inputs/samples.jsonl,readonly" \
      --mount "type=bind,src=$helper,dst=/inputs/score.py,readonly" \
      --mount "type=bind,src=$output/$arm,dst=/work" --workdir /work \
      -e HOME=/tmp -e XDG_CACHE_HOME=/tmp -e QWEN_PILOT_SANDBOX=1 --entrypoint python \
      "$image" -B /inputs/score.py > "$output/$arm.log" 2>&1
  )
  test -s "$output/$arm/samples_eval_results.json"
  sha256sum "$output/$arm/samples_eval_results.json"
done
