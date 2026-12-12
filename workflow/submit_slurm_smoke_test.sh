#!/bin/bash
# Smoke test for workflow/submit_slurm.sh
# This script does NOT submit any real Slurm jobs.
# It replaces sbatch with a fake recorder, then verifies:
#   1) shell syntax
#   2) default core workflow submissions/dependencies
#   3) downstream-only workflow submissions/dependencies

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/common_paths.sh"
RUNNER="$SCRIPT_DIR/submit_slurm.sh"
FAKE_DIR="/tmp/graph_rc_fake_slurm"
LOG_DIR="$REPO_ROOT/logs/workflow"
REPORT="$LOG_DIR/run_all_smoke_$(date +%Y%m%d_%H%M%S).log"

mkdir -p "$LOG_DIR"
mkdir -p "$FAKE_DIR"

exec > >(tee "$REPORT") 2>&1

echo "================================================================================"
echo "submit_slurm.sh SMOKE TEST"
echo "================================================================================"
echo "Repo:    $REPO_ROOT"
echo "Runner:  $RUNNER"
echo "Report:  $REPORT"
echo "Start:   $(date)"
echo

cd "$REPO_ROOT"

if [[ ! -f "$RUNNER" ]]; then
    echo "FAIL: runner not found: $RUNNER"
    exit 1
fi

echo "=== 1. Shell syntax check ==="
bash -n "$RUNNER"
echo "PASS: bash -n"
echo

echo "=== 2. Create fake sbatch ==="
cat > "$FAKE_DIR/sbatch" <<'EOF'
#!/bin/bash
set -euo pipefail

COUNTER_FILE="/tmp/graph_rc_fake_slurm/counter"
LOG_FILE="/tmp/graph_rc_fake_slurm/submissions.log"

if [[ ! -f "$COUNTER_FILE" ]]; then
    echo 1000 > "$COUNTER_FILE"
fi

id="$(cat "$COUNTER_FILE")"
echo $((id + 1)) > "$COUNTER_FILE"

echo "JOB $id: sbatch $*" >> "$LOG_FILE"

# submit_slurm.sh uses sbatch --parsable, so emit only the fake job id.
echo "$id"
EOF

chmod +x "$FAKE_DIR/sbatch"
echo "PASS: fake sbatch created"
echo

reset_fake_slurm() {
    rm -f "$FAKE_DIR/counter" "$FAKE_DIR/submissions.log"
}

show_log() {
    if [[ -f "$FAKE_DIR/submissions.log" ]]; then
        cat "$FAKE_DIR/submissions.log"
    else
        echo "(no submissions recorded)"
    fi
}

echo "=== 3. Default core-workflow dry run ==="
reset_fake_slurm

PATH="$FAKE_DIR:$PATH" \
bash "$RUNNER"

echo
echo "--- Recorded submissions ---"
show_log
echo

python - <<'PY'
from pathlib import Path
import re

log = Path("/tmp/graph_rc_fake_slurm/submissions.log")
if not log.exists():
    raise SystemExit("FAIL: no fake submissions recorded for default run")

lines = [x.strip() for x in log.read_text().splitlines() if x.strip()]
print(f"Recorded {len(lines)} default submissions.")

expected_scripts = [
    "01_grc_preprocessing.sbatch",
    "03_final_grc_hindcasts.sbatch",
    "04_persistence_baselines.sbatch",
    "06_reservoirpy_best_forecasts.sbatch",
    "08_final_postprocessing.sbatch",
    "09_paper_figures.sbatch",
]

for script in expected_scripts:
    hits = [line for line in lines if script in line]
    if len(hits) != 1:
        raise SystemExit(
            f"FAIL: expected exactly one default submission of {script}, found {len(hits)}"
        )

for forbidden in [
    "02_grc_hyperparameter_optimization.sbatch",
    "05_reservoirpy_optimization.sbatch",
    "07_feature_combo_experiments.sbatch",
]:
    if any(forbidden in line for line in lines):
        raise SystemExit(
            f"FAIL: optional stage unexpectedly submitted in default workflow: {forbidden}"
        )

if len(lines) != 6:
    raise SystemExit(
        f"FAIL: expected 6 default submissions, found {len(lines)}"
    )

# Extract fake job IDs by script.
job_for = {}
for line in lines:
    m = re.match(r"JOB (\d+): sbatch (.*)", line)
    if not m:
        raise SystemExit(f"FAIL: could not parse line: {line}")
    job_id, args = m.groups()
    for script in expected_scripts:
        if script in args:
            job_for[script] = job_id

def line_for(script):
    return next(line for line in lines if script in line)

j01 = job_for["01_grc_preprocessing.sbatch"]
j03 = job_for["03_final_grc_hindcasts.sbatch"]
j04 = job_for["04_persistence_baselines.sbatch"]
j06 = job_for["06_reservoirpy_best_forecasts.sbatch"]
j08 = job_for["08_final_postprocessing.sbatch"]

for script in [
    "03_final_grc_hindcasts.sbatch",
    "04_persistence_baselines.sbatch",
    "06_reservoirpy_best_forecasts.sbatch",
]:
    line = line_for(script)
    dep = f"--dependency=afterok:{j01}"
    if dep not in line:
        raise SystemExit(
            f"FAIL: {script} does not depend on preprocessing job {j01}\n{line}"
        )

line08 = line_for("08_final_postprocessing.sbatch")
dep_candidates = [
    f"--dependency=afterok:{j03}:{j04}:{j06}",
    f"--dependency=afterok:{j03},{j04},{j06}",
]
if not any(dep in line08 for dep in dep_candidates):
    # More flexible fallback: require all three IDs and afterok.
    if "--dependency=afterok:" not in line08 or not all(
        jid in line08 for jid in [j03, j04, j06]
    ):
        raise SystemExit(
            "FAIL: 08 does not depend on all of 03, 04, and 06\n" + line08
        )

line09 = line_for("09_paper_figures.sbatch")
if f"--dependency=afterok:{j08}" not in line09:
    raise SystemExit(
        f"FAIL: 09 does not depend on 08 job {j08}\n{line09}"
    )

print("PASS: default submission set and dependency graph are correct.")
PY

echo
echo "=== 4. Downstream-only dry run ==="
reset_fake_slurm

PATH="$FAKE_DIR:$PATH" \
RUN_PREPROCESSING=0 \
RUN_GRC_HINDCASTS=0 \
RUN_PERSISTENCE=0 \
RUN_ESN_FINAL=0 \
bash "$RUNNER"

echo
echo "--- Recorded submissions ---"
show_log
echo

python - <<'PY'
from pathlib import Path
import re

log = Path("/tmp/graph_rc_fake_slurm/submissions.log")
if not log.exists():
    raise SystemExit("FAIL: no fake submissions recorded for downstream-only run")

lines = [x.strip() for x in log.read_text().splitlines() if x.strip()]
print(f"Recorded {len(lines)} downstream-only submissions.")

if len(lines) != 2:
    raise SystemExit(
        f"FAIL: expected 2 downstream-only submissions, found {len(lines)}"
    )

line08 = next((x for x in lines if "08_final_postprocessing.sbatch" in x), None)
line09 = next((x for x in lines if "09_paper_figures.sbatch" in x), None)

if line08 is None:
    raise SystemExit("FAIL: 08 was not submitted in downstream-only mode")
if line09 is None:
    raise SystemExit("FAIL: 09 was not submitted in downstream-only mode")

m = re.match(r"JOB (\d+): sbatch ", line08)
if not m:
    raise SystemExit(f"FAIL: could not parse 08 job id: {line08}")
j08 = m.group(1)

if "--dependency=" in line08:
    raise SystemExit(
        "FAIL: 08 unexpectedly has a dependency in downstream-only mode\n" + line08
    )

if f"--dependency=afterok:{j08}" not in line09:
    raise SystemExit(
        f"FAIL: 09 does not depend on downstream-only 08 job {j08}\n{line09}"
    )

for forbidden in [
    "01_grc_preprocessing.sbatch",
    "02_grc_hyperparameter_optimization.sbatch",
    "03_final_grc_hindcasts.sbatch",
    "04_persistence_baselines.sbatch",
    "05_reservoirpy_optimization.sbatch",
    "06_reservoirpy_best_forecasts.sbatch",
    "07_feature_combo_experiments.sbatch",
]:
    if any(forbidden in line for line in lines):
        raise SystemExit(
            f"FAIL: unexpected stage submitted in downstream-only mode: {forbidden}"
        )

print("PASS: downstream-only submission set and dependency graph are correct.")
PY

echo
echo "================================================================================"
echo "FINAL submit_slurm.sh SMOKE TEST PASSED"
echo "================================================================================"
echo "Finished: $(date)"
echo "Report: $REPORT"
