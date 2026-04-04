#!/bin/bash
# ─────────────────────────────────────────────────────────────────────────────
# Submit all experiments defined in EXPS array as parallel SLURM jobs.
#
# Usage (from ~/project3):
#   bash cluster/submit_all_jobs.sh
# ─────────────────────────────────────────────────────────────────────────────

mkdir -p logs results

EXPS=(
    FINAL-007
    FINAL-012
    FINAL-014
)

declare -A JOB_IDS

echo "Submitting ${#EXPS[@]} experiments..."
echo ""

for EXP in "${EXPS[@]}"; do
    JOB=$(sbatch --parsable cluster/slurm_train.sh "$EXP")
    JOB_IDS[$EXP]=$JOB
    echo "  $EXP  →  Job $JOB"
done

echo ""
echo "Monitor:   squeue -u \$USER"
echo "Logs:"
for EXP in "${EXPS[@]}"; do
    echo "  $EXP  →  logs/gan_${JOB_IDS[$EXP]}.log"
done
echo ""
echo "When done: uv run python src/compare_results.py"
