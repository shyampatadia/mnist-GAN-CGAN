#!/bin/bash
# ─────────────────────────────────────────────────────────────────────────────
# Submit the 3 FINAL experiments in parallel.
# Each gets its own A30 GPU node. Results saved per-experiment to results/.
#
# Usage (from ~/project3 on the cluster login node):
#   bash submit_all_jobs.sh
# ─────────────────────────────────────────────────────────────────────────────

mkdir -p logs results

EXPS=(
    FINAL-007
    FINAL-012
    FINAL-014
)

declare -A JOB_IDS

echo "Submitting ${#EXPS[@]} FINAL experiments..."
echo ""

for EXP in "${EXPS[@]}"; do
    JOB=$(sbatch --parsable cluster/slurm_train.sh "$EXP")
    JOB_IDS[$EXP]=$JOB
    echo "  $EXP  →  Job ID: $JOB"
done

echo ""
echo "All ${#EXPS[@]} jobs queued on academic/A30."
echo ""
echo "Monitor all:  squeue -u \$USER"
echo "Cancel all:   scancel -u \$USER"
echo ""
echo "Log files:"
for EXP in "${EXPS[@]}"; do
    echo "  $EXP  →  logs/gan_${JOB_IDS[$EXP]}.log"
done
echo ""
echo "After all jobs finish, compare results:"
echo "  uv run python compare_results.py"
