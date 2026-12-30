#!/bin/bash
#SBATCH --account=ACCOUNT
#SBATCH -p PARTITION
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=01:30:00
#SBATCH -o $PROJECT_DIR/logs/%x_%j.log
# uso: sbatch -J nome --gpus=G neutra.sbatch <modelo|key|think> [...]
D=$PROJECT_DIR; cd $D/code
export PYTHONNOUSERSITE=1 HF_HOME=$D/hf HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 VLLM_CACHE_ROOT=$D/vllmcache TMPDIR=/tmp; rc=0
for S in "$@"; do IFS='|' read -r M K T <<< "$S"
  ../env/bin/python robustez.py --neutra --model "$M" --key "$K" --think $T --gpus ${SLURM_GPUS:-1} --outdir ../results/neutra || rc=1; done
echo "JOB_FIM rc=$rc"; exit $rc
