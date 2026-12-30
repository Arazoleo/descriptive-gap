#!/bin/bash
#SBATCH --account=ACCOUNT
#SBATCH -p PARTITION
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=01:30:00
#SBATCH -o $PROJECT_DIR/logs/%x_%j.log
# uso: sbatch -J nome espec.sbatch <n> <modelo|key|flags> [...]
D=$PROJECT_DIR; cd $D/code
export PYTHONNOUSERSITE=1 HF_HOME=$D/hf HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 VLLM_CACHE_ROOT=$D/vllmcache TMPDIR=/tmp
N=$1; shift; rc=0
for S in "$@"; do IFS='|' read -r M K F <<< "$S"
  ../env/bin/python especificacao.py --model "$M" --key "$K" --n $N --outdir ../results/espec $F || rc=1
done
echo "JOB_FIM rc=$rc"; exit $rc
