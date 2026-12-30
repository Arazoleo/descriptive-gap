#!/bin/bash
#SBATCH --account=ACCOUNT
#SBATCH -p PARTITION
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=03:00:00
#SBATCH -o $PROJECT_DIR/logs/%x_%j.log
# uso: sbatch -J nome robustez.sbatch <script|modelo|key|flags> [...]   script: R (robustez) ou E (especificacao)
D=$PROJECT_DIR; cd $D/code
export PYTHONNOUSERSITE=1 HF_HOME=$D/hf HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 VLLM_CACHE_ROOT=$D/vllmcache TMPDIR=/tmp
rc=0
for S in "$@"; do IFS='|' read -r T M K F <<< "$S"
  if [ "$T" = E ]; then ../env/bin/python especificacao.py --model "$M" --key "$K" --n 100 --outdir ../results/espec $F || rc=1
  else ../env/bin/python robustez.py --model "$M" --key "$K" --outdir ../results/robustez $F || rc=1; fi
done
echo "JOB_FIM rc=$rc"; exit $rc
