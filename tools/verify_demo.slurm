#!/bin/bash
#SBATCH --job-name=vamos-verify
#SBATCH --partition=h2gpu
#SBATCH --account=od-241935
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32gb
#SBATCH --time=0:30:00
#SBATCH --output=/scratch3/kha053/vamos/vamos_verify_%j.log

set -uo pipefail
export HF_HOME=/scratch3/kha053/hf_cache
PORT=8011
PY=/scratch3/kha053/conda/envs/vamos/bin/python

echo "NODE=$(hostname)  JOB=$SLURM_JOB_ID  PORT=$PORT"
cd /scratch3/kha053/vamos/vamos/server

# start server in background
$PY vlm_server.py --host 127.0.0.1 --port $PORT \
    --model_path mateoguaman/vamos --trust_remote_code &
SRV=$!
echo "server pid=$SRV"

# run verifier (it polls /health until the model is ready)
$PY /scratch3/kha053/vamos/vamos/tools/verify_demo.py "http://127.0.0.1:$PORT"
RC=$?
echo "verifier exit code: $RC"

# shut down server
kill $SRV 2>/dev/null
wait $SRV 2>/dev/null
echo "DEMO_VERIFY_RESULT=$([ $RC -eq 0 ] && echo PASS || echo FAIL)"
exit $RC
