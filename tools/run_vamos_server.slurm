#!/bin/bash
#SBATCH --job-name=vamos-web
#SBATCH --partition=h2gpu
#SBATCH --account=od-241935
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32gb
#SBATCH --time=2:00:00
#SBATCH --output=/scratch3/kha053/vamos/vamos_server_%j.log

export HF_HOME=/scratch3/kha053/hf_cache
echo "NODE=$(hostname)  JOB=$SLURM_JOB_ID  PORT=8009"
cd /scratch3/kha053/vamos/vamos/server
exec /scratch3/kha053/conda/envs/vamos/bin/python vlm_server.py \
  --host 0.0.0.0 --port 8009 --model_path mateoguaman/vamos --trust_remote_code
