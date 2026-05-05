#!/bin/bash
#BSUB -J wall_dyn
#BSUB -q hpc
#BSUB -n 20
#BSUB -W 00:30
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=8GB]"
#BSUB -o ../results/dynamic_%J.out

source /dtu/projects/02613_2024/conda/conda_init.sh
conda activate 02613

cd ../src

N=60
CHUNK=1

for P in 1 2 4 8 12 16 20; do
  echo "=== Running DYNAMIC N=$N P=$P CHUNK=$CHUNK ==="
  python3 -u mp_dynamic.py $N $P $CHUNK
done
