#!/bin/bash
#BSUB -J wall_static
#BSUB -q hpc
#BSUB -n 20
#BSUB -W 00:30
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=8GB]"
#BSUB -o ../results/static_%J.out

source /dtu/projects/02613_2024/conda/conda_init.sh
conda activate 02613

cd ../src

N=60
for P in 1 2 4 8 12 16 20; do
  echo "=== Running STATIC N=$N P=$P ==="
  python3 -u mp_static.py $N $P
done
