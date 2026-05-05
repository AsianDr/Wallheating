#!/bin/bash
#BSUB -J wall_base
#BSUB -q hpc
#BSUB -n 1
#BSUB -W 00:20
#BSUB -R "rusage[mem=4GB]"
#BSUB -o ../results/baseline_%J.out

source /dtu/projects/02613_2024/conda/conda_init.sh
conda activate 02613

python3 -u ../src/baseline.py 20
