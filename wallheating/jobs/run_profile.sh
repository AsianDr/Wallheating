#!/bin/bash
#BSUB -J wall_profile
#BSUB -q hpc
#BSUB -n 1
#BSUB -W 00:30
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=8192MB]"
#BSUB -o /zhome/df/c/188675/hpc_ex1/wallheating/results/profile_%J.out

source /dtu/projects/02613_2024/conda/conda_init.sh
conda activate 02613

cd /zhome/df/c/188675/hpc_ex1/wallheating/src
kernprof -l -v profile_jacobi.py
