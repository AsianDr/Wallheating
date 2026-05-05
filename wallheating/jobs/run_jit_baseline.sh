#!/bin/bash
#BSUB -J wall_jit1
#BSUB -q hpc
#BSUB -n 1
#BSUB -W 00:30
#BSUB -R "rusage[mem=6144MB]"
#BSUB -o /zhome/df/c/188675/hpc_ex1/wallheating/results/jit1_%J.out

source /dtu/projects/02613_2024/conda/conda_init.sh
conda activate 02613

cd /zhome/df/c/188675/hpc_ex1/wallheating/src
python3 -u jit_jacobi.py 20
