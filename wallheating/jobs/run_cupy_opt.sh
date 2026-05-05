#!/bin/bash
#BSUB -J wall_cupy_opt
#BSUB -q gpuv100
#BSUB -n 4
#BSUB -W 00:30
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=8192MB]"
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -o /zhome/df/c/188675/hpc_ex1/wallheating/results/cupy_opt_%J.out

source /dtu/projects/02613_2024/conda/conda_init.sh
conda activate 02613

cd /zhome/df/c/188675/hpc_ex1/wallheating/src
python3 -u cupy_jacobi_optimized.py
