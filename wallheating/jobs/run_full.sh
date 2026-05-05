#!/bin/bash
#BSUB -J wall_full
#BSUB -q hpc
#BSUB -n 20
#BSUB -W 02:00
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=12GB]"
#BSUB -o ../results/full_%J.out

source /dtu/projects/02613_2024/conda/conda_init.sh
conda activate 02613

cd ../src
python3 -u full_run_jit_dynamic.py 20
