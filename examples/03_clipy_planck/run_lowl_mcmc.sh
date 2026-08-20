#!/bin/bash --login
#SBATCH --job-name=clipy_lowl_lcdm
#SBATCH --output=clipy_lowl_lcdm_%j.out
#SBATCH --error=clipy_lowl_lcdm_%j.err
#SBATCH --time=0-23:59
#SBATCH --account=scw2169
#SBATCH --ntasks=6
#SBATCH --cpus-per-task=12
#SBATCH --mem-per-cpu=4096
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=ameek.malhotra@swansea.ac.uk

module load anaconda/2023.09
module load compiler/gnu/12/1.0
module load mpi/openmpi/4.1.5

source activate /scratch/s.ameek.malhotra/ptagw/

export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"

srun --mpi=pmix \
    --ntasks="$SLURM_NTASKS" \
    --cpus-per-task="$SLURM_CPUS_PER_TASK" \
    cobaya-run --resume Clipy_Planck_lowl.yaml
