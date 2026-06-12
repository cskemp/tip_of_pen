#!/bin/bash
# run_sensitivity_glmer_averaged.sh — Submit averaged entropy glmer analysis
#
# Usage:
#   bash run_sensitivity_glmer_averaged.sh

SCRIPT="02_sensitivity_glmer_averaged.R"
WORK_DIR="/data/gpfs/projects/punim2845/glmer_sensitivity_twolayers_averaged"

echo "Submitting averaged entropy glmer sensitivity analysis..."

sbatch <<EOF
#!/bin/bash
#SBATCH --job-name=glmer_avg
#SBATCH --partition=sapphire
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=${WORK_DIR}/log_glmer_averaged_%j.out
#SBATCH --mail-type=FAIL,END
#SBATCH --mail-user=wlin11965@student.unimelb.edu.au

module purge
module load GCC/11.3.0 OpenMPI/4.1.4
module load R/4.2.2

mkdir -p ~/R_libs/4.2.2
export R_LIBS_USER=~/R_libs/4.2.2

Rscript -e '
  .libPaths(c(Sys.getenv("R_LIBS_USER"), .libPaths()))
  needed <- c("lme4", "lmerTest", "dplyr")
  missing <- needed[!sapply(needed, requireNamespace, quietly = TRUE)]
  if (length(missing) > 0) {
    cat("Installing missing packages:", paste(missing, collapse = ", "), "\n")
    install.packages(missing, repos = "https://cloud.r-project.org", lib = Sys.getenv("R_LIBS_USER"))
  } else {
    cat("All packages already installed.\n")
  }
'

echo "Started on \$(hostname) at \$(date)"

cd ${WORK_DIR}
Rscript ${SCRIPT}

echo "Finished at \$(date)"
EOF

echo "Job submitted!"