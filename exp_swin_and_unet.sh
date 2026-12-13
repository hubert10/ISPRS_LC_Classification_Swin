#!/bin/bash 
#SBATCH --job-name=exp_swin_and_unet
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:v100:2
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=4G
#SBATCH --time=24:00:00
#SBATCH --mail-user=kanyamahanga@ipi.uni-hannover.de
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --output server-logs/exp_swin_and_unet_%j.out
#SBATCH --error server-logs/exp_swin_and_unet_%j.err
source load_modules.sh
export CONDA_ENVS_PATH=$BIGWORK/.conda/envs
export DATA_DIR=$BIGWORK
conda activate flair_venv
which python
cd $HOME/FLAIR_LC_Classification_Swin_2
srun python main.py --config_file=flair-config.yml







