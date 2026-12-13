#!/bin/bash 
#SBATCH --job-name=isprs_exp_swin_unet_trial_1_pred
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:a100m40:1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=4G
#SBATCH --time=5:00:00
#SBATCH --mail-user=kanyamahanga@ipi.uni-hannover.de
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --output server-logs/isprs_exp_swin_unet_trial_1_pred_%j.out
#SBATCH --error server-logs/isprs_exp_swin_unet_trial_1_pred_%j.err
source load_modules.sh
export CONDA_ENVS_PATH=$HOME/.conda/envs
export DATA_DIR=$BIGWORK
conda activate flair_venv
which python
cd $HOME/ISPRS_LC_Classification_Swin
srun python main.py --config_file=flair-config-1-pred.yml







