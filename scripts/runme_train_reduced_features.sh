#!/bin/bash 

source /vols/cms/khl216/conda_initialise.sh
conda activate real_clean

PATH="/vols/cms/khl216/hinvisible_HF_noise_jet_classifier/HFnoiseBDT"
cd $PATH
echo "$(pwd)"

CONFIG="/vols/cms/khl216/hinvisible_HF_noise_jet_classifier/HFnoiseBDT/configs/training_mc_reduced.yaml"

/vols/cms/khl216/anaconda3/envs/real_clean/bin/python scripts/training_with_temperature_scaling.py --config $CONFIG --binary
