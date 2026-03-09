#!/bin/bash
#SBATCH -A mobility_arfs
#SBATCH -p ihub
#SBATCH --nodelist=gnode107
#SBATCH --cpus-per-task=10
#SBATCH --mem-per-cpu=2G
#SBATCH --time=48:00:00
#SBATCH --output=preprocess_openface_%j.out
#SBATCH --error=preprocess_openface_%j.err

source /home2/umang.tiwari/rppg_env/bin/activate
cd /home2/umang.tiwari/repos/contrast-phys/contrast-phys+

echo "Step 1: OpenFace landmark extraction (8 parallel workers)"
bash run_openface_all.sh

echo ""
echo "Step 2: H5 conversion"
python3 physdrive_openface_to_h5.py

echo ""
echo "Done. H5 files at /scratch/umang.tiwari/datasets/PhysDrive_h5_openface/"
ls /scratch/umang.tiwari/datasets/PhysDrive_h5_openface/ | wc -l
echo "files created."
sleep 48h
echo "holding node for 48h to allow manual inspection of logs and output files"
