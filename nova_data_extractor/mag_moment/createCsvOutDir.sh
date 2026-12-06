#!/bin/sh

echo "Creating directories in scratch area for depositing the csv outputs:"

# Overall data
mkdir -p /pnfs/nova/scratch/users/$USER/transformer_ee_csv/mag_moment_data

# Dataset 
mkdir -p /pnfs/nova/scratch/users/$USER/transformer_ee_csv/mag_moment_data/enhanced_nu-on-e_data
mkdir -p /pnfs/nova/scratch/users/$USER/transformer_ee_csv/mag_moment_data/nu_e_cc_data
mkdir -p /pnfs/nova/scratch/users/$USER/transformer_ee_csv/mag_moment_data/nd_background_data

# nominal
mkdir -p /pnfs/nova/scratch/users/$USER/transformer_ee_csv/mag_moment_data/enhanced_nu-on-e_data/nominal
mkdir -p /pnfs/nova/scratch/users/$USER/transformer_ee_csv/mag_moment_data/nu_e_cc_data/nominal
mkdir -p /pnfs/nova/scratch/users/$USER/transformer_ee_csv/mag_moment_data/nd_background_data/nominal

# systematically_shifted
mkdir -p /pnfs/nova/scratch/users/$USER/transformer_ee_csv/mag_moment_data/enhanced_nu-on-e_data/systematically_shifted
mkdir -p /pnfs/nova/scratch/users/$USER/transformer_ee_csv/mag_moment_data/nu_e_cc_data/systematically_shifted
mkdir -p /pnfs/nova/scratch/users/$USER/transformer_ee_csv/mag_moment_data/nd_background_data/systematically_shifted

# Set group permission so grid can write
chmod -R g+w /pnfs/nova/scratch/users/$USER/transformer_ee_csv
