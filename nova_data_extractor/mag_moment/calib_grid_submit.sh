#!/bin/sh
# Calibration-shifted extractions for the low-energy robustness check
# (docs/2026-11-26_plan_low_energy_optimisation.md §3.8). Same macros as the nominal
# *_grid_submit.sh scripts; the SAM definition and the output CSV name are passed as the
# macro's positional arguments (tech note Tables 2-4). These samples are for EVALUATION only
# (calibration robustness of the trained models), not for training.
#
# Run from nova_data_extractor/mag_moment/, like the nominal submit scripts. First run ONE of
# the commands with --test_submission added, and check in the --print_jobsub output that the
# two quoted arguments reach cafe after the macro name. If they do not, stop: the macro would
# silently run on the NOMINAL sample (its default arguments).

BASE=/pnfs/nova/scratch/users/$USER/transformer_ee_csv/mag_moment_data
MACROS=/pnfs/nova/scratch/users/$USER/nova_data_extractor/mag_moment

for SHIFT in calibup calibdown; do
    mkdir -p $BASE/enhanced_nu-on-e_data/systematically_shifted/$SHIFT \
             $BASE/nd_background_data/systematically_shifted/$SHIFT \
             $BASE/nu_e_cc_data/systematically_shifted/$SHIFT
done
chmod -R g+w $BASE

# nu-on-e overlay (tech note Table 2)
for SHIFT in calibup calibdown; do
submit_cafana.py -n 250 --print_jobsub \
--rel development -o $BASE/enhanced_nu-on-e_data/systematically_shifted/$SHIFT \
--user_tarball ../../../transformerEE_data_extract.tar.bz2 \
$MACROS/enhanced_nu_on_e_extractor.C \
"prod_caf_R20-11-25-prod5.1reco.g_nd_genie_N1810j0211a_nonswap_fhc_nova_v08_full_${SHIFT}_v1_nuone_overlay" \
"dataset_transformer_ee_enhanced_nu_on_e_${SHIFT}.csv"
done

# nominal ND background (tech note Table 4; note the shifted samples are the .e_ batch2 production)
for SHIFT in calibup calibdown; do
submit_cafana.py -n 500 --print_jobsub \
--rel development -o $BASE/nd_background_data/systematically_shifted/$SHIFT \
--user_tarball ../../../transformerEE_data_extract.tar.bz2 \
$MACROS/nd_bg_extractor.C \
"prod_caf_R20-11-25-prod5.1reco.e_nd_genie_N1810j0211a_nonswap_fhc_nova_v08_full_${SHIFT}_v1_batch2" \
"dataset_transformer_ee_nd_bg_${SHIFT}.csv"
done

# nue CC MEC singles (tech note Table 3)
for SHIFT in CalibUp CalibDown; do
LOWER=$(echo $SHIFT | tr 'A-Z' 'a-z')
submit_cafana.py -n 250 --print_jobsub \
--rel development -o $BASE/nu_e_cc_data/systematically_shifted/$LOWER \
--user_tarball ../../../transformerEE_data_extract.tar.bz2 \
$MACROS/mec_extractor.C \
"YiwenXiao_NueCCMEC_Single_NJobs7500_CAF_NonSwap_${SHIFT}_Combined_240124_filematch" \
"dataset_transformer_ee_mec_${LOWER}.csv"
done
