@echo off
REM ONE queue for the . About 33 h.
REM Restart-safe: run it again after any stop; finished parts are skipped. You can stop it at any time with Ctrl+C.
REM Order (most important first):
REM 0) 2-epoch checks of the two new models (H01, R09ctr); a failed check only skips its own group (one low beep)
REM 1) E05ns seeds 1-2 plain RTMPose-s without crop shift/scale (causal claim, M1)
REM 2) R09ctr seeds 0-2 channel marks only the centre of the target's box (causal claim, M1) NEW
REM 3) H01 seeds 0-2 HRNet-W32 + neighbour-box channel (remedy on a larger model, M6) NEW
REM 4) R08rand seeds 1-2 random-region control
REM 5) E09 seeds 1-2 plain HRNet-W32; 6) E06 seeds 1-2 plain ViTPose-B (large models are stored on D:)
REM 7) R05os, R05sy seeds 1-2 overlap oversampling, synthetic overlap
REM Beeps at the end. Then.
cd /d C:\poseproj\mmpose
call "%USERPROFILE%\miniconda3\Scripts\activate.bat" mmpose
python -c "import mmpose, torch; print('mmpose env OK, CUDA:', torch.cuda.is_available())"
if errorlevel 1 (echo The mmpose environment did not activate - nothing was run. & call :beep & pause & goto :eof)
set EXTRA=
set ANYCKPT=
set WR=work_dirs
set EP=210
echo ===== 0) 2-epoch checks =====
set BAD_H01=
if not exist work_dirs\check_neighbour-box_hrnet-w32\epoch_2.pth python tools\train.py ..\configs\check_neighbour-box_hrnet-w32.py --cfg-options train_dataloader.num_workers=4 val_dataloader.num_workers=0 val_dataloader.persistent_workers=False test_dataloader.num_workers=2
if not exist work_dirs\check_neighbour-box_hrnet-w32\epoch_2.pth (echo CHECK FAILED for H01 - its group will be skipped & set BAD_H01=1 & call :beep1)
set BAD_R09=
if not exist work_dirs\check_centre-point_rtmpose-s\epoch_2.pth python tools\train.py ..\configs\check_centre-point_rtmpose-s.py --cfg-options train_dataloader.num_workers=4 val_dataloader.num_workers=0 val_dataloader.persistent_workers=False test_dataloader.num_workers=2
if not exist work_dirs\check_centre-point_rtmpose-s\epoch_2.pth (echo CHECK FAILED for R09ctr - its group will be skipped & set BAD_R09=1 & call :beep1)
echo ===== 1) E05ns seeds 1-2 =====
call :tr ..\configs\plain-no-shift-scale_rtmpose-s.py E05ns_rtmpose-s-noshiftscale_ap10k_split1_seed1 1
call :t ..\configs\plain-no-shift-scale_rtmpose-s.py E05ns_rtmpose-s-noshiftscale_ap10k_split1_seed1 work_dirs/APT36K_mask/ctrl/E05ns_seed1 data/apt36k_mask/ apt36k_mask_test.json ctrl -
call :t ..\configs\plain-no-shift-scale_rtmpose-s.py E05ns_rtmpose-s-noshiftscale_ap10k_split1_seed1 work_dirs/APTV2_mask/ctrl/E05ns_seed1 data/aptv2_mask/ aptv2_mask_test.json ctrl -
call :t ..\configs\plain-no-shift-scale_rtmpose-s.py E05ns_rtmpose-s-noshiftscale_ap10k_split1_seed1 work_dirs/E2E_APT/D2/ctrl/E05ns_seed1 data/apt36k_e2e/D2/ e2e_test.json ctrl -
call :tr ..\configs\plain-no-shift-scale_rtmpose-s.py E05ns_rtmpose-s-noshiftscale_ap10k_split1_seed2 2
call :t ..\configs\plain-no-shift-scale_rtmpose-s.py E05ns_rtmpose-s-noshiftscale_ap10k_split1_seed2 work_dirs/APT36K_mask/ctrl/E05ns_seed2 data/apt36k_mask/ apt36k_mask_test.json ctrl -
call :t ..\configs\plain-no-shift-scale_rtmpose-s.py E05ns_rtmpose-s-noshiftscale_ap10k_split1_seed2 work_dirs/APTV2_mask/ctrl/E05ns_seed2 data/aptv2_mask/ aptv2_mask_test.json ctrl -
call :t ..\configs\plain-no-shift-scale_rtmpose-s.py E05ns_rtmpose-s-noshiftscale_ap10k_split1_seed2 work_dirs/E2E_APT/D2/ctrl/E05ns_seed2 data/apt36k_e2e/D2/ e2e_test.json ctrl -
echo ===== 2) R09ctr seeds 0-2 =====
if defined BAD_R09 goto after_R09
call :tr ..\configs\centre-point_rtmpose-s.py R09ctr_rtmpose-s-centrepoint_ap10k_split1_seed0 0
call :t ..\configs\centre-point_rtmpose-s.py R09ctr_rtmpose-s-centrepoint_ap10k_split1_seed0 work_dirs/APT36K_mask/ownch/R09ctr data/apt36k_mask/ apt36k_mask_test.json ctrl None
call :t ..\configs\centre-point_rtmpose-s.py R09ctr_rtmpose-s-centrepoint_ap10k_split1_seed0 work_dirs/APTV2_mask/ownch/R09ctr data/aptv2_mask/ aptv2_mask_test.json ctrl None
call :t ..\configs\centre-point_rtmpose-s.py R09ctr_rtmpose-s-centrepoint_ap10k_split1_seed0 work_dirs/E2E_APT/D2/ownch/R09ctr data/apt36k_e2e/D2/ e2e_test.json ctrl None
call :tr ..\configs\centre-point_rtmpose-s.py R09ctr_rtmpose-s-centrepoint_ap10k_split1_seed1 1
call :t ..\configs\centre-point_rtmpose-s.py R09ctr_rtmpose-s-centrepoint_ap10k_split1_seed1 work_dirs/APT36K_mask/ownch/R09ctr_seed1 data/apt36k_mask/ apt36k_mask_test.json ctrl None
call :t ..\configs\centre-point_rtmpose-s.py R09ctr_rtmpose-s-centrepoint_ap10k_split1_seed1 work_dirs/APTV2_mask/ownch/R09ctr_seed1 data/aptv2_mask/ aptv2_mask_test.json ctrl None
call :t ..\configs\centre-point_rtmpose-s.py R09ctr_rtmpose-s-centrepoint_ap10k_split1_seed1 work_dirs/E2E_APT/D2/ownch/R09ctr_seed1 data/apt36k_e2e/D2/ e2e_test.json ctrl None
call :tr ..\configs\centre-point_rtmpose-s.py R09ctr_rtmpose-s-centrepoint_ap10k_split1_seed2 2
call :t ..\configs\centre-point_rtmpose-s.py R09ctr_rtmpose-s-centrepoint_ap10k_split1_seed2 work_dirs/APT36K_mask/ownch/R09ctr_seed2 data/apt36k_mask/ apt36k_mask_test.json ctrl None
call :t ..\configs\centre-point_rtmpose-s.py R09ctr_rtmpose-s-centrepoint_ap10k_split1_seed2 work_dirs/APTV2_mask/ownch/R09ctr_seed2 data/aptv2_mask/ aptv2_mask_test.json ctrl None
call :t ..\configs\centre-point_rtmpose-s.py R09ctr_rtmpose-s-centrepoint_ap10k_split1_seed2 work_dirs/E2E_APT/D2/ownch/R09ctr_seed2 data/apt36k_e2e/D2/ e2e_test.json ctrl None
:after_R09
echo ===== 3) H01 seeds 0-2 (HRNet-W32 + neighbour-box channel; stored on D:) =====
if defined BAD_H01 goto after_H01
set WR=D:/poseproj_runs/pose
set EP=100
call :tr ..\configs\neighbour-box_hrnet-w32.py H01_hrnet-w32-nbE-100e_ap10k_split1_seed0 0
call :t ..\configs\neighbour-box_hrnet-w32.py H01_hrnet-w32-nbE-100e_ap10k_split1_seed0 work_dirs/APT36K_mask/nbch_none/H01 data/apt36k_mask/ apt36k_mask_test.json ctrl None
call :t ..\configs\neighbour-box_hrnet-w32.py H01_hrnet-w32-nbE-100e_ap10k_split1_seed0 work_dirs/APT36K_mask/nbch_gt/H01 data/apt36k_mask/ apt36k_mask_test.json ctrl data/apt36k_mask/annotations/nb_boxes_gt.json
call :t ..\configs\neighbour-box_hrnet-w32.py H01_hrnet-w32-nbE-100e_ap10k_split1_seed0 work_dirs/APT36K_mask/nbch_d1/H01 data/apt36k_mask/ apt36k_mask_test.json ctrl data/apt36k_mask/annotations/nb_boxes_d1.json
call :t ..\configs\neighbour-box_hrnet-w32.py H01_hrnet-w32-nbE-100e_ap10k_split1_seed0 work_dirs/APTV2_mask/nbch_d1/H01 data/aptv2_mask/ aptv2_mask_test.json ctrl data/aptv2_mask/annotations/nb_boxes_d1.json
call :t ..\configs\neighbour-box_hrnet-w32.py H01_hrnet-w32-nbE-100e_ap10k_split1_seed0 work_dirs/E2E_APT/D2/nbch/H01 data/apt36k_e2e/D2/ e2e_test.json ctrl data/apt36k_e2e/D2/annotations/nb_boxes_d2.json
call :tr ..\configs\neighbour-box_hrnet-w32.py H01_hrnet-w32-nbE-100e_ap10k_split1_seed1 1
call :t ..\configs\neighbour-box_hrnet-w32.py H01_hrnet-w32-nbE-100e_ap10k_split1_seed1 work_dirs/APT36K_mask/nbch_none/H01_seed1 data/apt36k_mask/ apt36k_mask_test.json ctrl None
call :t ..\configs\neighbour-box_hrnet-w32.py H01_hrnet-w32-nbE-100e_ap10k_split1_seed1 work_dirs/APT36K_mask/nbch_gt/H01_seed1 data/apt36k_mask/ apt36k_mask_test.json ctrl data/apt36k_mask/annotations/nb_boxes_gt.json
call :t ..\configs\neighbour-box_hrnet-w32.py H01_hrnet-w32-nbE-100e_ap10k_split1_seed1 work_dirs/APT36K_mask/nbch_d1/H01_seed1 data/apt36k_mask/ apt36k_mask_test.json ctrl data/apt36k_mask/annotations/nb_boxes_d1.json
call :t ..\configs\neighbour-box_hrnet-w32.py H01_hrnet-w32-nbE-100e_ap10k_split1_seed1 work_dirs/APTV2_mask/nbch_d1/H01_seed1 data/aptv2_mask/ aptv2_mask_test.json ctrl data/aptv2_mask/annotations/nb_boxes_d1.json
call :t ..\configs\neighbour-box_hrnet-w32.py H01_hrnet-w32-nbE-100e_ap10k_split1_seed1 work_dirs/E2E_APT/D2/nbch/H01_seed1 data/apt36k_e2e/D2/ e2e_test.json ctrl data/apt36k_e2e/D2/annotations/nb_boxes_d2.json
call :tr ..\configs\neighbour-box_hrnet-w32.py H01_hrnet-w32-nbE-100e_ap10k_split1_seed2 2
call :t ..\configs\neighbour-box_hrnet-w32.py H01_hrnet-w32-nbE-100e_ap10k_split1_seed2 work_dirs/APT36K_mask/nbch_none/H01_seed2 data/apt36k_mask/ apt36k_mask_test.json ctrl None
call :t ..\configs\neighbour-box_hrnet-w32.py H01_hrnet-w32-nbE-100e_ap10k_split1_seed2 work_dirs/APT36K_mask/nbch_gt/H01_seed2 data/apt36k_mask/ apt36k_mask_test.json ctrl data/apt36k_mask/annotations/nb_boxes_gt.json
call :t ..\configs\neighbour-box_hrnet-w32.py H01_hrnet-w32-nbE-100e_ap10k_split1_seed2 work_dirs/APT36K_mask/nbch_d1/H01_seed2 data/apt36k_mask/ apt36k_mask_test.json ctrl data/apt36k_mask/annotations/nb_boxes_d1.json
call :t ..\configs\neighbour-box_hrnet-w32.py H01_hrnet-w32-nbE-100e_ap10k_split1_seed2 work_dirs/APTV2_mask/nbch_d1/H01_seed2 data/aptv2_mask/ aptv2_mask_test.json ctrl data/aptv2_mask/annotations/nb_boxes_d1.json
call :t ..\configs\neighbour-box_hrnet-w32.py H01_hrnet-w32-nbE-100e_ap10k_split1_seed2 work_dirs/E2E_APT/D2/nbch/H01_seed2 data/apt36k_e2e/D2/ e2e_test.json ctrl data/apt36k_e2e/D2/annotations/nb_boxes_d2.json
:after_H01
set WR=work_dirs
set EP=210
echo ===== 4) R08rand seeds 1-2 =====
call :tr ..\configs\random-region_rtmpose-s.py R08rand_rtmpose-s-randombox_ap10k_split1_seed1 1
call :t ..\configs\random-region_rtmpose-s.py R08rand_rtmpose-s-randombox_ap10k_split1_seed1 work_dirs/APT36K_mask/randch/R08rand_seed1 data/apt36k_mask/ apt36k_mask_test.json ctrl None
call :t ..\configs\random-region_rtmpose-s.py R08rand_rtmpose-s-randombox_ap10k_split1_seed1 work_dirs/APTV2_mask/randch/R08rand_seed1 data/aptv2_mask/ aptv2_mask_test.json ctrl None
call :t ..\configs\random-region_rtmpose-s.py R08rand_rtmpose-s-randombox_ap10k_split1_seed1 work_dirs/E2E_APT/D2/randch/R08rand_seed1 data/apt36k_e2e/D2/ e2e_test.json ctrl None
call :tr ..\configs\random-region_rtmpose-s.py R08rand_rtmpose-s-randombox_ap10k_split1_seed2 2
call :t ..\configs\random-region_rtmpose-s.py R08rand_rtmpose-s-randombox_ap10k_split1_seed2 work_dirs/APT36K_mask/randch/R08rand_seed2 data/apt36k_mask/ apt36k_mask_test.json ctrl None
call :t ..\configs\random-region_rtmpose-s.py R08rand_rtmpose-s-randombox_ap10k_split1_seed2 work_dirs/APTV2_mask/randch/R08rand_seed2 data/aptv2_mask/ aptv2_mask_test.json ctrl None
call :t ..\configs\random-region_rtmpose-s.py R08rand_rtmpose-s-randombox_ap10k_split1_seed2 work_dirs/E2E_APT/D2/randch/R08rand_seed2 data/apt36k_e2e/D2/ e2e_test.json ctrl None
echo ===== 5) E09 plain HRNet-W32: missing tests of seed 0, then seeds 1-2 (stored on D:) =====
set EP=100
set ANYCKPT=1
call :t ..\configs\plain_hrnet-w32.py E09_hrnet-w32-100e_ap10k_split1_seed0 work_dirs/APTV2_mask/ctrl/E09_hrnet-w32 data/aptv2_mask/ aptv2_mask_test.json ctrl -
call :t ..\configs\plain_hrnet-w32.py E09_hrnet-w32-100e_ap10k_split1_seed0 work_dirs/E2E_APT/D2/ctrl/E09_hrnet-w32 data/apt36k_e2e/D2/ e2e_test.json ctrl -
call :t ..\configs\teacher_vitpose-b.py E06_vitpose-base-100e_ap10k_split1_seed0 work_dirs/E2E_APT/D2/ctrl/E06_teacher data/apt36k_e2e/D2/ e2e_test.json ctrl -
set ANYCKPT=
set WR=D:/poseproj_runs/pose
call :tr ..\configs\plain_hrnet-w32.py E09_hrnet-w32-100e_ap10k_split1_seed1 1
call :t ..\configs\plain_hrnet-w32.py E09_hrnet-w32-100e_ap10k_split1_seed1 work_dirs/APT36K_mask/ctrl/E09_hrnet-w32_seed1 data/apt36k_mask/ apt36k_mask_test.json ctrl -
call :t ..\configs\plain_hrnet-w32.py E09_hrnet-w32-100e_ap10k_split1_seed1 work_dirs/APTV2_mask/ctrl/E09_hrnet-w32_seed1 data/aptv2_mask/ aptv2_mask_test.json ctrl -
call :t ..\configs\plain_hrnet-w32.py E09_hrnet-w32-100e_ap10k_split1_seed1 work_dirs/E2E_APT/D2/ctrl/E09_hrnet-w32_seed1 data/apt36k_e2e/D2/ e2e_test.json ctrl -
call :tr ..\configs\plain_hrnet-w32.py E09_hrnet-w32-100e_ap10k_split1_seed2 2
call :t ..\configs\plain_hrnet-w32.py E09_hrnet-w32-100e_ap10k_split1_seed2 work_dirs/APT36K_mask/ctrl/E09_hrnet-w32_seed2 data/apt36k_mask/ apt36k_mask_test.json ctrl -
call :t ..\configs\plain_hrnet-w32.py E09_hrnet-w32-100e_ap10k_split1_seed2 work_dirs/APTV2_mask/ctrl/E09_hrnet-w32_seed2 data/aptv2_mask/ aptv2_mask_test.json ctrl -
call :t ..\configs\plain_hrnet-w32.py E09_hrnet-w32-100e_ap10k_split1_seed2 work_dirs/E2E_APT/D2/ctrl/E09_hrnet-w32_seed2 data/apt36k_e2e/D2/ e2e_test.json ctrl -
echo ===== 6) E06 plain ViTPose-B seeds 1-2 (stored on D:) =====
set KEEP=default_hooks.checkpoint.max_keep_ckpts=1 default_hooks.checkpoint.interval=10
call :tr ..\configs\teacher_vitpose-b.py E06_vitpose-base-100e_ap10k_split1_seed1 1
call :t ..\configs\teacher_vitpose-b.py E06_vitpose-base-100e_ap10k_split1_seed1 work_dirs/APT36K_mask/ctrl/E06_teacher_seed1 data/apt36k_mask/ apt36k_mask_test.json ctrl -
call :t ..\configs\teacher_vitpose-b.py E06_vitpose-base-100e_ap10k_split1_seed1 work_dirs/APTV2_mask/ctrl/E06_teacher_seed1 data/aptv2_mask/ aptv2_mask_test.json ctrl -
call :t ..\configs\teacher_vitpose-b.py E06_vitpose-base-100e_ap10k_split1_seed1 work_dirs/E2E_APT/D2/ctrl/E06_teacher_seed1 data/apt36k_e2e/D2/ e2e_test.json ctrl -
call :tr ..\configs\teacher_vitpose-b.py E06_vitpose-base-100e_ap10k_split1_seed2 2
call :t ..\configs\teacher_vitpose-b.py E06_vitpose-base-100e_ap10k_split1_seed2 work_dirs/APT36K_mask/ctrl/E06_teacher_seed2 data/apt36k_mask/ apt36k_mask_test.json ctrl -
call :t ..\configs\teacher_vitpose-b.py E06_vitpose-base-100e_ap10k_split1_seed2 work_dirs/APTV2_mask/ctrl/E06_teacher_seed2 data/aptv2_mask/ aptv2_mask_test.json ctrl -
call :t ..\configs\teacher_vitpose-b.py E06_vitpose-base-100e_ap10k_split1_seed2 work_dirs/E2E_APT/D2/ctrl/E06_teacher_seed2 data/apt36k_e2e/D2/ e2e_test.json ctrl -
set KEEP=
set WR=work_dirs
set EP=210
echo ===== 7) R05os, R05sy seeds 1-2 =====
call :tr ..\configs\neighbour-box-oversampling_rtmpose-s.py R05os_rtmpose-s-nbE-oversample_ap10k_split1_seed1 1
call :t ..\configs\neighbour-box-oversampling_rtmpose-s.py R05os_rtmpose-s-nbE-oversample_ap10k_split1_seed1 work_dirs/APT36K_mask/nbch_none/R05os_seed1 data/apt36k_mask/ apt36k_mask_test.json ctrl None
call :t ..\configs\neighbour-box-oversampling_rtmpose-s.py R05os_rtmpose-s-nbE-oversample_ap10k_split1_seed1 work_dirs/APT36K_mask/nbch_gt/R05os_seed1 data/apt36k_mask/ apt36k_mask_test.json ctrl data/apt36k_mask/annotations/nb_boxes_gt.json
call :t ..\configs\neighbour-box-oversampling_rtmpose-s.py R05os_rtmpose-s-nbE-oversample_ap10k_split1_seed1 work_dirs/APT36K_mask/nbch_d1/R05os_seed1 data/apt36k_mask/ apt36k_mask_test.json ctrl data/apt36k_mask/annotations/nb_boxes_d1.json
call :t ..\configs\neighbour-box-oversampling_rtmpose-s.py R05os_rtmpose-s-nbE-oversample_ap10k_split1_seed1 work_dirs/APTV2_mask/nbch_d1/R05os_seed1 data/aptv2_mask/ aptv2_mask_test.json ctrl data/aptv2_mask/annotations/nb_boxes_d1.json
call :t ..\configs\neighbour-box-oversampling_rtmpose-s.py R05os_rtmpose-s-nbE-oversample_ap10k_split1_seed1 work_dirs/E2E_APT/D2/nbch/R05os_seed1 data/apt36k_e2e/D2/ e2e_test.json ctrl data/apt36k_e2e/D2/annotations/nb_boxes_d2.json
call :tr ..\configs\neighbour-box-oversampling_rtmpose-s.py R05os_rtmpose-s-nbE-oversample_ap10k_split1_seed2 2
call :t ..\configs\neighbour-box-oversampling_rtmpose-s.py R05os_rtmpose-s-nbE-oversample_ap10k_split1_seed2 work_dirs/APT36K_mask/nbch_none/R05os_seed2 data/apt36k_mask/ apt36k_mask_test.json ctrl None
call :t ..\configs\neighbour-box-oversampling_rtmpose-s.py R05os_rtmpose-s-nbE-oversample_ap10k_split1_seed2 work_dirs/APT36K_mask/nbch_gt/R05os_seed2 data/apt36k_mask/ apt36k_mask_test.json ctrl data/apt36k_mask/annotations/nb_boxes_gt.json
call :t ..\configs\neighbour-box-oversampling_rtmpose-s.py R05os_rtmpose-s-nbE-oversample_ap10k_split1_seed2 work_dirs/APT36K_mask/nbch_d1/R05os_seed2 data/apt36k_mask/ apt36k_mask_test.json ctrl data/apt36k_mask/annotations/nb_boxes_d1.json
call :t ..\configs\neighbour-box-oversampling_rtmpose-s.py R05os_rtmpose-s-nbE-oversample_ap10k_split1_seed2 work_dirs/APTV2_mask/nbch_d1/R05os_seed2 data/aptv2_mask/ aptv2_mask_test.json ctrl data/aptv2_mask/annotations/nb_boxes_d1.json
call :t ..\configs\neighbour-box-oversampling_rtmpose-s.py R05os_rtmpose-s-nbE-oversample_ap10k_split1_seed2 work_dirs/E2E_APT/D2/nbch/R05os_seed2 data/apt36k_e2e/D2/ e2e_test.json ctrl data/apt36k_e2e/D2/annotations/nb_boxes_d2.json
call :tr ..\configs\neighbour-box-synthetic-overlap_rtmpose-s.py R05sy_rtmpose-s-nbE-synthoverlap_ap10k_split1_seed1 1
call :t ..\configs\neighbour-box-synthetic-overlap_rtmpose-s.py R05sy_rtmpose-s-nbE-synthoverlap_ap10k_split1_seed1 work_dirs/APT36K_mask/nbch_none/R05sy_seed1 data/apt36k_mask/ apt36k_mask_test.json ctrl None
call :t ..\configs\neighbour-box-synthetic-overlap_rtmpose-s.py R05sy_rtmpose-s-nbE-synthoverlap_ap10k_split1_seed1 work_dirs/APT36K_mask/nbch_gt/R05sy_seed1 data/apt36k_mask/ apt36k_mask_test.json ctrl data/apt36k_mask/annotations/nb_boxes_gt.json
call :t ..\configs\neighbour-box-synthetic-overlap_rtmpose-s.py R05sy_rtmpose-s-nbE-synthoverlap_ap10k_split1_seed1 work_dirs/APT36K_mask/nbch_d1/R05sy_seed1 data/apt36k_mask/ apt36k_mask_test.json ctrl data/apt36k_mask/annotations/nb_boxes_d1.json
call :t ..\configs\neighbour-box-synthetic-overlap_rtmpose-s.py R05sy_rtmpose-s-nbE-synthoverlap_ap10k_split1_seed1 work_dirs/APTV2_mask/nbch_d1/R05sy_seed1 data/aptv2_mask/ aptv2_mask_test.json ctrl data/aptv2_mask/annotations/nb_boxes_d1.json
call :t ..\configs\neighbour-box-synthetic-overlap_rtmpose-s.py R05sy_rtmpose-s-nbE-synthoverlap_ap10k_split1_seed1 work_dirs/E2E_APT/D2/nbch/R05sy_seed1 data/apt36k_e2e/D2/ e2e_test.json ctrl data/apt36k_e2e/D2/annotations/nb_boxes_d2.json
call :tr ..\configs\neighbour-box-synthetic-overlap_rtmpose-s.py R05sy_rtmpose-s-nbE-synthoverlap_ap10k_split1_seed2 2
call :t ..\configs\neighbour-box-synthetic-overlap_rtmpose-s.py R05sy_rtmpose-s-nbE-synthoverlap_ap10k_split1_seed2 work_dirs/APT36K_mask/nbch_none/R05sy_seed2 data/apt36k_mask/ apt36k_mask_test.json ctrl None
call :t ..\configs\neighbour-box-synthetic-overlap_rtmpose-s.py R05sy_rtmpose-s-nbE-synthoverlap_ap10k_split1_seed2 work_dirs/APT36K_mask/nbch_gt/R05sy_seed2 data/apt36k_mask/ apt36k_mask_test.json ctrl data/apt36k_mask/annotations/nb_boxes_gt.json
call :t ..\configs\neighbour-box-synthetic-overlap_rtmpose-s.py R05sy_rtmpose-s-nbE-synthoverlap_ap10k_split1_seed2 work_dirs/APT36K_mask/nbch_d1/R05sy_seed2 data/apt36k_mask/ apt36k_mask_test.json ctrl data/apt36k_mask/annotations/nb_boxes_d1.json
call :t ..\configs\neighbour-box-synthetic-overlap_rtmpose-s.py R05sy_rtmpose-s-nbE-synthoverlap_ap10k_split1_seed2 work_dirs/APTV2_mask/nbch_d1/R05sy_seed2 data/aptv2_mask/ aptv2_mask_test.json ctrl data/aptv2_mask/annotations/nb_boxes_d1.json
call :t ..\configs\neighbour-box-synthetic-overlap_rtmpose-s.py R05sy_rtmpose-s-nbE-synthoverlap_ap10k_split1_seed2 work_dirs/E2E_APT/D2/nbch/R05sy_seed2 data/apt36k_e2e/D2/ e2e_test.json ctrl data/apt36k_e2e/D2/annotations/nb_boxes_d2.json
echo Queue done
call :beep
pause
goto :eof

:beep
for /l %%i in (1,1,5) do powershell -NoProfile -Command "[console]::beep(1000,400); [console]::beep(1500,400)"
goto :eof

:beep1
powershell -NoProfile -Command "[console]::beep(600,700)"
goto :eof

:tr
REM %1 config %2 run name %3 seed ; uses WR (root of the run folders), EP (epochs), keep (extra options)
set WRB=%WR:/=\%
echo ===== train %2 (seed %3) in %WR% =====
if exist %WRB%\%2\epoch_%EP%.pth goto tr_test
python tools\train.py %1 --resume --cfg-options randomness.seed=%3 work_dir=%WR%/%2 train_dataloader.num_workers=4 val_dataloader.num_workers=0 val_dataloader.persistent_workers=False test_dataloader.num_workers=2 %KEEP%
if not exist %WRB%\%2\epoch_%EP%.pth (echo TRAINING NOT FINISHED for %2 - continuing with the next & call :beep1 & goto :eof)
:tr_test
if not exist %WRB%\%2\test\*.py for %%f in (%WRB%\%2\best_coco_AP_epoch_*.pth) do python tools\test.py %1 %%f --work-dir %WR%/%2/test --cfg-options test_dataloader.num_workers=2
goto :eof

:t
set WRB=%WR:/=\%
set O=%3
set OB=%O:/=\%
if exist %OB%\preds.keypoints.json (echo skip %3 & goto :eof)
if not defined ANYCKPT if not exist %WRB%\%2\epoch_%EP%.pth (echo no finished model in %2 - skipped & goto :eof)
if not exist %WRB%\%2\best_coco_AP_epoch_*.pth (echo no checkpoint in %2 - skipped & goto :eof)
echo ===== %3 =====
set BX=
if not "%7"=="-" set BX=test_dataloader.dataset.pipeline.2.ann_file=None test_dataloader.dataset.pipeline.2.box_file=%7
for %%f in (%WRB%\%2\best_coco_AP_epoch_*.pth) do python tools\test.py %1 %%f --work-dir %3 --cfg-options test_dataloader.dataset.data_root=%4 test_dataloader.dataset.ann_file=annotations/%5 test_dataloader.dataset.data_prefix.img=images/%6/ test_evaluator.ann_file=%4annotations/%5 test_evaluator.nms_mode=none test_evaluator.outfile_prefix=%3/preds test_dataloader.num_workers=2 %BX% %EXTRA%
goto :eof
