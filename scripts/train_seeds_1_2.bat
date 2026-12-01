@echo off
REM seeds 1 and 2 for the single-seed rows named by the . 8 trainings, about 16 h.
REM Restart-safe: run it again after any stop. Order: E05ns (plain without crop shift/scale), R08rand (random-region control),
REM R05os (overlap oversampling), R05sy (synthetic overlap). Same tests as their seed 0. Beeps at the end. Then.
cd /d C:\poseproj\mmpose
call "%USERPROFILE%\miniconda3\Scripts\activate.bat" mmpose
python -c "import mmpose, torch; print('mmpose env OK, CUDA:', torch.cuda.is_available())"
if errorlevel 1 (echo The mmpose environment did not activate - nothing was run. & call :beep & pause & goto :eof)
set EXTRA=
call :tr ..\configs\plain-no-shift-scale_rtmpose-s.py E05ns_rtmpose-s-noshiftscale_ap10k_split1_seed1 1
call :t ..\configs\plain-no-shift-scale_rtmpose-s.py E05ns_rtmpose-s-noshiftscale_ap10k_split1_seed1 work_dirs/APT36K_mask/ctrl/E05ns_seed1 data/apt36k_mask/ apt36k_mask_test.json ctrl -
call :t ..\configs\plain-no-shift-scale_rtmpose-s.py E05ns_rtmpose-s-noshiftscale_ap10k_split1_seed1 work_dirs/APTV2_mask/ctrl/E05ns_seed1 data/aptv2_mask/ aptv2_mask_test.json ctrl -
call :t ..\configs\plain-no-shift-scale_rtmpose-s.py E05ns_rtmpose-s-noshiftscale_ap10k_split1_seed1 work_dirs/E2E_APT/D2/ctrl/E05ns_seed1 data/apt36k_e2e/D2/ e2e_test.json ctrl -
call :tr ..\configs\plain-no-shift-scale_rtmpose-s.py E05ns_rtmpose-s-noshiftscale_ap10k_split1_seed2 2
call :t ..\configs\plain-no-shift-scale_rtmpose-s.py E05ns_rtmpose-s-noshiftscale_ap10k_split1_seed2 work_dirs/APT36K_mask/ctrl/E05ns_seed2 data/apt36k_mask/ apt36k_mask_test.json ctrl -
call :t ..\configs\plain-no-shift-scale_rtmpose-s.py E05ns_rtmpose-s-noshiftscale_ap10k_split1_seed2 work_dirs/APTV2_mask/ctrl/E05ns_seed2 data/aptv2_mask/ aptv2_mask_test.json ctrl -
call :t ..\configs\plain-no-shift-scale_rtmpose-s.py E05ns_rtmpose-s-noshiftscale_ap10k_split1_seed2 work_dirs/E2E_APT/D2/ctrl/E05ns_seed2 data/apt36k_e2e/D2/ e2e_test.json ctrl -
call :tr ..\configs\random-region_rtmpose-s.py R08rand_rtmpose-s-randombox_ap10k_split1_seed1 1
call :t ..\configs\random-region_rtmpose-s.py R08rand_rtmpose-s-randombox_ap10k_split1_seed1 work_dirs/APT36K_mask/randch/R08rand_seed1 data/apt36k_mask/ apt36k_mask_test.json ctrl None
call :t ..\configs\random-region_rtmpose-s.py R08rand_rtmpose-s-randombox_ap10k_split1_seed1 work_dirs/APTV2_mask/randch/R08rand_seed1 data/aptv2_mask/ aptv2_mask_test.json ctrl None
call :t ..\configs\random-region_rtmpose-s.py R08rand_rtmpose-s-randombox_ap10k_split1_seed1 work_dirs/E2E_APT/D2/randch/R08rand_seed1 data/apt36k_e2e/D2/ e2e_test.json ctrl None
call :tr ..\configs\random-region_rtmpose-s.py R08rand_rtmpose-s-randombox_ap10k_split1_seed2 2
call :t ..\configs\random-region_rtmpose-s.py R08rand_rtmpose-s-randombox_ap10k_split1_seed2 work_dirs/APT36K_mask/randch/R08rand_seed2 data/apt36k_mask/ apt36k_mask_test.json ctrl None
call :t ..\configs\random-region_rtmpose-s.py R08rand_rtmpose-s-randombox_ap10k_split1_seed2 work_dirs/APTV2_mask/randch/R08rand_seed2 data/aptv2_mask/ aptv2_mask_test.json ctrl None
call :t ..\configs\random-region_rtmpose-s.py R08rand_rtmpose-s-randombox_ap10k_split1_seed2 work_dirs/E2E_APT/D2/randch/R08rand_seed2 data/apt36k_e2e/D2/ e2e_test.json ctrl None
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
echo seed queue done
call :beep
pause
goto :eof

:beep
pause
goto :eof

:beep
for /l %%i in (1,1,5) do powershell -NoProfile -Command "[console]::beep(1000,400); [console]::beep(1500,400)"
goto :eof

:beep1
powershell -NoProfile -Command "[console]::beep(600,700)"
goto :eof

:tr
echo ===== train %2 (seed %3) =====
if exist work_dirs\%2\epoch_210.pth goto tr_test
python tools\train.py %1 --resume --cfg-options randomness.seed=%3 work_dir=work_dirs/%2 train_dataloader.num_workers=4 val_dataloader.num_workers=0 val_dataloader.persistent_workers=False test_dataloader.num_workers=2
if not exist work_dirs\%2\epoch_210.pth (echo TRAINING NOT FINISHED for %2 - continuing with the next & call :beep1 & goto :eof)
:tr_test
if not exist work_dirs\%2\test\*.py for %%f in (work_dirs\%2\best_coco_AP_epoch_*.pth) do python tools\test.py %1 %%f --work-dir work_dirs/%2/test --cfg-options test_dataloader.num_workers=2
goto :eof

:t
set O=%3
set OB=%O:/=\%
if exist %OB%\preds.keypoints.json (echo skip %3 & goto :eof)
if not exist work_dirs\%2\epoch_210.pth (echo no finished model in %2 - skipped & goto :eof)
echo ===== %3 =====
set BX=
if not "%7"=="-" set BX=test_dataloader.dataset.pipeline.2.ann_file=None test_dataloader.dataset.pipeline.2.box_file=%7
for %%f in (work_dirs\%2\best_coco_AP_epoch_*.pth) do python tools\test.py %1 %%f --work-dir %3 --cfg-options test_dataloader.dataset.data_root=%4 test_dataloader.dataset.ann_file=annotations/%5 test_dataloader.dataset.data_prefix.img=images/%6/ test_evaluator.ann_file=%4annotations/%5 test_evaluator.nms_mode=none test_evaluator.outfile_prefix=%3/preds test_dataloader.num_workers=2 %BX% %EXTRA%
goto :eof
