@echo off
REM Training queue: one seed of each model first, then the remaining seeds. About 11 h for pass 1, 27 h in all. Restart-safe: run it again after any stop; finished parts are skipped. Ctrl+C stops it.
REM Order (most important first):
REM 0) 2-epoch checks of the new configs (R10ws, T01a, T02a, E04sy); a failed check only skips its own group (one low beep)
REM pass 1: R10ws seed 0 (wrong-size box control) - T01a, T01b (plain, AP-10K + half of APT-36K) - E04os seed 0 - E04sy seed 0 -> three short beeps
REM pass 2: T02a, T02b (neighbour-box model on the halves) - R10ws seeds 1-2 - E04os seeds 1-2 - E04sy seeds 1-2 -> long beeps
REM Beeps at the end. Then.
cd /d C:\poseproj\mmpose
call "%USERPROFILE%\miniconda3\Scripts\activate.bat" mmpose
python -c "import mmpose, torch; print('mmpose env OK, CUDA:', torch.cuda.is_available())"
if errorlevel 1 (echo The mmpose environment did not activate - nothing was run. & call :beep & pause & goto :eof)
set EXTRA=
set ANYCKPT=
set KEEP=
set WR=D:/poseproj_runs/pose
set EP=210
REM run folders go to D: (C: has under 6 GB free); the small result files stay in C:\poseproj\mmpose\work_dirs
echo ===== 0) 2-epoch checks =====
set BAD_R10ws=
if not exist work_dirs\check_wrong-size-box_rtmpose-s\epoch_2.pth python tools\train.py ..\configs\check_wrong-size-box_rtmpose-s.py --cfg-options train_dataloader.num_workers=4 val_dataloader.num_workers=0 val_dataloader.persistent_workers=False test_dataloader.num_workers=2
if not exist work_dirs\check_wrong-size-box_rtmpose-s\epoch_2.pth (echo CHECK FAILED for R10ws - its group will be skipped & set BAD_R10ws=1 & call :beep1)
set BAD_T01a=
if not exist work_dirs\check_overlap-rich-plain-foldA_rtmpose-s\epoch_2.pth python tools\train.py ..\configs\check_overlap-rich-plain-foldA_rtmpose-s.py --cfg-options train_dataloader.num_workers=4 val_dataloader.num_workers=0 val_dataloader.persistent_workers=False test_dataloader.num_workers=2
if not exist work_dirs\check_overlap-rich-plain-foldA_rtmpose-s\epoch_2.pth (echo CHECK FAILED for T01a - its group will be skipped & set BAD_T01a=1 & call :beep1)
set BAD_T02a=
if not exist work_dirs\check_overlap-rich-neighbour-box-foldA_rtmpose-s\epoch_2.pth python tools\train.py ..\configs\check_overlap-rich-neighbour-box-foldA_rtmpose-s.py --cfg-options train_dataloader.num_workers=4 val_dataloader.num_workers=0 val_dataloader.persistent_workers=False test_dataloader.num_workers=2
if not exist work_dirs\check_overlap-rich-neighbour-box-foldA_rtmpose-s\epoch_2.pth (echo CHECK FAILED for T02a - its group will be skipped & set BAD_T02a=1 & call :beep1)
set BAD_E04sy=
if not exist work_dirs\check_synthetic-overlap_rtmpose-s\epoch_2.pth python tools\train.py ..\configs\check_synthetic-overlap_rtmpose-s.py --cfg-options train_dataloader.num_workers=4 val_dataloader.num_workers=0 val_dataloader.persistent_workers=False test_dataloader.num_workers=2
if not exist work_dirs\check_synthetic-overlap_rtmpose-s\epoch_2.pth (echo CHECK FAILED for E04sy - its group will be skipped & set BAD_E04sy=1 & call :beep1)
echo ===== pass 1: one training of each experiment (about 11 h) =====
if defined BAD_R10ws (echo R10ws_rtmpose-s-wrongsize_ap10k_split1_seed0 skipped: its check failed) else (call :g01)
if defined BAD_T01a (echo T01a_rtmpose-s_ap10k-plus-apt36kA_seed0 skipped: its check failed) else (call :g02)
if defined BAD_T01a (echo T01b_rtmpose-s_ap10k-plus-apt36kB_seed0 skipped: its check failed) else (call :g03)
call :g04
if defined BAD_E04sy (echo E04sy_rtmpose-s-synthoverlap_ap10k_split1_seed0 skipped: its check failed) else (call :g05)
echo pass 1 done the remaining seeds continue
powershell -NoProfile -Command "[console]::beep(1000,400); [console]::beep(1500,400); [console]::beep(1000,400)"
echo ===== pass 2: neighbour-box model on the two halves, then the remaining seeds (about 16 h) =====
if defined BAD_T02a (echo T02a_rtmpose-s-nbE_ap10k-plus-apt36kA_seed0 skipped: its check failed) else (call :g06)
if defined BAD_T02a (echo T02b_rtmpose-s-nbE_ap10k-plus-apt36kB_seed0 skipped: its check failed) else (call :g07)
if defined BAD_R10ws (echo R10ws_rtmpose-s-wrongsize_ap10k_split1_seed1 skipped: its check failed) else (call :g08)
if defined BAD_R10ws (echo R10ws_rtmpose-s-wrongsize_ap10k_split1_seed2 skipped: its check failed) else (call :g09)
call :g10
call :g11
if defined BAD_E04sy (echo E04sy_rtmpose-s-synthoverlap_ap10k_split1_seed1 skipped: its check failed) else (call :g12)
if defined BAD_E04sy (echo E04sy_rtmpose-s-synthoverlap_ap10k_split1_seed2 skipped: its check failed) else (call :g13)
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


:g01
call :tr ..\configs\wrong-size-box_rtmpose-s.py R10ws_rtmpose-s-wrongsize_ap10k_split1_seed0 0
call :t ..\configs\wrong-size-box_rtmpose-s.py R10ws_rtmpose-s-wrongsize_ap10k_split1_seed0 work_dirs/APT36K_mask/ownch/R10ws data/apt36k_mask/ apt36k_mask_test.json ctrl None
call :t ..\configs\wrong-size-box_rtmpose-s.py R10ws_rtmpose-s-wrongsize_ap10k_split1_seed0 work_dirs/APTV2_mask/ownch/R10ws data/aptv2_mask/ aptv2_mask_test.json ctrl None
call :t ..\configs\wrong-size-box_rtmpose-s.py R10ws_rtmpose-s-wrongsize_ap10k_split1_seed0 work_dirs/E2E_APT/D2/ownch/R10ws data/apt36k_e2e/D2/ e2e_test.json ctrl None
goto :eof

:g02
call :tr ..\configs\overlap-rich-plain-foldA_rtmpose-s.py T01a_rtmpose-s_ap10k-plus-apt36kA_seed0 0
call :t ..\configs\overlap-rich-plain-foldA_rtmpose-s.py T01a_rtmpose-s_ap10k-plus-apt36kA_seed0 work_dirs/APT36K_mask/ctrl/T01a data/apt36k_mask/ apt36k_mask_test.json ctrl -
call :t ..\configs\overlap-rich-plain-foldA_rtmpose-s.py T01a_rtmpose-s_ap10k-plus-apt36kA_seed0 work_dirs/APTV2_mask/ctrl/T01a data/aptv2_mask/ aptv2_mask_test.json ctrl -
call :t ..\configs\overlap-rich-plain-foldA_rtmpose-s.py T01a_rtmpose-s_ap10k-plus-apt36kA_seed0 work_dirs/E2E_APT/D2/ctrl/T01a data/apt36k_e2e/D2/ e2e_test.json ctrl -
goto :eof

:g03
call :tr ..\configs\overlap-rich-plain-foldB_rtmpose-s.py T01b_rtmpose-s_ap10k-plus-apt36kB_seed0 0
call :t ..\configs\overlap-rich-plain-foldB_rtmpose-s.py T01b_rtmpose-s_ap10k-plus-apt36kB_seed0 work_dirs/APT36K_mask/ctrl/T01b data/apt36k_mask/ apt36k_mask_test.json ctrl -
call :t ..\configs\overlap-rich-plain-foldB_rtmpose-s.py T01b_rtmpose-s_ap10k-plus-apt36kB_seed0 work_dirs/APTV2_mask/ctrl/T01b data/aptv2_mask/ aptv2_mask_test.json ctrl -
call :t ..\configs\overlap-rich-plain-foldB_rtmpose-s.py T01b_rtmpose-s_ap10k-plus-apt36kB_seed0 work_dirs/E2E_APT/D2/ctrl/T01b data/apt36k_e2e/D2/ e2e_test.json ctrl -
goto :eof

:g04
call :tr ..\configs\oversampling_rtmpose-s.py E04os_rtmpose-s-oversample_ap10k_split1_seed0 0
call :t ..\configs\oversampling_rtmpose-s.py E04os_rtmpose-s-oversample_ap10k_split1_seed0 work_dirs/APT36K_mask/ctrl/E04os data/apt36k_mask/ apt36k_mask_test.json ctrl -
call :t ..\configs\oversampling_rtmpose-s.py E04os_rtmpose-s-oversample_ap10k_split1_seed0 work_dirs/APTV2_mask/ctrl/E04os data/aptv2_mask/ aptv2_mask_test.json ctrl -
call :t ..\configs\oversampling_rtmpose-s.py E04os_rtmpose-s-oversample_ap10k_split1_seed0 work_dirs/E2E_APT/D2/ctrl/E04os data/apt36k_e2e/D2/ e2e_test.json ctrl -
goto :eof

:g05
call :tr ..\configs\synthetic-overlap_rtmpose-s.py E04sy_rtmpose-s-synthoverlap_ap10k_split1_seed0 0
call :t ..\configs\synthetic-overlap_rtmpose-s.py E04sy_rtmpose-s-synthoverlap_ap10k_split1_seed0 work_dirs/APT36K_mask/ctrl/E04sy data/apt36k_mask/ apt36k_mask_test.json ctrl -
call :t ..\configs\synthetic-overlap_rtmpose-s.py E04sy_rtmpose-s-synthoverlap_ap10k_split1_seed0 work_dirs/APTV2_mask/ctrl/E04sy data/aptv2_mask/ aptv2_mask_test.json ctrl -
call :t ..\configs\synthetic-overlap_rtmpose-s.py E04sy_rtmpose-s-synthoverlap_ap10k_split1_seed0 work_dirs/E2E_APT/D2/ctrl/E04sy data/apt36k_e2e/D2/ e2e_test.json ctrl -
goto :eof

:g06
call :tr ..\configs\overlap-rich-neighbour-box-foldA_rtmpose-s.py T02a_rtmpose-s-nbE_ap10k-plus-apt36kA_seed0 0
call :t ..\configs\overlap-rich-neighbour-box-foldA_rtmpose-s.py T02a_rtmpose-s-nbE_ap10k-plus-apt36kA_seed0 work_dirs/APT36K_mask/nbch_d1/T02a data/apt36k_mask/ apt36k_mask_test.json ctrl data/apt36k_mask/annotations/nb_boxes_d1.json
call :t ..\configs\overlap-rich-neighbour-box-foldA_rtmpose-s.py T02a_rtmpose-s-nbE_ap10k-plus-apt36kA_seed0 work_dirs/APT36K_mask/nbch_gt/T02a data/apt36k_mask/ apt36k_mask_test.json ctrl data/apt36k_mask/annotations/nb_boxes_gt.json
call :t ..\configs\overlap-rich-neighbour-box-foldA_rtmpose-s.py T02a_rtmpose-s-nbE_ap10k-plus-apt36kA_seed0 work_dirs/APT36K_mask/nbch_none/T02a data/apt36k_mask/ apt36k_mask_test.json ctrl None
call :t ..\configs\overlap-rich-neighbour-box-foldA_rtmpose-s.py T02a_rtmpose-s-nbE_ap10k-plus-apt36kA_seed0 work_dirs/APTV2_mask/nbch_d1/T02a data/aptv2_mask/ aptv2_mask_test.json ctrl data/aptv2_mask/annotations/nb_boxes_d1.json
call :t ..\configs\overlap-rich-neighbour-box-foldA_rtmpose-s.py T02a_rtmpose-s-nbE_ap10k-plus-apt36kA_seed0 work_dirs/E2E_APT/D2/nbch/T02a data/apt36k_e2e/D2/ e2e_test.json ctrl data/apt36k_e2e/D2/annotations/nb_boxes_d2.json
goto :eof

:g07
call :tr ..\configs\overlap-rich-neighbour-box-foldB_rtmpose-s.py T02b_rtmpose-s-nbE_ap10k-plus-apt36kB_seed0 0
call :t ..\configs\overlap-rich-neighbour-box-foldB_rtmpose-s.py T02b_rtmpose-s-nbE_ap10k-plus-apt36kB_seed0 work_dirs/APT36K_mask/nbch_d1/T02b data/apt36k_mask/ apt36k_mask_test.json ctrl data/apt36k_mask/annotations/nb_boxes_d1.json
call :t ..\configs\overlap-rich-neighbour-box-foldB_rtmpose-s.py T02b_rtmpose-s-nbE_ap10k-plus-apt36kB_seed0 work_dirs/APT36K_mask/nbch_gt/T02b data/apt36k_mask/ apt36k_mask_test.json ctrl data/apt36k_mask/annotations/nb_boxes_gt.json
call :t ..\configs\overlap-rich-neighbour-box-foldB_rtmpose-s.py T02b_rtmpose-s-nbE_ap10k-plus-apt36kB_seed0 work_dirs/APT36K_mask/nbch_none/T02b data/apt36k_mask/ apt36k_mask_test.json ctrl None
call :t ..\configs\overlap-rich-neighbour-box-foldB_rtmpose-s.py T02b_rtmpose-s-nbE_ap10k-plus-apt36kB_seed0 work_dirs/APTV2_mask/nbch_d1/T02b data/aptv2_mask/ aptv2_mask_test.json ctrl data/aptv2_mask/annotations/nb_boxes_d1.json
call :t ..\configs\overlap-rich-neighbour-box-foldB_rtmpose-s.py T02b_rtmpose-s-nbE_ap10k-plus-apt36kB_seed0 work_dirs/E2E_APT/D2/nbch/T02b data/apt36k_e2e/D2/ e2e_test.json ctrl data/apt36k_e2e/D2/annotations/nb_boxes_d2.json
goto :eof

:g08
call :tr ..\configs\wrong-size-box_rtmpose-s.py R10ws_rtmpose-s-wrongsize_ap10k_split1_seed1 1
call :t ..\configs\wrong-size-box_rtmpose-s.py R10ws_rtmpose-s-wrongsize_ap10k_split1_seed1 work_dirs/APT36K_mask/ownch/R10ws_seed1 data/apt36k_mask/ apt36k_mask_test.json ctrl None
call :t ..\configs\wrong-size-box_rtmpose-s.py R10ws_rtmpose-s-wrongsize_ap10k_split1_seed1 work_dirs/APTV2_mask/ownch/R10ws_seed1 data/aptv2_mask/ aptv2_mask_test.json ctrl None
call :t ..\configs\wrong-size-box_rtmpose-s.py R10ws_rtmpose-s-wrongsize_ap10k_split1_seed1 work_dirs/E2E_APT/D2/ownch/R10ws_seed1 data/apt36k_e2e/D2/ e2e_test.json ctrl None
goto :eof

:g09
call :tr ..\configs\wrong-size-box_rtmpose-s.py R10ws_rtmpose-s-wrongsize_ap10k_split1_seed2 2
call :t ..\configs\wrong-size-box_rtmpose-s.py R10ws_rtmpose-s-wrongsize_ap10k_split1_seed2 work_dirs/APT36K_mask/ownch/R10ws_seed2 data/apt36k_mask/ apt36k_mask_test.json ctrl None
call :t ..\configs\wrong-size-box_rtmpose-s.py R10ws_rtmpose-s-wrongsize_ap10k_split1_seed2 work_dirs/APTV2_mask/ownch/R10ws_seed2 data/aptv2_mask/ aptv2_mask_test.json ctrl None
call :t ..\configs\wrong-size-box_rtmpose-s.py R10ws_rtmpose-s-wrongsize_ap10k_split1_seed2 work_dirs/E2E_APT/D2/ownch/R10ws_seed2 data/apt36k_e2e/D2/ e2e_test.json ctrl None
goto :eof

:g10
call :tr ..\configs\oversampling_rtmpose-s.py E04os_rtmpose-s-oversample_ap10k_split1_seed1 1
call :t ..\configs\oversampling_rtmpose-s.py E04os_rtmpose-s-oversample_ap10k_split1_seed1 work_dirs/APT36K_mask/ctrl/E04os_seed1 data/apt36k_mask/ apt36k_mask_test.json ctrl -
call :t ..\configs\oversampling_rtmpose-s.py E04os_rtmpose-s-oversample_ap10k_split1_seed1 work_dirs/APTV2_mask/ctrl/E04os_seed1 data/aptv2_mask/ aptv2_mask_test.json ctrl -
call :t ..\configs\oversampling_rtmpose-s.py E04os_rtmpose-s-oversample_ap10k_split1_seed1 work_dirs/E2E_APT/D2/ctrl/E04os_seed1 data/apt36k_e2e/D2/ e2e_test.json ctrl -
goto :eof

:g11
call :tr ..\configs\oversampling_rtmpose-s.py E04os_rtmpose-s-oversample_ap10k_split1_seed2 2
call :t ..\configs\oversampling_rtmpose-s.py E04os_rtmpose-s-oversample_ap10k_split1_seed2 work_dirs/APT36K_mask/ctrl/E04os_seed2 data/apt36k_mask/ apt36k_mask_test.json ctrl -
call :t ..\configs\oversampling_rtmpose-s.py E04os_rtmpose-s-oversample_ap10k_split1_seed2 work_dirs/APTV2_mask/ctrl/E04os_seed2 data/aptv2_mask/ aptv2_mask_test.json ctrl -
call :t ..\configs\oversampling_rtmpose-s.py E04os_rtmpose-s-oversample_ap10k_split1_seed2 work_dirs/E2E_APT/D2/ctrl/E04os_seed2 data/apt36k_e2e/D2/ e2e_test.json ctrl -
goto :eof

:g12
call :tr ..\configs\synthetic-overlap_rtmpose-s.py E04sy_rtmpose-s-synthoverlap_ap10k_split1_seed1 1
call :t ..\configs\synthetic-overlap_rtmpose-s.py E04sy_rtmpose-s-synthoverlap_ap10k_split1_seed1 work_dirs/APT36K_mask/ctrl/E04sy_seed1 data/apt36k_mask/ apt36k_mask_test.json ctrl -
call :t ..\configs\synthetic-overlap_rtmpose-s.py E04sy_rtmpose-s-synthoverlap_ap10k_split1_seed1 work_dirs/APTV2_mask/ctrl/E04sy_seed1 data/aptv2_mask/ aptv2_mask_test.json ctrl -
call :t ..\configs\synthetic-overlap_rtmpose-s.py E04sy_rtmpose-s-synthoverlap_ap10k_split1_seed1 work_dirs/E2E_APT/D2/ctrl/E04sy_seed1 data/apt36k_e2e/D2/ e2e_test.json ctrl -
goto :eof

:g13
call :tr ..\configs\synthetic-overlap_rtmpose-s.py E04sy_rtmpose-s-synthoverlap_ap10k_split1_seed2 2
call :t ..\configs\synthetic-overlap_rtmpose-s.py E04sy_rtmpose-s-synthoverlap_ap10k_split1_seed2 work_dirs/APT36K_mask/ctrl/E04sy_seed2 data/apt36k_mask/ apt36k_mask_test.json ctrl -
call :t ..\configs\synthetic-overlap_rtmpose-s.py E04sy_rtmpose-s-synthoverlap_ap10k_split1_seed2 work_dirs/APTV2_mask/ctrl/E04sy_seed2 data/aptv2_mask/ aptv2_mask_test.json ctrl -
call :t ..\configs\synthetic-overlap_rtmpose-s.py E04sy_rtmpose-s-synthoverlap_ap10k_split1_seed2 work_dirs/E2E_APT/D2/ctrl/E04sy_seed2 data/apt36k_e2e/D2/ e2e_test.json ctrl -
goto :eof
