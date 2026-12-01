@echo off
REM seeds 1 and 2 of the overlap-rich training runs. 8 trainings, about 27 h. Restart-safe.
REM T01a/T01b = plain RTMPose-s, T02a/T02b = neighbour-box model, each trained on AP-10K + one half of APT-36K.
REM (flag file C:\poseproj\records\pass_done_1128.flag), so nothing runs beside another job. Ctrl+C stops it.
cd /d C:\poseproj\mmpose
call "%USERPROFILE%\miniconda3\Scripts\activate.bat" mmpose
python -c "import mmpose, torch; print('mmpose env OK, CUDA:', torch.cuda.is_available())"
if errorlevel 1 (echo The mmpose environment did not activate - nothing was run. & call :beep & pause & goto :eof)
set EXTRA=
set ANYCKPT=
set KEEP=
set WR=D:/poseproj_runs/pose
set EP=210
echo Waiting for the ueue and for the statistics pass ...
:wait
if not exist work_dirs\E2E_APT\D2\ctrl\E04sy_seed2\preds.keypoints.json (timeout /t 120 /nobreak >nul & goto wait)
if not exist ..\records\pass_done_1128.flag (timeout /t 60 /nobreak >nul & goto wait)
echo ===== both are done - starting the seed runs =====
echo ===== seed 1 of T01a, T01b, T02a, T02b =====
call :tr ..\configs\overlap-rich-plain-foldA_rtmpose-s.py T01a_rtmpose-s_ap10k-plus-apt36kA_seed1 1
call :t ..\configs\overlap-rich-plain-foldA_rtmpose-s.py T01a_rtmpose-s_ap10k-plus-apt36kA_seed1 work_dirs/APT36K_mask/ctrl/T01a_seed1 data/apt36k_mask/ apt36k_mask_test.json ctrl -
call :t ..\configs\overlap-rich-plain-foldA_rtmpose-s.py T01a_rtmpose-s_ap10k-plus-apt36kA_seed1 work_dirs/APTV2_mask/ctrl/T01a_seed1 data/aptv2_mask/ aptv2_mask_test.json ctrl -
call :t ..\configs\overlap-rich-plain-foldA_rtmpose-s.py T01a_rtmpose-s_ap10k-plus-apt36kA_seed1 work_dirs/E2E_APT/D2/ctrl/T01a_seed1 data/apt36k_e2e/D2/ e2e_test.json ctrl -
call :tr ..\configs\overlap-rich-plain-foldB_rtmpose-s.py T01b_rtmpose-s_ap10k-plus-apt36kB_seed1 1
call :t ..\configs\overlap-rich-plain-foldB_rtmpose-s.py T01b_rtmpose-s_ap10k-plus-apt36kB_seed1 work_dirs/APT36K_mask/ctrl/T01b_seed1 data/apt36k_mask/ apt36k_mask_test.json ctrl -
call :t ..\configs\overlap-rich-plain-foldB_rtmpose-s.py T01b_rtmpose-s_ap10k-plus-apt36kB_seed1 work_dirs/APTV2_mask/ctrl/T01b_seed1 data/aptv2_mask/ aptv2_mask_test.json ctrl -
call :t ..\configs\overlap-rich-plain-foldB_rtmpose-s.py T01b_rtmpose-s_ap10k-plus-apt36kB_seed1 work_dirs/E2E_APT/D2/ctrl/T01b_seed1 data/apt36k_e2e/D2/ e2e_test.json ctrl -
call :tr ..\configs\overlap-rich-neighbour-box-foldA_rtmpose-s.py T02a_rtmpose-s-nbE_ap10k-plus-apt36kA_seed1 1
call :t ..\configs\overlap-rich-neighbour-box-foldA_rtmpose-s.py T02a_rtmpose-s-nbE_ap10k-plus-apt36kA_seed1 work_dirs/APT36K_mask/nbch_d1/T02a_seed1 data/apt36k_mask/ apt36k_mask_test.json ctrl data/apt36k_mask/annotations/nb_boxes_d1.json
call :t ..\configs\overlap-rich-neighbour-box-foldA_rtmpose-s.py T02a_rtmpose-s-nbE_ap10k-plus-apt36kA_seed1 work_dirs/APT36K_mask/nbch_gt/T02a_seed1 data/apt36k_mask/ apt36k_mask_test.json ctrl data/apt36k_mask/annotations/nb_boxes_gt.json
call :t ..\configs\overlap-rich-neighbour-box-foldA_rtmpose-s.py T02a_rtmpose-s-nbE_ap10k-plus-apt36kA_seed1 work_dirs/APT36K_mask/nbch_none/T02a_seed1 data/apt36k_mask/ apt36k_mask_test.json ctrl None
call :t ..\configs\overlap-rich-neighbour-box-foldA_rtmpose-s.py T02a_rtmpose-s-nbE_ap10k-plus-apt36kA_seed1 work_dirs/APTV2_mask/nbch_d1/T02a_seed1 data/aptv2_mask/ aptv2_mask_test.json ctrl data/aptv2_mask/annotations/nb_boxes_d1.json
call :t ..\configs\overlap-rich-neighbour-box-foldA_rtmpose-s.py T02a_rtmpose-s-nbE_ap10k-plus-apt36kA_seed1 work_dirs/E2E_APT/D2/nbch/T02a_seed1 data/apt36k_e2e/D2/ e2e_test.json ctrl data/apt36k_e2e/D2/annotations/nb_boxes_d2.json
call :tr ..\configs\overlap-rich-neighbour-box-foldB_rtmpose-s.py T02b_rtmpose-s-nbE_ap10k-plus-apt36kB_seed1 1
call :t ..\configs\overlap-rich-neighbour-box-foldB_rtmpose-s.py T02b_rtmpose-s-nbE_ap10k-plus-apt36kB_seed1 work_dirs/APT36K_mask/nbch_d1/T02b_seed1 data/apt36k_mask/ apt36k_mask_test.json ctrl data/apt36k_mask/annotations/nb_boxes_d1.json
call :t ..\configs\overlap-rich-neighbour-box-foldB_rtmpose-s.py T02b_rtmpose-s-nbE_ap10k-plus-apt36kB_seed1 work_dirs/APT36K_mask/nbch_gt/T02b_seed1 data/apt36k_mask/ apt36k_mask_test.json ctrl data/apt36k_mask/annotations/nb_boxes_gt.json
call :t ..\configs\overlap-rich-neighbour-box-foldB_rtmpose-s.py T02b_rtmpose-s-nbE_ap10k-plus-apt36kB_seed1 work_dirs/APT36K_mask/nbch_none/T02b_seed1 data/apt36k_mask/ apt36k_mask_test.json ctrl None
call :t ..\configs\overlap-rich-neighbour-box-foldB_rtmpose-s.py T02b_rtmpose-s-nbE_ap10k-plus-apt36kB_seed1 work_dirs/APTV2_mask/nbch_d1/T02b_seed1 data/aptv2_mask/ aptv2_mask_test.json ctrl data/aptv2_mask/annotations/nb_boxes_d1.json
call :t ..\configs\overlap-rich-neighbour-box-foldB_rtmpose-s.py T02b_rtmpose-s-nbE_ap10k-plus-apt36kB_seed1 work_dirs/E2E_APT/D2/nbch/T02b_seed1 data/apt36k_e2e/D2/ e2e_test.json ctrl data/apt36k_e2e/D2/annotations/nb_boxes_d2.json
echo seed 1 done seed 2 continues
powershell -NoProfile -Command "[console]::beep(1000,400); [console]::beep(1500,400); [console]::beep(1000,400)"
echo ===== seed 2 of T01a, T01b, T02a, T02b =====
call :tr ..\configs\overlap-rich-plain-foldA_rtmpose-s.py T01a_rtmpose-s_ap10k-plus-apt36kA_seed2 2
call :t ..\configs\overlap-rich-plain-foldA_rtmpose-s.py T01a_rtmpose-s_ap10k-plus-apt36kA_seed2 work_dirs/APT36K_mask/ctrl/T01a_seed2 data/apt36k_mask/ apt36k_mask_test.json ctrl -
call :t ..\configs\overlap-rich-plain-foldA_rtmpose-s.py T01a_rtmpose-s_ap10k-plus-apt36kA_seed2 work_dirs/APTV2_mask/ctrl/T01a_seed2 data/aptv2_mask/ aptv2_mask_test.json ctrl -
call :t ..\configs\overlap-rich-plain-foldA_rtmpose-s.py T01a_rtmpose-s_ap10k-plus-apt36kA_seed2 work_dirs/E2E_APT/D2/ctrl/T01a_seed2 data/apt36k_e2e/D2/ e2e_test.json ctrl -
call :tr ..\configs\overlap-rich-plain-foldB_rtmpose-s.py T01b_rtmpose-s_ap10k-plus-apt36kB_seed2 2
call :t ..\configs\overlap-rich-plain-foldB_rtmpose-s.py T01b_rtmpose-s_ap10k-plus-apt36kB_seed2 work_dirs/APT36K_mask/ctrl/T01b_seed2 data/apt36k_mask/ apt36k_mask_test.json ctrl -
call :t ..\configs\overlap-rich-plain-foldB_rtmpose-s.py T01b_rtmpose-s_ap10k-plus-apt36kB_seed2 work_dirs/APTV2_mask/ctrl/T01b_seed2 data/aptv2_mask/ aptv2_mask_test.json ctrl -
call :t ..\configs\overlap-rich-plain-foldB_rtmpose-s.py T01b_rtmpose-s_ap10k-plus-apt36kB_seed2 work_dirs/E2E_APT/D2/ctrl/T01b_seed2 data/apt36k_e2e/D2/ e2e_test.json ctrl -
call :tr ..\configs\overlap-rich-neighbour-box-foldA_rtmpose-s.py T02a_rtmpose-s-nbE_ap10k-plus-apt36kA_seed2 2
call :t ..\configs\overlap-rich-neighbour-box-foldA_rtmpose-s.py T02a_rtmpose-s-nbE_ap10k-plus-apt36kA_seed2 work_dirs/APT36K_mask/nbch_d1/T02a_seed2 data/apt36k_mask/ apt36k_mask_test.json ctrl data/apt36k_mask/annotations/nb_boxes_d1.json
call :t ..\configs\overlap-rich-neighbour-box-foldA_rtmpose-s.py T02a_rtmpose-s-nbE_ap10k-plus-apt36kA_seed2 work_dirs/APT36K_mask/nbch_gt/T02a_seed2 data/apt36k_mask/ apt36k_mask_test.json ctrl data/apt36k_mask/annotations/nb_boxes_gt.json
call :t ..\configs\overlap-rich-neighbour-box-foldA_rtmpose-s.py T02a_rtmpose-s-nbE_ap10k-plus-apt36kA_seed2 work_dirs/APT36K_mask/nbch_none/T02a_seed2 data/apt36k_mask/ apt36k_mask_test.json ctrl None
call :t ..\configs\overlap-rich-neighbour-box-foldA_rtmpose-s.py T02a_rtmpose-s-nbE_ap10k-plus-apt36kA_seed2 work_dirs/APTV2_mask/nbch_d1/T02a_seed2 data/aptv2_mask/ aptv2_mask_test.json ctrl data/aptv2_mask/annotations/nb_boxes_d1.json
call :t ..\configs\overlap-rich-neighbour-box-foldA_rtmpose-s.py T02a_rtmpose-s-nbE_ap10k-plus-apt36kA_seed2 work_dirs/E2E_APT/D2/nbch/T02a_seed2 data/apt36k_e2e/D2/ e2e_test.json ctrl data/apt36k_e2e/D2/annotations/nb_boxes_d2.json
call :tr ..\configs\overlap-rich-neighbour-box-foldB_rtmpose-s.py T02b_rtmpose-s-nbE_ap10k-plus-apt36kB_seed2 2
call :t ..\configs\overlap-rich-neighbour-box-foldB_rtmpose-s.py T02b_rtmpose-s-nbE_ap10k-plus-apt36kB_seed2 work_dirs/APT36K_mask/nbch_d1/T02b_seed2 data/apt36k_mask/ apt36k_mask_test.json ctrl data/apt36k_mask/annotations/nb_boxes_d1.json
call :t ..\configs\overlap-rich-neighbour-box-foldB_rtmpose-s.py T02b_rtmpose-s-nbE_ap10k-plus-apt36kB_seed2 work_dirs/APT36K_mask/nbch_gt/T02b_seed2 data/apt36k_mask/ apt36k_mask_test.json ctrl data/apt36k_mask/annotations/nb_boxes_gt.json
call :t ..\configs\overlap-rich-neighbour-box-foldB_rtmpose-s.py T02b_rtmpose-s-nbE_ap10k-plus-apt36kB_seed2 work_dirs/APT36K_mask/nbch_none/T02b_seed2 data/apt36k_mask/ apt36k_mask_test.json ctrl None
call :t ..\configs\overlap-rich-neighbour-box-foldB_rtmpose-s.py T02b_rtmpose-s-nbE_ap10k-plus-apt36kB_seed2 work_dirs/APTV2_mask/nbch_d1/T02b_seed2 data/aptv2_mask/ aptv2_mask_test.json ctrl data/aptv2_mask/annotations/nb_boxes_d1.json
call :t ..\configs\overlap-rich-neighbour-box-foldB_rtmpose-s.py T02b_rtmpose-s-nbE_ap10k-plus-apt36kB_seed2 work_dirs/E2E_APT/D2/nbch/T02b_seed2 data/apt36k_e2e/D2/ e2e_test.json ctrl data/apt36k_e2e/D2/annotations/nb_boxes_d2.json
echo overlap-rich seed queue done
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


