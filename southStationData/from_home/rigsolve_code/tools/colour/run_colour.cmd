@echo off
rem Colour a cleaned cloud and export it. Env: CLOUD (cleaned_full.ply), OUT (run folder), NAME, DT (s), LABEL.
setlocal
set W=C:\Users\Alan\TetherWork\rigsolve-colour
set PY=%W%\.venv\Scripts\python
set PT=C:\Users\Alan\TetherWork\rigsolve-g1b-home\.venv\Scripts\python
set TRAJ=C:\Users\Alan\TetherWork\rigsolve-orch5\runs\corr_user\g1b\traj_solved.tum
set FE=C:\Users\Alan\TetherWork\rigsolve-fetilt\runs\fetilt_vio_g15
set PH=C:\Users\Alan\TetherWork\_rigsolve-shared\ihp_audit\laptop_ihp\photo_poses_full.csv
set CAL=E:/RigSolveData/calib/gopro-lidar-calib.json
if not exist %OUT% mkdir %OUT%
echo [%time%] normals
if not exist %OUT%\normals.npy %PY% %W%\code\normals.py %CLOUD% %TRAJ% %FE% %OUT%\normals.npy || exit /b 1
echo [%time%] colourise
if not exist %OUT%\colour.npz %PT% %W%\code\colourise.py %CLOUD% %OUT%\normals.npy %TRAJ% %FE% %PH% %W%\data\gopro %CAL% %OUT%\colour.npz --dt %DT% %CARGS% || exit /b 1
echo [%time%] export
%PY% %W%\code\export.py %CLOUD% %OUT%\colour.npz %OUT%\out %NAME% --label "%LABEL%" --georef %W%\ref\v11_to_utm_gps.json --fe %FE% || exit /b 1
cd /d %OUT%\out
set PYTHONPATH=E:\GitClones\PCO-dev
for %%T in (step10 full) do (
  echo [%time%] pco %%T
  set PCO_CONFIG=pco_%%T.json
  call :pco %%T || exit /b 1
)
echo [%time%] done
exit /b 0
:pco
set PCO_CONFIG=pco_%1.json
%PY% E:\GitClones\PCO-dev\main.py > pco_%1.log 2>&1 || exit /b 1
exit /b 0
