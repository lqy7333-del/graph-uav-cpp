#!/bin/bash
set -e
cd /home/ps/Desktop/Graph_planning/graph-uav-episode-10fields
while [ ! -f /home/ps/Desktop/Graph_planning/graph-uav-experiments/nested_ga/independent30/runs/queue.finished ]; do sleep 60; done
PY=/home/ps/Desktop/Graph_planning/graph-uav-cpp/.venv/bin/python
PYTHONPATH=. OMP_NUM_THREADS=1 $PY scripts/maneuver_time/s3_trace.py > docs/scale_extension_s3/trace30.log 2>&1
PYTHONPATH=. OMP_NUM_THREADS=1 $PY scripts/maneuver_time/s3_energy_archive.py > docs/scale_extension_s3/energy_archive.log 2>&1
PYTHONPATH=. OMP_NUM_THREADS=1 $PY scripts/maneuver_time/s3_report.py > docs/scale_extension_s3/report.log 2>&1
PYTHONPATH=. OMP_NUM_THREADS=1 $PY scripts/maneuver_time/s3_paths.py > docs/scale_extension_s3/paths.log 2>&1
echo POSTRUN_COMPLETE > docs/scale_extension_s3/postrun.finished
