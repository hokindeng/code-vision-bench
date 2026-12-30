#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/point-tracking/tapvid-cows-formal.tar.gz" 5f58bd16450d0766c9391fe191ddd876d7d49dba9c2069e04ac560a881b51e51 /tmp/labels
python /solution/oracle.py
avb submit
