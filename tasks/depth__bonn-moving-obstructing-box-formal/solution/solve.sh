#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/depth/bonn-moving-obstructing-box-formal.tar.gz" 45df944bab9e5e2be89c2d77fcaef5b950445d2c894a978acf7b3e83741324bd /tmp/labels
python /solution/oracle.py
avb submit
