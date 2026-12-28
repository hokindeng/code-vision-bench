#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/point-tracking/tapvid-goat-formal.tar.gz" c6b086e12be22c7147e7226e6a828fdd5675b6e92d95851a2e630019a47663e1 /tmp/labels
python /solution/oracle.py
avb submit
