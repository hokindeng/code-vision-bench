#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/point-tracking/tapvid-rgb-stacking-031-formal.tar.gz" fba7846e95bf8ecf3b2ae3430a0b6fa5329c82b833210e51038f98d40b2f3aab /tmp/labels
python /solution/oracle.py
avb submit
