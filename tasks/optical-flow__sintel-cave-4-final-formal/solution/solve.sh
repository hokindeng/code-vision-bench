#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/optical-flow/sintel-cave-4-final-formal.tar.gz" cb94c0512b1311b09a89666831bcd2b7ac50da4e4b323636a43a6f9447f9eded /tmp/labels
python /solution/oracle.py
avb submit
