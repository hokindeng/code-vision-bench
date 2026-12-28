#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/moment-retrieval/qv-1440-formal.tar.gz" 26f94e4ea4db51de691f8e109b04bedd5cb1fc524870f90efa2f673adaac4260 /tmp/labels
python /solution/oracle.py
avb submit
