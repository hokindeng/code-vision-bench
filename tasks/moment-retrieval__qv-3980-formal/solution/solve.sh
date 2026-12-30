#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/moment-retrieval/qv-3980-formal.tar.gz" 3e583f2db11819b26a7259568c26ba0ec3555631f2b4e3afcdd3f0c8fe3cf32b /tmp/labels
python /solution/oracle.py
avb submit
