#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/moment-retrieval/qv-7338-formal.tar.gz" 7fda2f4bf17f45153c0beaaa555056b82d3db0b798cb8119db3021ed6d2b9e39 /tmp/labels
python /solution/oracle.py
avb submit
