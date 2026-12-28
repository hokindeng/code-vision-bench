#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/moment-retrieval/qv-5694-formal.tar.gz" 487221d3b9b52ea4e5203cfc36f3fe264ab79cfd13c03ba42c9eb26b6084b127 /tmp/labels
python /solution/oracle.py
avb submit
