#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/moment-retrieval/qv-2768-formal.tar.gz" ac7c91ae9d41e1e06dd96ccd2c1675ff6b594d6b4ded70a9e32dbb408bf40c83 /tmp/labels
python /solution/oracle.py
avb submit
