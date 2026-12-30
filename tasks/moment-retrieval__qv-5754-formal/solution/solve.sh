#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/moment-retrieval/qv-5754-formal.tar.gz" ad8c5e51f710ce6bec32627cdf3f3d61b6b2928b2a34d3312ce66376daebde5d /tmp/labels
python /solution/oracle.py
avb submit
