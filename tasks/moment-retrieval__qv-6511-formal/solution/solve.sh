#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/moment-retrieval/qv-6511-formal.tar.gz" aaf6b6ffabd8cd270f1976f8c4d66e582a2613957615adc76293dcd15f4a771d /tmp/labels
python /solution/oracle.py
avb submit
