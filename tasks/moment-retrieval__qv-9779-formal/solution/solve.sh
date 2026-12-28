#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/moment-retrieval/qv-9779-formal.tar.gz" 38c94bc837e2ef552244b031f55035c7fca21bf3d945ef22197340d2ffe80f6d /tmp/labels
python /solution/oracle.py
avb submit
