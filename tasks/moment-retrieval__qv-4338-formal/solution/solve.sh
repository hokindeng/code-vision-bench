#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/moment-retrieval/qv-4338-formal.tar.gz" f063b85908404cd7cb25a60174eb8265839a5cdb096921d1c79a2b603fff3bf3 /tmp/labels
python /solution/oracle.py
avb submit
