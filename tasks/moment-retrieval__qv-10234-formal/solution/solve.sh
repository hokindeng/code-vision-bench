#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/moment-retrieval/qv-10234-formal.tar.gz" 9f673f2861992c1596e679311f83757b8b9241a57c90470873d7f26237d9f8e0 /tmp/labels
python /solution/oracle.py
avb submit
