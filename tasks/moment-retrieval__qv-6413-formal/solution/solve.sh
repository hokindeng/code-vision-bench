#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/moment-retrieval/qv-6413-formal.tar.gz" 983cdca25dcd60a6b054c99b54cf56a7da0f647cc642bcb6d7cf27f50f46589a /tmp/labels
python /solution/oracle.py
avb submit
