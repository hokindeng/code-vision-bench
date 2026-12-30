#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/moment-retrieval/qv-3952-formal.tar.gz" 49d9d52f0de8633be43196dd72b68329868e9b4d4dced247964f45272f26b69e /tmp/labels
python /solution/oracle.py
avb submit
