#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/moment-retrieval/qv-9209-formal.tar.gz" 425154a757f7e8e4da9e571613dc35d891d4cdc70d246663607d4cf6678dc6b1 /tmp/labels
python /solution/oracle.py
avb submit
