#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/moment-retrieval/qv-5513-formal.tar.gz" ada81931608f485f18b8a83935ed54d890f7e127b274133417f75ff7631727b3 /tmp/labels
python /solution/oracle.py
avb submit
