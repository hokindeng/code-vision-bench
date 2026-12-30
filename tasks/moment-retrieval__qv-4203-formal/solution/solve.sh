#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/moment-retrieval/qv-4203-formal.tar.gz" 61acd167b11b1c5c658793ba28717aa3502328fe37a5262a227aa94742adfb2b /tmp/labels
python /solution/oracle.py
avb submit
