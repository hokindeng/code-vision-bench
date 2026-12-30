#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/moment-retrieval/qv-7745-formal.tar.gz" fde9b12bf9f20177feb4cf33b7bc2f353ada13e5ac0538d9663c4a1d641899d2 /tmp/labels
python /solution/oracle.py
avb submit
