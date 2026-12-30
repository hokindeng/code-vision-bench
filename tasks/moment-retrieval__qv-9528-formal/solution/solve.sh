#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/moment-retrieval/qv-9528-formal.tar.gz" a564746cdadfc7c1dee9b6ff105cd71c45a546e00694cdfa3ce9613483f24176 /tmp/labels
python /solution/oracle.py
avb submit
