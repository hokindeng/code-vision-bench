#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/moment-retrieval/qv-267-formal.tar.gz" aaf628e14ac30c06d5c306353b463c86f4bc0df3d77cfaadee3a9b449a124901 /tmp/labels
python /solution/oracle.py
avb submit
