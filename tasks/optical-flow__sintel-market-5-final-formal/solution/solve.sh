#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/optical-flow/sintel-market-5-final-formal.tar.gz" c39078dfe4fd6120ebf7ea3c2b26a934c9fe135ba3107d79161cede243576e63 /tmp/labels
python /solution/oracle.py
avb submit
