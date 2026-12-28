#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/depth/bonn-placing-nonobstructing-box3-formal.tar.gz" 2639ae8bd86e199d97d8223acdb43ed0e84336f44b6fa2327e6f0450d91a4b57 /tmp/labels
python /solution/oracle.py
avb submit
