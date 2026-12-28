#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/depth/bonn-synchronous-formal.tar.gz" b212e0b56eb265103336ab33dba50d6f4f68f99cc425b1f0c1ee236d27fba31e /tmp/labels
python /solution/oracle.py
avb submit
