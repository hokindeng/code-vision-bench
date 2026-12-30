#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/point-tracking/tapvid-gold-fish-formal.tar.gz" 4930cc68e6247b5f039201ada4af739a3d51f22a5226863a273b14148704d6a5 /tmp/labels
python /solution/oracle.py
avb submit
