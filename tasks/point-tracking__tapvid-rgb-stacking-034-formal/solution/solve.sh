#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/point-tracking/tapvid-rgb-stacking-034-formal.tar.gz" 8144e1392c7523fc5aeb528ad08384bf73e81d42a6d9458587e59230edfd9ed7 /tmp/labels
python /solution/oracle.py
avb submit
