#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/camera-trajectory/tum-freiburg3-nostructure-notexture-far-formal.tar.gz" d411dcf8f403c87f38593a26962f603bbcf0df9bcb4f15c3533e787e47a8abb9 /tmp/labels
python /solution/oracle.py
avb submit
