#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/point-tracking/tapvid-pigs-formal.tar.gz" 811503337356ff164801febc11cc96ac15f08c381a01ee500d45327b1d08cb47 /tmp/labels
python /solution/oracle.py
avb submit
