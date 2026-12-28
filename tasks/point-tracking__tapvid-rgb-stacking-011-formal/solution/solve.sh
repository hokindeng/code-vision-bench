#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/point-tracking/tapvid-rgb-stacking-011-formal.tar.gz" 57abc7dc35b8d71296413b8dc91ecad4139eaae4f11325ecd77d109a902b15cb /tmp/labels
python /solution/oracle.py
avb submit
