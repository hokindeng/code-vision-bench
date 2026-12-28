#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/segmentation/ref-davis-horsejump-high-expression-2-formal.tar.gz" b8234a76ed979ce92f88354f17d2bc16a16db788da98eebf73f343d179ef296f /tmp/labels
python /solution/oracle.py
avb submit
