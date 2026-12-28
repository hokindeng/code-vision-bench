#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/point-tracking/tapvid-rgb-stacking-049-formal.tar.gz" f459a93370c545e0dfb8af5d2e0529435aef69f5dbe7812611a434971125d19a /tmp/labels
python /solution/oracle.py
avb submit
