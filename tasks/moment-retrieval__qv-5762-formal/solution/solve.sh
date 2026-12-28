#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/moment-retrieval/qv-5762-formal.tar.gz" 9d219a536e6c6f15f0781dd34363c1cfce54f3aebddaca081a568d4975d196b6 /tmp/labels
python /solution/oracle.py
avb submit
