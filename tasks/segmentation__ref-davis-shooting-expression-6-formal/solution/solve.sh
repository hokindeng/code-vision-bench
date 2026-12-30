#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/segmentation/ref-davis-shooting-expression-6-formal.tar.gz" 6f104c09cad05abe0931c7d4d5f61fd408e8515c46336152416516af8f4f84ea /tmp/labels
python /solution/oracle.py
avb submit
