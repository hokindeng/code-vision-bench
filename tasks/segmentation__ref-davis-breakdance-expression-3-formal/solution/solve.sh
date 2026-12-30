#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/segmentation/ref-davis-breakdance-expression-3-formal.tar.gz" ac10720771884f4dac915beb3e605b1d509c324057bda6b3919ce22261b8acbb /tmp/labels
python /solution/oracle.py
avb submit
