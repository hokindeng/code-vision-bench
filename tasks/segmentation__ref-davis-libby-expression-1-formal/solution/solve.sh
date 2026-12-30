#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/segmentation/ref-davis-libby-expression-1-formal.tar.gz" b5709c179a37de23536572c105604079c6b71d6c2f3d88938aa226c56a5f85a0 /tmp/labels
python /solution/oracle.py
avb submit
