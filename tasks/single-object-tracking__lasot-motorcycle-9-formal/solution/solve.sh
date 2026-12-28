#!/bin/sh
set -e
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/single-object-tracking/lasot-motorcycle-9-formal.tar.gz" 70ab9cfdd7e8b08e6bd6e4d133ccc182257400a3a3697865c3c1ee080e9027ef /tmp/labels
python /solution/oracle.py /tmp/labels
avb submit
