#!/bin/sh
set -e
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/multi-object-tracking/dancetrack0065-formal.tar.gz" 041cf81c0e08bc2a8877f0d356bbbbd1cef65aa6d855f1ffcdd2b76e64b8626a /tmp/labels
python /solution/oracle.py /tmp/labels
avb submit
