#!/bin/sh
set -e
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/multi-object-tracking/dancetrack0081-formal.tar.gz" 07a91ffebd7529d85180ef1557bba4e885c5656dd06a72c2a60925d07d046bfd /tmp/labels
python /solution/oracle.py /tmp/labels
avb submit
