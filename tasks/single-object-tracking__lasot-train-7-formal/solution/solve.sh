#!/bin/sh
set -e
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/single-object-tracking/lasot-train-7-formal.tar.gz" d17ee473b5f87fbaa08f19b96b9c79e54cfab6ee5bc213a1e37382149c7df038 /tmp/labels
python /solution/oracle.py /tmp/labels
avb submit
