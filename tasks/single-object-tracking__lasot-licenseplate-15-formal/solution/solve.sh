#!/bin/sh
set -e
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/single-object-tracking/lasot-licenseplate-15-formal.tar.gz" 4c7da277ebf6f4f758f963558b5a918287680fa7cf9c285b7fb4feb2e4f12315 /tmp/labels
python /solution/oracle.py /tmp/labels
avb submit
