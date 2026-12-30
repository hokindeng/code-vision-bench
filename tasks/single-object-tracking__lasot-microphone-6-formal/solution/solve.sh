#!/bin/sh
set -e
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/single-object-tracking/lasot-microphone-6-formal.tar.gz" 28280816acc84a32d25e0465b2b5c005369fc7455bfcf990f6ec2467580aaf22 /tmp/labels
python /solution/oracle.py /tmp/labels
avb submit
