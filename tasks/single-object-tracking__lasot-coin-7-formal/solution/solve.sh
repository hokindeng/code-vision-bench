#!/bin/sh
set -e
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/single-object-tracking/lasot-coin-7-formal.tar.gz" ae0d9cda05d77d325d8c7d72e32c7a4cea4b73d9e49a4d888288baa6eea4966a /tmp/labels
python /solution/oracle.py /tmp/labels
avb submit
