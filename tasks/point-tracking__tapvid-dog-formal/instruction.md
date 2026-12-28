Complete the entire video perception task described below.
Use your shell, file editing, Python execution and image-viewing tools.
The full legal input manifest is /task/input.json, and frame paths in it are relative to /task.
Your persistent working directory is /work. Write prediction.json and referenced numeric
arrays there. You may use Python, NumPy, SciPy, Pillow and OpenCV, classical algorithms,
input images and your own previews. No learned vision models, other language models,
network, package installation, hidden labels, other trials or expert outputs are available.
Process the complete required timeline and all queries; the initial pictures,
/input/initial-*.png, are only previews.
You may inspect, run, test, and revise your program using your tools. The command
avb validate checks format and complete coverage only, never answer quality. Once valid, run
avb submit to hand in the full prediction and finish. Do not provide only a prose answer.
First produce a complete, format-valid end-to-end candidate for the entire required
timeline, using your own chosen method. Then improve it if time permits. Do not
spend the whole session exploring methods without creating a complete deliverable.
You have one hour. Keep enough time for final validation and submission. An answer that was
not submitted counts as a failure. The final output is scored later.
The complete input stays on disk throughout the session. Store useful measurements and
program state in /work. Inspect compact previews or crops when useful instead of repeatedly
opening large image grids.

{"task":{"benchmark":"TAP-Vid official davis complete first-query protocol","coordinates":"Zero-origin image pixels. x increases right, y increases down. Boxes are continuous xywh; no automatic clipping. Time is in seconds.","frame_count":60,"id":"tapvid-dog-formal","input_manifest":{"all_protocol_frames_available_to_code":true,"available_frame_count":60,"first_frame":{"height":480,"index":0,"path":"frames/000000.png","sha256":"303000388ce76a5361f7915924f0d4f2c8b98e8886d319e7efc116a305c64f3d","timestamp_s":0.0,"width":854},"frames":"Complete permitted frame records with index, path, sha256, timestamp_s, width, height; paths are relative to /task.","last_frame":{"height":480,"index":59,"path":"frames/000059.png","sha256":"b46cf8c82a7176dfd159489c82f6785bc1ec8938cbc2d3aabf6867a8606932b0","timestamp_s":59.0,"width":854},"path":"/task/input.json"},"inputs":{"queries":[{"frame":0,"id":"point-000000","x":481.2220153808594,"y":272.95775413513184},{"frame":0,"id":"point-000001","x":464.0429756641388,"y":188.15999507904053},{"frame":0,"id":"point-000002","x":428.49515521526337,"y":148.80000114440918},{"frame":0,"id":"point-000003","x":266.12816047668457,"y":96.00000143051147},{"frame":0,"id":"point-000004","x":332.42001777887344,"y":97.91999816894531},{"frame":0,"id":"point-000005","x":420.79741936922073,"y":141.3953447341919},{"frame":0,"id":"point-000006","x":415.21162271499634,"y":187.90698051452637},{"frame":0,"id":"point-000007","x":402.17807173728943,"y":122.79069900512695},{"frame":0,"id":"point-000008","x":377.04194861650467,"y":142.32557773590088},{"frame":49,"id":"point-000009","x":430.4780569076538,"y":278.0281734466553}],"query_mode":"first"},"output_contract":"prediction.json: {\"tracks\":\"tracks.npy\",\"occluded\":\"occluded.npy\",\"query_ids\":[...]}; float [N,T,2] xy pixels and bool [N,T], original query order.","task_id":"V04","temporal_access":"offline"}}
