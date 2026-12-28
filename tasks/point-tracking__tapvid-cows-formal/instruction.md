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

{"task":{"benchmark":"TAP-Vid official davis complete first-query protocol","coordinates":"Zero-origin image pixels. x increases right, y increases down. Boxes are continuous xywh; no automatic clipping. Time is in seconds.","frame_count":104,"id":"tapvid-cows-formal","input_manifest":{"all_protocol_frames_available_to_code":true,"available_frame_count":104,"first_frame":{"height":480,"index":0,"path":"frames/000000.png","sha256":"f037a2ac82bec3d85526a811945880396ab3bbe6c4bf49e124cdfa710ae7b77c","timestamp_s":0.0,"width":854},"frames":"Complete permitted frame records with index, path, sha256, timestamp_s, width, height; paths are relative to /task.","last_frame":{"height":480,"index":103,"path":"frames/000103.png","sha256":"56866f9225d02e0fc0761ce46150f6fa96e56a3bc995471eaa620a4e5120a27b","timestamp_s":103.0,"width":854},"path":"/task/input.json"},"inputs":{"queries":[{"frame":0,"id":"point-000000","x":408.7662886977196,"y":181.86335563659668},{"frame":0,"id":"point-000001","x":369.97825264930725,"y":153.54037284851074},{"frame":0,"id":"point-000002","x":460.2350205183029,"y":162.4844741821289},{"frame":0,"id":"point-000003","x":481.12092328071594,"y":223.60249042510986},{"frame":0,"id":"point-000004","x":416.97147023677826,"y":246.70806884765625},{"frame":0,"id":"point-000005","x":549.270996928215,"y":251.1627960205078},{"frame":0,"id":"point-000006","x":547.4090392589569,"y":231.62790298461914},{"frame":0,"id":"point-000007","x":547.4090392589569,"y":211.16279125213623},{"frame":0,"id":"point-000008","x":549.270996928215,"y":181.39534950256348},{"frame":0,"id":"point-000009","x":549.270996928215,"y":159.0697717666626}],"query_mode":"first"},"output_contract":"prediction.json: {\"tracks\":\"tracks.npy\",\"occluded\":\"occluded.npy\",\"query_ids\":[...]}; float [N,T,2] xy pixels and bool [N,T], original query order.","task_id":"V04","temporal_access":"offline"}}
