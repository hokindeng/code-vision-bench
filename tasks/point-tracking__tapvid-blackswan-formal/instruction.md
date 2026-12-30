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

{"task":{"benchmark":"TAP-Vid official davis complete first-query protocol","coordinates":"Zero-origin image pixels. x increases right, y increases down. Boxes are continuous xywh; no automatic clipping. Time is in seconds.","frame_count":50,"id":"tapvid-blackswan-formal","input_manifest":{"all_protocol_frames_available_to_code":true,"available_frame_count":50,"first_frame":{"height":480,"index":0,"path":"frames/000000.png","sha256":"6ef21eb5d2c97b9920385cf115d190fee0557d22eedf3315ac76b53fddeb957d","timestamp_s":0.0,"width":854},"frames":"Complete permitted frame records with index, path, sha256, timestamp_s, width, height; paths are relative to /task.","last_frame":{"height":480,"index":49,"path":"frames/000049.png","sha256":"d83d6d69ddcc46b040280601b1ca470834bb892a9bee549c7595c068ff90eb04","timestamp_s":49.0,"width":854},"path":"/task/input.json"},"inputs":{"queries":[{"frame":0,"id":"point-000000","x":445.31655490398407,"y":89.44099187850952},{"frame":0,"id":"point-000001","x":482.0677582025528,"y":125.07041931152344},{"frame":0,"id":"point-000002","x":463.2187136411667,"y":110.31055927276611},{"frame":0,"id":"point-000003","x":266.294814825058,"y":269.8136615753174},{"frame":0,"id":"point-000004","x":232.72824174165726,"y":278.75776290893555}],"query_mode":"first"},"output_contract":"prediction.json: {\"tracks\":\"tracks.npy\",\"occluded\":\"occluded.npy\",\"query_ids\":[...]}; float [N,T,2] xy pixels and bool [N,T], original query order.","task_id":"V04","temporal_access":"offline"}}
