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

{"task":{"benchmark":"TAP-Vid official davis complete first-query protocol","coordinates":"Zero-origin image pixels. x increases right, y increases down. Boxes are continuous xywh; no automatic clipping. Time is in seconds.","frame_count":90,"id":"tapvid-goat-formal","input_manifest":{"all_protocol_frames_available_to_code":true,"available_frame_count":90,"first_frame":{"height":480,"index":0,"path":"frames/000000.png","sha256":"45b05db800147fddc23539839c39e2d803cbebd8d759b2f57c28bc712e2ba63d","timestamp_s":0.0,"width":854},"frames":"Complete permitted frame records with index, path, sha256, timestamp_s, width, height; paths are relative to /task.","last_frame":{"height":480,"index":89,"path":"frames/000089.png","sha256":"af51b98afedb8596e3358c5dbd14ea75148db6b469b76af49d6bff3c038fe9f6","timestamp_s":89.0,"width":854},"path":"/task/input.json"},"inputs":{"queries":[{"frame":0,"id":"point-000000","x":440.0559480190277,"y":164.6715259552002},{"frame":0,"id":"point-000001","x":466.35409581661224,"y":146.27737998962402},{"frame":0,"id":"point-000002","x":511.93757236003876,"y":130.51095485687256},{"frame":0,"id":"point-000003","x":392.71924126148224,"y":188.32117080688477},{"frame":0,"id":"point-000004","x":497.911883354187,"y":202.3357629776001}],"query_mode":"first"},"output_contract":"prediction.json: {\"tracks\":\"tracks.npy\",\"occluded\":\"occluded.npy\",\"query_ids\":[...]}; float [N,T,2] xy pixels and bool [N,T], original query order.","task_id":"V04","temporal_access":"offline"}}
