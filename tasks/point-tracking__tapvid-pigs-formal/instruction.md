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

{"task":{"benchmark":"TAP-Vid official davis complete first-query protocol","coordinates":"Zero-origin image pixels. x increases right, y increases down. Boxes are continuous xywh; no automatic clipping. Time is in seconds.","frame_count":79,"id":"tapvid-pigs-formal","input_manifest":{"all_protocol_frames_available_to_code":true,"available_frame_count":79,"first_frame":{"height":480,"index":0,"path":"frames/000000.png","sha256":"ae223a7774b1b6c91320e9935f2adb58d93cacaa231c448d0763e33db34a5a07","timestamp_s":0.0,"width":854},"frames":"Complete permitted frame records with index, path, sha256, timestamp_s, width, height; paths are relative to /task.","last_frame":{"height":480,"index":78,"path":"frames/000078.png","sha256":"987ee8b5d377bbdef27937c8344140bca57d319f26ac180e9a5fd9997f53f4e1","timestamp_s":78.0,"width":854},"path":"/task/input.json"},"inputs":{"queries":[{"frame":0,"id":"point-000000","x":604.5745348930359,"y":153.84615898132324},{"frame":0,"id":"point-000001","x":665.134607553482,"y":218.46154689788818},{"frame":48,"id":"point-000002","x":627.15625,"y":262.564115524292},{"frame":0,"id":"point-000003","x":564.9495875835419,"y":190.98591327667236},{"frame":0,"id":"point-000004","x":653.84375,"y":259.4871711730957},{"frame":5,"id":"point-000005","x":16.40564665570855,"y":344.7598457336426},{"frame":0,"id":"point-000006","x":44.00950537621975,"y":328.6956596374512},{"frame":0,"id":"point-000007","x":39.533965691924095,"y":221.36645793914795},{"frame":0,"id":"point-000008","x":11.93477805890143,"y":226.58384799957275},{"frame":30,"id":"point-000009","x":16.410328082740307,"y":289.9378967285156},{"frame":0,"id":"point-000010","x":127.77994373440742,"y":237.11999416351318},{"frame":0,"id":"point-000011","x":260.3636456131935,"y":242.87999153137207},{"frame":0,"id":"point-000012","x":314.1657419204712,"y":285.11999130249023},{"frame":0,"id":"point-000013","x":108.56492388248444,"y":344.6399974822998},{"frame":0,"id":"point-000014","x":201.7578166127205,"y":292.8000068664551}],"query_mode":"first"},"output_contract":"prediction.json: {\"tracks\":\"tracks.npy\",\"occluded\":\"occluded.npy\",\"query_ids\":[...]}; float [N,T,2] xy pixels and bool [N,T], original query order.","task_id":"V04","temporal_access":"offline"}}
