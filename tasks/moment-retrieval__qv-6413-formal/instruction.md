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

{"task":{"benchmark":"QVHighlights official val complete video and fixed query","coordinates":"Zero-origin image pixels. x increases right, y increases down. Boxes are continuous xywh; no automatic clipping. Time is in seconds.","frame_count":3600,"id":"qv-6413-formal","input_manifest":{"all_protocol_frames_available_to_code":true,"available_frame_count":3600,"first_frame":{"height":300,"index":0,"path":"frames/000000.png","sha256":"926937be9fd939363f44a2b1ccf297cdf1f747acb63ec0719d701fb77235b966","timestamp_s":0.0,"width":534},"frames":"Complete permitted frame records with index, path, sha256, timestamp_s, width, height; paths are relative to /task.","last_frame":{"height":300,"index":3599,"path":"frames/003599.png","sha256":"6c2bbd6b6dd712e09b925ddba88704132d54872ebcc896c41d84efbd975325a0","timestamp_s":149.958333,"width":534},"path":"/task/input.json"},"inputs":{"duration_s":150,"query":"A man wearing a hat and young woman in a black and white dress sit by a table outside and talk."},"output_contract":"prediction.json: {\"moments\":[{\"start_s\":0.0,\"end_s\":2.0,\"score\":0.9}, ...]}; seconds within the complete video, confidence in [0,1].","task_id":"V09","temporal_access":"offline"}}
