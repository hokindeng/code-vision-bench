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

{"task":{"benchmark":"Bonn complete sequence metric depth, no GT scale fitting","coordinates":"Zero-origin image pixels. x increases right, y increases down. Boxes are continuous xywh; no automatic clipping. Time is in seconds.","frame_count":451,"id":"bonn-balloon-tracking2-formal","input_manifest":{"all_protocol_frames_available_to_code":true,"available_frame_count":451,"first_frame":{"height":480,"index":0,"path":"frames/000000.png","sha256":"e739899e2bbd9b73f0d5c90e6ca3c4ca41976391168e6b300fb2f66c3cdc41a8","timestamp_s":1548266677.36815,"width":640},"frames":"Complete permitted frame records with index, path, sha256, timestamp_s, width, height; paths are relative to /task.","last_frame":{"height":480,"index":450,"path":"frames/000450.png","sha256":"05d5e6f9ffedfc37b27737737c52babe4eb2cd31ff59dd4ecaa6164f3abe9872","timestamp_s":1548266692.44931,"width":640},"path":"/task/input.json"},"inputs":{"intrinsics":[[542.822841,0,315.59352],[0,542.57687,237.756098],[0,0,1]]},"output_contract":"prediction.json: {\"unit\":\"m\",\"depths\":[{\"frame\":0,\"path\":\"depth0.npy\"}, ...]}; positive float [H,W] depth in metres for every frame.","task_id":"V06","temporal_access":"offline"}}
