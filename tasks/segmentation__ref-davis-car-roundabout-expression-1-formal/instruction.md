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

{"task":{"benchmark":"Ref-DAVIS17 complete val video and fixed expression","coordinates":"Zero-origin image pixels. x increases right, y increases down. Boxes are continuous xywh; no automatic clipping. Time is in seconds.","frame_count":75,"id":"ref-davis-car-roundabout-expression-1-formal","input_manifest":{"all_protocol_frames_available_to_code":true,"available_frame_count":75,"first_frame":{"height":480,"index":0,"path":"frames/000000.jpg","sha256":"ed7171da80b274f4e18c9f1267c6ef45f691aac6d18f6d33e6616f8a5b68a67a","timestamp_s":0.0,"width":854},"frames":"Complete permitted frame records with index, path, sha256, timestamp_s, width, height; paths are relative to /task.","last_frame":{"height":480,"index":74,"path":"frames/000074.jpg","sha256":"1765432d61dd2d1862027e3c3023a4525a74a3a90f9728ff173d9114aa802d03","timestamp_s":3.0833333333333335,"width":854},"path":"/task/input.json"},"inputs":{"expression":"a black car moving through a roundabout"},"output_contract":"prediction.json: {\"masks\":[{\"frame\":0,\"path\":\"mask0.npy\"}, ...]}; binary HxW masks for every frame.","task_id":"V01","temporal_access":"offline"}}
