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

{"task":{"benchmark":"TUM RGB-D complete sequence / shared raw RGB and K only","coordinates":"Zero-origin image pixels. x increases right, y increases down. Boxes are continuous xywh; no automatic clipping. Time is in seconds.","frame_count":1682,"id":"tum-freiburg3-nostructure-texture-near-withloop-formal","input_manifest":{"all_protocol_frames_available_to_code":true,"available_frame_count":1682,"first_frame":{"height":480,"index":0,"path":"frames/000000.png","sha256":"c5c2556201c12c7e1783114b7b638d1dad29e853516e6125d36dcadfa1051b9a","timestamp_s":1341840083.789974,"width":640},"frames":"Complete permitted frame records with index, path, sha256, timestamp_s, width, height; paths are relative to /task.","last_frame":{"height":480,"index":1681,"path":"frames/001681.png","sha256":"941059b799a777ad35f2c61bd94dee38b867340dee70e20c8a2e3cc1216d0eb3","timestamp_s":1341840140.362068,"width":640},"path":"/task/input.json"},"inputs":{"intrinsics":[[535.4,0,320.1],[0,539.2,247.6],[0,0,1]]},"output_contract":"prediction.json: {\"convention\":\"camera_to_world\",\"poses\":[{\"frame\":0,\"timestamp_s\":0.0,\"matrix\":[[...],[...],[...],[0,0,0,1]]}, ...]}; SE(3) for every timestamp, no GT scale.","task_id":"V07","temporal_access":"offline"}}
