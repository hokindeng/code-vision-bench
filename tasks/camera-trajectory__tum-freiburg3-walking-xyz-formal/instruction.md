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

{"task":{"benchmark":"TUM RGB-D complete sequence / shared raw RGB and K only","coordinates":"Zero-origin image pixels. x increases right, y increases down. Boxes are continuous xywh; no automatic clipping. Time is in seconds.","frame_count":859,"id":"tum-freiburg3-walking-xyz-formal","input_manifest":{"all_protocol_frames_available_to_code":true,"available_frame_count":859,"first_frame":{"height":480,"index":0,"path":"frames/000000.png","sha256":"0d03d86bd34c5ac19bf46319fc06294af519815a66ee6c6415c95b2d220314b1","timestamp_s":1341846313.553992,"width":640},"frames":"Complete permitted frame records with index, path, sha256, timestamp_s, width, height; paths are relative to /task.","last_frame":{"height":480,"index":858,"path":"frames/000858.png","sha256":"38fc34885c17197d938f8dc0eb084aad3ebdc88195b152f5ed153c7ee2af9404","timestamp_s":1341846342.447907,"width":640},"path":"/task/input.json"},"inputs":{"intrinsics":[[535.4,0,320.1],[0,539.2,247.6],[0,0,1]]},"output_contract":"prediction.json: {\"convention\":\"camera_to_world\",\"poses\":[{\"frame\":0,\"timestamp_s\":0.0,\"matrix\":[[...],[...],[...],[0,0,0,1]]}, ...]}; SE(3) for every timestamp, no GT scale.","task_id":"V07","temporal_access":"offline"}}
