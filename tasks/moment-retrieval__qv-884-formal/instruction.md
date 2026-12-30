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

{"task":{"benchmark":"QVHighlights official val complete video and fixed query","coordinates":"Zero-origin image pixels. x increases right, y increases down. Boxes are continuous xywh; no automatic clipping. Time is in seconds.","frame_count":4019,"id":"qv-884-formal","input_manifest":{"all_protocol_frames_available_to_code":true,"available_frame_count":4019,"first_frame":{"height":300,"index":0,"path":"frames/000000.png","sha256":"699516c009f7e1df7dd9a409e47eda11e17e4cfe8325e166fd49de81b0895c17","timestamp_s":0.0,"width":598},"frames":"Complete permitted frame records with index, path, sha256, timestamp_s, width, height; paths are relative to /task.","last_frame":{"height":300,"index":4018,"path":"frames/004018.png","sha256":"b36641a6b1a6dae6d0a8a1c0e92efa6d80cb139d36cd8b0754f62ba543050313","timestamp_s":133.933333,"width":598},"path":"/task/input.json"},"inputs":{"duration_s":134,"query":"Credits roll in the video."},"output_contract":"prediction.json: {\"moments\":[{\"start_s\":0.0,\"end_s\":2.0,\"score\":0.9}, ...]}; seconds within the complete video, confidence in [0,1].","task_id":"V09","temporal_access":"offline"}}
