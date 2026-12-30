Complete the entire video perception task described below.
Use your shell, file editing, Python execution and image-viewing tools.
The full legal input manifest is /task/input.json, and frame paths in it are relative to /task.
Your persistent working directory is /work. Write prediction.json and referenced numeric
arrays there. You may use Python, NumPy, SciPy, Pillow and OpenCV, classical algorithms,
input images and your own previews. No learned vision models, other language models,
network, package installation, hidden labels, other trials or expert outputs are available.
This is a causal online task. Only frame zero is initially visible, also as /input/initial-00.png. Future RGB and timestamps are unavailable until the current prediction is irreversibly committed. Write and execute your own persistent Python program with your shell tools. Add /input to sys.path and import current, commit from native_stream. current() reads the current public input manifest. Process its current frame, then call commit(current_frame, prediction_dict), which validates and seals only that frame before revealing the next. Use a loop until frames is empty. You may preserve state, inspect revealed frames, and revise your program after errors, but past predictions cannot change. The final commit assembles your exact committed rows into /work/prediction.json. After all frames, run avb validate and avb submit. The stream helper does not generate predictions, execute algorithms, or reveal quality feedback. The shell commands avb current and avb commit FRAME JSON do the same as the two functions.
You may inspect, run, test, and revise your program using your tools. The command
avb validate checks format and complete coverage only, never answer quality. Once valid, run
avb submit to hand in the full prediction and finish. Do not provide only a prose answer.
First produce a complete, format-valid end-to-end candidate for the entire required
timeline, using your own chosen method. Then improve it if time permits. Do not
spend the whole session exploring methods without creating a complete deliverable.
You have one hour. Keep enough time for final validation and submission. Every frame must be
committed, or the attempt counts as a failure. The final output is scored later.
The complete input stays on disk throughout the session. Store useful measurements and
program state in /work. Inspect compact previews or crops when useful instead of repeatedly
opening large image grids.

{"task":{"benchmark":"LaSOT official test complete sequence","coordinates":"Zero-origin image pixels. x increases right, y increases down. Boxes are continuous xywh; no automatic clipping. Time is in seconds.","current_frame":0,"frame_count":1548,"id":"lasot-sepia-16-formal","input_manifest":{"all_protocol_frames_available_to_code":false,"available_frame_count":1,"first_frame":{"height":720,"index":0,"path":"frames/000000.jpg","sha256":"962dad79025c8a5b41b5ef7b6aef8cdd7b883dec3b4d4108d79b6c66458701e3","timestamp_s":0.0,"width":1280},"frames":"Complete permitted frame records with index, path, sha256, timestamp_s, width, height; paths are relative to /task.","last_frame":{"height":720,"index":0,"path":"frames/000000.jpg","sha256":"962dad79025c8a5b41b5ef7b6aef8cdd7b883dec3b4d4108d79b6c66458701e3","timestamp_s":0.0,"width":1280},"path":"/task/input.json"},"inputs":{"initial_box":[637.0,233.0,145.0,91.0]},"output_contract":"prediction.json per current frame: {\"box\":[x,y,width,height]}; pixel xywh, same initial target.","task_id":"V02","temporal_access":"causal"}}
