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

{"task":{"benchmark":"RepCount-A official test complete video","coordinates":"Zero-origin image pixels. x increases right, y increases down. Boxes are continuous xywh; no automatic clipping. Time is in seconds.","frame_count":630,"id":"repcount-stu4_28-formal","input_manifest":{"all_protocol_frames_available_to_code":true,"available_frame_count":630,"first_frame":{"height":360,"index":0,"path":"frames/000000.png","sha256":"47dd8810d43b0e30c19cf1ebb7057c5c6344d7544c225f5af5b2bf91d57929a5","timestamp_s":0.0,"width":640},"frames":"Complete permitted frame records with index, path, sha256, timestamp_s, width, height; paths are relative to /task.","last_frame":{"height":360,"index":629,"path":"frames/000629.png","sha256":"daa1a4a3fe3e7b8fe3e3b03ccf8b90a4b28a06fe4407b443c77e0f0d4d8ed6d0","timestamp_s":20.966667,"width":640},"path":"/task/input.json"},"inputs":{"instruction":"Count the complete repetitions of the primary action over the whole video."},"output_contract":"prediction.json: {\"count\":3.0}; finite nonnegative repetition count for the complete video.","task_id":"V08","temporal_access":"offline"}}
