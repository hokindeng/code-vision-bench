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

{"task":{"benchmark":"Bonn complete sequence metric depth, no GT scale fitting","coordinates":"Zero-origin image pixels. x increases right, y increases down. Boxes are continuous xywh; no automatic clipping. Time is in seconds.","frame_count":662,"id":"bonn-placing-nonobstructing-box3-formal","input_manifest":{"all_protocol_frames_available_to_code":true,"available_frame_count":662,"first_frame":{"height":480,"index":0,"path":"frames/000000.png","sha256":"6fc216ab98c98df73d24dfa66971f5d04cdb64e417aceb7f29e2c6ffbd564a94","timestamp_s":1548265363.58514,"width":640},"frames":"Complete permitted frame records with index, path, sha256, timestamp_s, width, height; paths are relative to /task.","last_frame":{"height":480,"index":661,"path":"frames/000661.png","sha256":"dd9777cf7fa343d2d87e7a40158aac868c1652e9af91222fe24ea80d068a6b15","timestamp_s":1548265385.73628,"width":640},"path":"/task/input.json"},"inputs":{"intrinsics":[[542.822841,0,315.59352],[0,542.57687,237.756098],[0,0,1]]},"output_contract":"prediction.json: {\"unit\":\"m\",\"depths\":[{\"frame\":0,\"path\":\"depth0.npy\"}, ...]}; positive float [H,W] depth in metres for every frame.","task_id":"V06","temporal_access":"offline"}}
