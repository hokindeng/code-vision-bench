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

{"task":{"benchmark":"TAP-Vid official davis complete first-query protocol","coordinates":"Zero-origin image pixels. x increases right, y increases down. Boxes are continuous xywh; no automatic clipping. Time is in seconds.","frame_count":75,"id":"tapvid-car-roundabout-formal","input_manifest":{"all_protocol_frames_available_to_code":true,"available_frame_count":75,"first_frame":{"height":480,"index":0,"path":"frames/000000.png","sha256":"a4746a6b734e94ad23073bbb6e55ebd33169fd7f5c1fb338797d32b70c2d9d64","timestamp_s":0.0,"width":854},"frames":"Complete permitted frame records with index, path, sha256, timestamp_s, width, height; paths are relative to /task.","last_frame":{"height":480,"index":74,"path":"frames/000074.png","sha256":"2d07fb80bb5bba4ad9e59557a87a4b84d922277d3c7078e186d4d72451e47578","timestamp_s":74.0,"width":854},"path":"/task/input.json"},"inputs":{"queries":[{"frame":0,"id":"point-000000","x":726.3281092643738,"y":192.00000286102295},{"frame":0,"id":"point-000001","x":718.872999548912,"y":199.436616897583},{"frame":0,"id":"point-000002","x":739.7786524295807,"y":200.64000606536865},{"frame":3,"id":"point-000003","x":696.5448291301727,"y":195.83999633789062},{"frame":0,"id":"point-000004","x":660.5174065828323,"y":229.01408672332764},{"frame":7,"id":"point-000005","x":230.38556212186813,"y":224.60640907287598},{"frame":8,"id":"point-000006","x":226.884268283844,"y":226.70554161071777},{"frame":9,"id":"point-000007","x":211.4785524904728,"y":239.30029392242432},{"frame":12,"id":"point-000008","x":198.17360281944275,"y":243.49854469299316},{"frame":10,"id":"point-000009","x":224.08323830366135,"y":218.30904006958008},{"frame":0,"id":"point-000010","x":471.6137355566025,"y":220.72992324829102},{"frame":21,"id":"point-000011","x":472.49032521247864,"y":227.73722648620605},{"frame":0,"id":"point-000012","x":463.7242759466171,"y":215.4744529724121},{"frame":6,"id":"point-000013","x":441.80912733078003,"y":205.83941459655762},{"frame":0,"id":"point-000014","x":465.4775061607361,"y":214.59853649139404},{"frame":0,"id":"point-000015","x":460.78446066379547,"y":231.77813529968262},{"frame":0,"id":"point-000016","x":405.95182049274445,"y":251.83098793029785},{"frame":0,"id":"point-000017","x":318.16068691015244,"y":247.4388313293457},{"frame":0,"id":"point-000018","x":290.08640283346176,"y":303.38027000427246},{"frame":37,"id":"point-000019","x":202.96155577898026,"y":312.4706840515137}],"query_mode":"first"},"output_contract":"prediction.json: {\"tracks\":\"tracks.npy\",\"occluded\":\"occluded.npy\",\"query_ids\":[...]}; float [N,T,2] xy pixels and bool [N,T], original query order.","task_id":"V04","temporal_access":"offline"}}
