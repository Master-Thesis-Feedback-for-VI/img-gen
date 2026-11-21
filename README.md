# img-gen

This project was completely vibe coded. It exists solely to generate annotated images for the master’s thesis.

Put source images in `imgs/` and run `cargo run --release`. The program scans for faces with `face_id`, detects objects, and checks each person and cyclist crop for additional faces. It blurs detected faces before drawing the boxes and labels, then saves the annotated PNGs in `output/`.

Each input also gets a full-resolution `output/<name>_depthmap.png`. The heatmap uses YOLO26x-depth estimates from the source image, with warm colors for nearer surfaces and cool colors for farther ones. Colors are scaled per image using [Ultralytics’ disparity visualization](https://docs.ultralytics.com/tasks/depth/#colorizing-the-depth-map).

Missing model files are downloaded to `output/`. YOLO uses `yolo26x.onnx` and `yolo26x-depth.onnx`, and the SCRFD face detector uses `34g_gnkps.onnx`. Later runs reuse the local model files.
