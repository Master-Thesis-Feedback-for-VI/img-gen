# img-gen

This project was completely vibe coded. It exists solely to generate annotated images for the master’s thesis.

Put source images in `imgs/` and run `cargo run --release`. The program scans for faces with `face_id`, detects objects, and checks each person and cyclist crop for additional faces. It blurs detected faces before drawing the boxes and labels, then saves the annotated PNGs in `output/`.

The program automatically downloads the SCRFD face model to `output/34g_gnkps.onnx` when it is missing, alongside the YOLO models. Later runs use the local file, including offline.
