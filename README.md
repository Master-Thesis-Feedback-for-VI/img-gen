# img-gen

This project was completely vibe coded. It exists solely to generate annotated images for the master’s thesis.

Put source images in `imgs/` and run `cargo run --release`. The program scans for faces with `face_id`, detects objects, and checks each person and cyclist crop for additional faces. It blurs detected faces before drawing the boxes and labels, then saves the annotated PNGs in `output/`.

Each input also gets a full-resolution `output/<name>_depthmap.png`. The heatmap uses YOLO26x-depth estimates from the source image, with warm colors for nearer surfaces and cool colors for farther ones. Colors are scaled per image using [Ultralytics’ disparity visualization](https://docs.ultralytics.com/tasks/depth/#colorizing-the-depth-map).

Missing model files are downloaded to `output/`. YOLO uses `yolo26x.onnx` and `yolo26x-depth.onnx`, and the SCRFD face detector uses `34g_gnkps.onnx`. Later runs reuse the local model files.

## CLI options

Both PNGs, object annotations, and face blurring are enabled by default.

| Flag | Effect |
| --- | --- |
| `--no-boxes` | Hide bounding boxes. |
| `--no-labels` | Hide object labels. |
| `--no-label-distance` | Keep object names and confidence scores, and hide distances. |
| `--vertical-lines <FRACTION>` | Overlay vertical lines and a 30%-opacity red tint on the face-blurred source image. Use an inset of `0` to `0.5` times the image width from each edge. |
| `--separate-vertical-lines` | Save an additional `<name>_vertical_lines.png` alongside the annotated PNG. Requires `--vertical-lines`. |
| `--no-vertical-line-tint` | Disable the red tint outside the vertical lines. |
| `--no-face-blur` | Disable face blurring and both face scans. |
| `--no-full-image-faces` | Skip the full-image face scan. |
| `--no-face-crops` | Skip face scans inside person and cyclist crops. |
| `--no-depthmap` | Skip the depth PNG. Object postprocessing still uses depth inference. |
| `--no-annotated` | Skip the annotated PNG and its processing. |
| `--input-dir <DIR>` | Read source images from this directory. The default is `imgs/`. |
| `--output-dir <DIR>` | Store generated images and model files here. The default is `output/`. |
| `--clean-output` | Delete existing PNGs in the output directory before processing. By default, the program only overwrites the files it generates. |

For example, use only the full-image face scan to generate face-blurred PNGs. This skips both YOLO models.

```sh
cargo run --release -- --no-boxes --no-labels --no-depthmap --no-face-crops
```

To add vertical lines at 30% and 70% of the image width, run `cargo run --release -- --vertical-lines 0.3`. Positions are rounded to the nearest pixel and clipped at the image edges.

The devenv `create-and-move` script uses a one-third inset from each edge and copies all three PNGs per input to the thesis directory.

Run `cargo run --release -- --help` to see all options.
