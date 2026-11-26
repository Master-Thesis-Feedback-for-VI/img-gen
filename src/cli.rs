use std::path::PathBuf;

use clap::Parser;

#[derive(Parser)]
#[command(version, about = "Generate annotated images and depth heatmaps")]
pub(super) struct Cli {
    /// Directory containing the source images
    #[arg(long, default_value = "./imgs/")]
    pub input_dir: PathBuf,

    /// Directory for generated images and model files
    #[arg(long, default_value = "./output/")]
    pub output_dir: PathBuf,

    /// Skip the annotated PNG and all annotation steps
    #[arg(long)]
    pub no_annotated: bool,

    /// Skip drawing object bounding boxes
    #[arg(long)]
    pub no_boxes: bool,

    /// Skip drawing object labels
    #[arg(long)]
    pub no_labels: bool,

    /// Omit distance values from object labels
    #[arg(long)]
    pub no_label_distance: bool,

    /// Overlay vertical lines and red tint on the face-blurred source (inset from 0 to 0.5)
    #[arg(long, value_name = "FRACTION", value_parser = parse_line_fraction)]
    pub vertical_lines: Option<f64>,

    /// Save the vertical lines on an additional PNG
    #[arg(long, requires = "vertical_lines")]
    pub separate_vertical_lines: bool,

    /// Disable the red tint outside the vertical lines
    #[arg(long)]
    pub no_vertical_line_tint: bool,

    /// Skip blurring faces
    #[arg(long)]
    pub no_face_blur: bool,

    /// Skip scanning the full image for faces
    #[arg(long)]
    pub no_full_image_faces: bool,

    /// Skip scanning person and cyclist crops for faces
    #[arg(long)]
    pub no_face_crops: bool,

    /// Skip saving the depth heatmap
    #[arg(long)]
    pub no_depthmap: bool,

    /// Remove existing PNGs from the output directory before processing
    #[arg(long)]
    pub clean_output: bool,

    #[arg(long, hide = true)]
    pub face_worker: bool,
}

fn parse_line_fraction(value: &str) -> Result<f64, &'static str> {
    value
        .parse::<f64>()
        .ok()
        .filter(|fraction| (0.0..=0.5).contains(fraction))
        .ok_or("expected a fraction between 0 and 0.5 inclusive")
}
