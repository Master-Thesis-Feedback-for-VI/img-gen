use std::{
    env, fs,
    path::{Path, PathBuf},
};

use eyre::{OptionExt, Result, WrapErr};

mod annotation;
mod colors;
mod faces;
mod yolo;

use annotation::draw_detections;
use faces::{FaceWorker, WORKER_ARG};
use yolo::YoloModels;

const IMG_PATH: &str = "./imgs/";
const OUTPUT_PATH: &str = "./output/";

#[tokio::main]
async fn main() -> Result<()> {
    if env::args_os().nth(1).is_some_and(|arg| arg == WORKER_ARG) {
        return faces::run_worker(Path::new(OUTPUT_PATH)).await;
    }

    if fs::exists(OUTPUT_PATH).wrap_err_with(|| format!("Could not check {OUTPUT_PATH}"))? {
        let all_files = get_file_path(OUTPUT_PATH)?;
        for file in all_files {
            if let Some(ext) = file.extension()
                && ext == "png"
            {
                fs::remove_file(&file)
                    .wrap_err_with(|| format!("Could not remove {}", file.display()))?;
            }
        }
    }
    fs::create_dir_all(OUTPUT_PATH).wrap_err_with(|| format!("Could not create {OUTPUT_PATH}"))?;

    let file_paths = get_file_path(IMG_PATH)?;
    let mut face_worker = FaceWorker::start().await?;
    let mut yolo = YoloModels::load(Path::new(OUTPUT_PATH))?;

    let mut outputs = Vec::with_capacity(file_paths.len() * 2);
    for img_path in &file_paths {
        println!("Processing: {img_path:?}");
        let image_outputs = process_img(img_path, &mut face_worker, &mut yolo)
            .await
            .wrap_err_with(|| format!("Could not process {}", img_path.display()))?;
        outputs.extend(image_outputs);
    }
    face_worker.finish().await?;

    println!("{outputs:#?}");

    Ok(())
}

fn get_file_path(path: impl AsRef<Path>) -> Result<Vec<PathBuf>> {
    let path = path.as_ref();
    let entries = fs::read_dir(path)
        .wrap_err_with(|| format!("Could not open directory {}", path.display()))?;
    let mut files = Vec::new();
    for entry in entries {
        let entry =
            entry.wrap_err_with(|| format!("Could not read directory {}", path.display()))?;
        if entry
            .file_type()
            .wrap_err_with(|| format!("Could not inspect {}", entry.path().display()))?
            .is_file()
        {
            files.push(entry.path());
        }
    }
    Ok(files)
}

async fn process_img(
    img_path: impl AsRef<Path>,
    face_worker: &mut FaceWorker,
    yolo: &mut YoloModels,
) -> Result<[PathBuf; 2]> {
    let img_path = img_path.as_ref();
    let original = image::open(img_path).wrap_err("Could not decode the source image")?;
    face_worker
        .scan_image(img_path)
        .await
        .wrap_err("Full-image face detection failed")?;
    let (detections, depthmap) = yolo.predict(&original, img_path)?;
    let face_regions = face_worker
        .scan_people(&faces::person_regions(&original, &detections))
        .await
        .wrap_err("Face detection in person crops failed")?;

    let mut image = original.into_rgb8();
    faces::blur_faces(&mut image, &face_regions);
    draw_detections(&mut image, &detections)?;

    let stem = img_path
        .file_stem()
        .ok_or_eyre("Image path has no file name")?;
    let output_path = |suffix| {
        let mut name = stem.to_os_string();
        name.push(suffix);
        Path::new(OUTPUT_PATH).join(name)
    };
    let annotated_path = output_path("_annotated.png");
    let depthmap_path = output_path("_depthmap.png");
    for (image, path) in [(image, &annotated_path), (depthmap, &depthmap_path)] {
        image
            .save(path)
            .wrap_err_with(|| format!("Could not save {}", path.display()))?;
    }

    Ok([annotated_path, depthmap_path])
}
