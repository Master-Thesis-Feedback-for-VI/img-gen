use std::{
    env, fs,
    path::{Path, PathBuf},
};

use eyre::{OptionExt, Result, WrapErr};
use image_flow::{
    context::image_based_context::{ImageRecognizer, ModelVariant},
    recognize_objects_in_image_impl,
};

mod annotation;
mod colors;
mod faces;

use annotation::draw_detections;
use faces::{FaceWorker, WORKER_ARG};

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
    let img_recognize = ImageRecognizer::new_impl(ModelVariant::XLarge, OUTPUT_PATH)
        .await
        .wrap_err("Could not initialize object and depth detection")?;

    let mut outputs = Vec::with_capacity(file_paths.len());
    for img_path in &file_paths {
        println!("Processing: {img_path:?}");
        let output = process_img(img_path, &mut face_worker, &img_recognize)
            .await
            .wrap_err_with(|| format!("Could not process {}", img_path.display()))?;
        outputs.push(output);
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
    img_recognize: &ImageRecognizer,
) -> Result<PathBuf> {
    let img_path = img_path.as_ref();
    let original = image::open(img_path).wrap_err("Could not decode the source image")?;
    face_worker
        .scan_image(img_path)
        .await
        .wrap_err("Full-image face detection failed")?;
    let detections = recognize_objects_in_image_impl(img_path, img_recognize, 0.1)
        .await
        .wrap_err("Object detection failed")?;
    let face_regions = face_worker
        .scan_people(&faces::person_regions(&original, &detections))
        .await
        .wrap_err("Face detection in person crops failed")?;

    let mut image = original.into_rgb8();
    faces::blur_faces(&mut image, &face_regions);
    draw_detections(&mut image, &detections)?;

    let mut output_name = img_path
        .file_stem()
        .ok_or_eyre("Image path has no file name")?
        .to_os_string();
    output_name.push("_annotated.png");
    fs::create_dir_all(OUTPUT_PATH).wrap_err_with(|| format!("Could not create {OUTPUT_PATH}"))?;
    let output_path = Path::new(OUTPUT_PATH).join(output_name);
    image
        .save(&output_path)
        .wrap_err_with(|| format!("Could not save {}", output_path.display()))?;

    Ok(output_path)
}
