use std::{
    env,
    error::Error,
    fs, io,
    path::{Path, PathBuf},
};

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
async fn main() -> Result<(), Box<dyn Error>> {
    if env::args_os().nth(1).is_some_and(|arg| arg == WORKER_ARG) {
        return faces::run_worker(Path::new(OUTPUT_PATH)).await;
    }

    if fs::exists(OUTPUT_PATH)? {
        let all_files = get_file_path(OUTPUT_PATH)?;
        for file in all_files {
            if let Some(ext) = file.extension()
                && ext == "png"
            {
                fs::remove_file(file)?;
            }
        }
    }
    fs::create_dir_all(OUTPUT_PATH)?;

    let file_paths = get_file_path(IMG_PATH)?;
    let mut face_worker = FaceWorker::start().await?;
    let img_recognize = ImageRecognizer::new_impl(ModelVariant::XLarge, OUTPUT_PATH).await?;

    let mut outputs = Vec::with_capacity(file_paths.len());
    for img_path in &file_paths {
        println!("Processing: {img_path:?}");
        let output = process_img(img_path, &mut face_worker, &img_recognize).await?;
        outputs.push(output);
    }
    face_worker.finish().await?;

    println!("{outputs:#?}");

    Ok(())
}

fn get_file_path(path: impl AsRef<Path>) -> io::Result<Vec<PathBuf>> {
    fs::read_dir(path)?
        .filter_map(|entry| match entry {
            Ok(e) => match e.file_type() {
                Ok(t) if t.is_file() => Some(Ok(e.path())),
                Ok(_) => None,
                Err(err) => Some(Err(err)),
            },
            Err(err) => Some(Err(err)),
        })
        .collect()
}

async fn process_img(
    img_path: impl AsRef<Path>,
    face_worker: &mut FaceWorker,
    img_recognize: &ImageRecognizer,
) -> Result<PathBuf, Box<dyn Error>> {
    let img_path = img_path.as_ref();
    let original = image::open(img_path)?;
    face_worker.scan_image(img_path).await?;
    let detections = recognize_objects_in_image_impl(img_path, img_recognize, 0.1).await?;
    let face_regions = face_worker
        .scan_people(&faces::person_regions(&original, &detections))
        .await?;

    let mut image = original.into_rgb8();
    faces::blur_faces(&mut image, &face_regions);
    draw_detections(&mut image, &detections)?;

    let mut output_name = img_path
        .file_stem()
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "Image path has no file name"))?
        .to_os_string();
    output_name.push("_annotated.png");
    fs::create_dir_all(OUTPUT_PATH)?;
    let output_path = Path::new(OUTPUT_PATH).join(output_name);
    image.save(&output_path)?;

    Ok(output_path)
}
