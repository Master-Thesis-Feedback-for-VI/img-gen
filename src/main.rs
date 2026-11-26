use std::{
    fs,
    path::{Path, PathBuf},
};

use clap::Parser;
use eyre::{OptionExt, Result, WrapErr, ensure};

mod annotation;
mod cli;
mod colors;
mod faces;
mod yolo;

use annotation::{draw_detections, draw_vertical_lines};
use cli::Cli;
use faces::FaceWorker;
use yolo::YoloModels;

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();
    if cli.face_worker {
        return faces::run_worker(&cli.output_dir).await;
    }

    fs::create_dir_all(&cli.output_dir)
        .wrap_err_with(|| format!("Could not create {}", cli.output_dir.display()))?;
    if cli.clean_output {
        let output_dir = cli.output_dir.canonicalize()?;
        ensure!(
            cli.input_dir.canonicalize().ok().as_ref() != Some(&output_dir),
            "The input and output directories must differ when using --clean-output"
        );
        for file in get_file_path(&cli.output_dir)? {
            if file.extension().is_some_and(|ext| ext == "png") {
                fs::remove_file(&file)
                    .wrap_err_with(|| format!("Could not remove {}", file.display()))?;
            }
        }
    }

    if cli.no_annotated && cli.no_depthmap {
        return Ok(());
    }

    let file_paths = get_file_path(&cli.input_dir)?;
    if file_paths.is_empty() {
        return Ok(());
    }

    let blur_faces = !cli.no_annotated && !cli.no_face_blur;
    let scan_face_crops = blur_faces && !cli.no_face_crops;
    let scan_full_image = blur_faces && !cli.no_full_image_faces;
    let draw_object_annotations = !cli.no_annotated
        && (cli.vertical_lines.is_none() || cli.separate_vertical_lines)
        && (!cli.no_boxes || !cli.no_labels);
    let detect_objects = draw_object_annotations || scan_face_crops;

    let mut face_worker = if scan_full_image || scan_face_crops {
        Some(FaceWorker::start(&cli.output_dir).await?)
    } else {
        None
    };
    let mut yolo = YoloModels::load(&cli.output_dir, detect_objects, !cli.no_depthmap)?;

    let mut outputs = Vec::with_capacity(file_paths.len() * 3);
    for img_path in &file_paths {
        println!("Processing: {img_path:?}");
        let image_outputs = process_img(img_path, &cli, face_worker.as_mut(), &mut yolo)
            .await
            .wrap_err_with(|| format!("Could not process {}", img_path.display()))?;
        outputs.extend(image_outputs);
    }
    if let Some(face_worker) = face_worker {
        face_worker.finish().await?;
    }

    println!("{outputs:#?}");

    Ok(())
}

fn get_file_path(path: &Path) -> Result<Vec<PathBuf>> {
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
    img_path: &Path,
    cli: &Cli,
    face_worker: Option<&mut FaceWorker>,
    yolo: &mut YoloModels,
) -> Result<Vec<PathBuf>> {
    let original = image::open(img_path).wrap_err("Could not decode the source image")?;
    let (detections, depthmap) = yolo.predict(&original, img_path, !cli.no_depthmap)?;
    let stem = img_path
        .file_stem()
        .ok_or_eyre("Image path has no file name")?;
    let mut outputs = Vec::with_capacity(3);
    let mut save = |image: &image::RgbImage, suffix| -> Result<()> {
        let mut name = stem.to_os_string();
        name.push(suffix);
        let path = cli.output_dir.join(name);
        image
            .save(&path)
            .wrap_err_with(|| format!("Could not save {}", path.display()))?;
        outputs.push(path);
        Ok(())
    };

    if !cli.no_annotated {
        let face_regions = if let Some(face_worker) = face_worker {
            let people = if cli.no_face_crops {
                Vec::new()
            } else {
                faces::person_regions(&original, &detections)
            };
            face_worker
                .scan(img_path, !cli.no_full_image_faces, &people)
                .await
                .wrap_err("Face detection failed")?
        } else {
            Vec::new()
        };

        let mut image = original.into_rgb8();
        faces::blur_faces(&mut image, &face_regions);

        match cli.vertical_lines {
            Some(fraction) => {
                let suffix = if cli.separate_vertical_lines {
                    let mut annotated = image.clone();
                    draw_detections(&mut annotated, &detections, cli)?;
                    save(&annotated, "_annotated.png")?;
                    "_vertical_lines.png"
                } else {
                    "_annotated.png"
                };
                draw_vertical_lines(&mut image, fraction, !cli.no_vertical_line_tint);
                save(&image, suffix)?;
            }
            None => {
                draw_detections(&mut image, &detections, cli)?;
                save(&image, "_annotated.png")?;
            }
        }
    }
    if let Some(depthmap) = depthmap {
        save(&depthmap, "_depthmap.png")?;
    }

    Ok(outputs)
}
