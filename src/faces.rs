use std::path::Path;

use eyre::{Result, WrapErr};
use face_id::{detector::ScrfdDetector, model_manager::HfModel};
use hf_hub::{HFClient, HFError, split_id};
use image::{DynamicImage, RgbImage, imageops};
use image_flow::image::detections::{DetectionType, ImageDetections};
use serde::{Deserialize, Serialize};

mod worker;

pub(super) use worker::{FaceWorker, WORKER_ARG, run_worker};

#[derive(Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct Region {
    x: u32,
    y: u32,
    width: u32,
    height: u32,
}

async fn load_detector(output: &Path) -> Result<ScrfdDetector> {
    let source = HfModel::default_detector();
    let model = output.join(&source.file);
    if model.is_file() {
        return ScrfdDetector::builder(&model)
            .build()
            .wrap_err_with(|| format!("Could not load {}", model.display()));
    }

    let client = HFClient::builder()
        .cache_dir(output.join("face-model-cache"))
        .build()?;
    let (owner, name) = split_id(&source.id);
    let repo = client.model(owner, name);
    let staging = tempfile::tempdir_in(output)?;
    let staged_model = staging.path().join(&source.file);
    match repo
        .download_file()
        .filename(&source.file)
        .local_files_only(true)
        .send()
        .await
    {
        Ok(path) => {
            tokio::fs::copy(path, &staged_model).await?;
        }
        Err(HFError::LocalEntryNotFound { .. }) => {
            eprintln!("Downloading the SCRFD face model ({})", source.file);
            repo.download_file()
                .filename(&source.file)
                .local_dir(staging.path())
                .send()
                .await
                .wrap_err_with(|| format!("Could not download {}", source.file))?;
        }
        Err(err) => return Err(err.into()),
    }
    tokio::fs::rename(staged_model, &model)
        .await
        .wrap_err_with(|| format!("Could not save {}", model.display()))?;
    ScrfdDetector::builder(&model)
        .build()
        .wrap_err_with(|| format!("Could not load {}", model.display()))
}

fn detect_faces(detector: &mut ScrfdDetector, image: &DynamicImage) -> Result<Vec<Region>> {
    let (width, height) = (image.width(), image.height());
    Ok(detector
        .detect(image)?
        .into_iter()
        .filter_map(|face| {
            let bounds = face.to_absolute(width, height).bbox;
            padded_region(
                [bounds.x1, bounds.y1, bounds.x2, bounds.y2],
                width,
                height,
                0.15,
            )
        })
        .collect())
}

pub(super) fn person_regions(image: &DynamicImage, detections: &ImageDetections) -> Vec<Region> {
    detections
        .iter()
        .filter(|detection| {
            matches!(
                detection.name,
                DetectionType::Person | DetectionType::Cyclist
            )
        })
        .filter_map(|detection| {
            let (x1, y1) = detection.xyxy.top_left_corner();
            let (x2, y2) = detection.xyxy.bottom_right_corner();
            padded_region([x1, y1, x2, y2], image.width(), image.height(), 0.1)
        })
        .collect()
}

fn detect_faces_in_people(
    detector: &mut ScrfdDetector,
    image: &DynamicImage,
    people: &[Region],
    faces: &mut Vec<Region>,
) -> Result<()> {
    for person in people {
        let crop = image.crop_imm(person.x, person.y, person.width, person.height);
        for mut face in detect_faces(detector, &crop)? {
            face.x += person.x;
            face.y += person.y;
            if !faces.contains(&face) {
                faces.push(face);
            }
        }
    }
    Ok(())
}

pub(super) fn blur_faces(image: &mut RgbImage, faces: &[Region]) {
    for face in faces {
        let crop = imageops::crop_imm(image, face.x, face.y, face.width, face.height).to_image();
        let sigma = (face.width.max(face.height) as f32 / 5.0).max(3.0);
        let blurred = imageops::blur(&crop, sigma);
        imageops::replace(image, &blurred, i64::from(face.x), i64::from(face.y));
    }
}

fn padded_region(
    [x1, y1, x2, y2]: [f32; 4],
    width: u32,
    height: u32,
    padding: f32,
) -> Option<Region> {
    if ![x1, y1, x2, y2].iter().all(|value| value.is_finite()) || x2 <= x1 || y2 <= y1 {
        return None;
    }

    let pad_x = (x2 - x1) * padding;
    let pad_y = (y2 - y1) * padding;
    let x = (x1 - pad_x).floor().clamp(0.0, width as f32) as u32;
    let y = (y1 - pad_y).floor().clamp(0.0, height as f32) as u32;
    let right = (x2 + pad_x).ceil().clamp(0.0, width as f32) as u32;
    let bottom = (y2 + pad_y).ceil().clamp(0.0, height as f32) as u32;
    (right > x && bottom > y).then(|| Region {
        x,
        y,
        width: right - x,
        height: bottom - y,
    })
}

#[cfg(test)]
mod tests {
    use image::Rgb;

    use super::{blur_faces, padded_region};

    #[test]
    fn blur_changes_pixels_only_inside_the_clipped_face_region() {
        let original = image::RgbImage::from_fn(16, 16, |x, y| {
            Rgb([if (x + y) % 2 == 0 { 0 } else { 255 }; 3])
        });
        let face = padded_region([-2.0, 6.0, 6.0, 14.0], 16, 16, 0.25).unwrap();
        let mut image = original.clone();
        blur_faces(&mut image, &[face]);

        assert_ne!(image.get_pixel(3, 8), original.get_pixel(3, 8));
        for (x, y, pixel) in image.enumerate_pixels() {
            if x >= 8 || y < 4 {
                assert_eq!(pixel, original.get_pixel(x, y));
            }
        }
    }
}
