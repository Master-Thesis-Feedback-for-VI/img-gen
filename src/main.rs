use std::{
    error::Error,
    fs, io,
    path::{Path, PathBuf},
};

use ab_glyph::FontRef;
use image::RgbImage;
use image_flow::{
    context::image_based_context::{ImageRecognizer, ModelVariant},
    image::detections::ImageDetections,
    recognize_objects_in_image_impl,
};
use imageproc::{
    drawing::{draw_filled_rect_mut, draw_hollow_rect_mut, draw_text_mut, text_size},
    rect::Rect,
};

mod colors;

use colors::{BLACK, RED, WHITE};

// === Config ===

const IMG_PATH: &str = "./imgs/";
const OUTPUT_PATH: &str = "./output/";
const PADDING: u32 = 5;
const FONT_SIZE: (f32, f32) = (56.0, 58.0);

// ==============

#[tokio::main]
async fn main() -> Result<(), Box<dyn Error>> {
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
    // let _ = fs::remove_dir_all(OUTPUT_PATH);
    fs::create_dir_all(OUTPUT_PATH)?;

    let file_paths = get_file_path(IMG_PATH)?;
    let img_recognize = ImageRecognizer::new_impl(ModelVariant::XLarge, OUTPUT_PATH).await?;

    let mut outputs = Vec::with_capacity(file_paths.len());
    for img_path in &file_paths {
        println!("Processing: {img_path:?}");
        let output = process_img(img_path, &img_recognize).await?;
        outputs.push(output);
    }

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
    img_recognize: &ImageRecognizer,
) -> Result<PathBuf, Box<dyn Error>> {
    let img_path = img_path.as_ref();
    let detections = recognize_objects_in_image_impl(img_path, img_recognize, 0.1).await?;
    let mut image = image::open(img_path)?.to_rgb8();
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

fn draw_detections(
    image: &mut RgbImage,
    detections: &ImageDetections,
) -> Result<(), ab_glyph::InvalidFont> {
    let font = FontRef::try_from_slice(include_bytes!("../assets/LiberationSans-Bold.ttf"))?;
    let (width, height) = image.dimensions();
    let font_size = (width as f32).clamp(FONT_SIZE.0, FONT_SIZE.1);
    let mut labels = Vec::new();

    for detection in detections.iter() {
        let (x1, y1) = detection.xyxy.top_left_corner();
        let (x2, y2) = detection.xyxy.bottom_right_corner();
        if ![x1, y1, x2, y2].iter().all(|value| value.is_finite()) {
            continue;
        }

        let left = x1.floor().clamp(0.0, width as f32) as u32;
        let top = y1.floor().clamp(0.0, height as f32) as u32;
        let right = x2.ceil().clamp(0.0, width as f32) as u32;
        let bottom = y2.ceil().clamp(0.0, height as f32) as u32;
        if right <= left || bottom <= top {
            continue;
        }

        // Draw a three-pixel border inward so it stays within the image.
        for inset in 0..3 {
            let box_width = (right - left).saturating_sub(2 * inset);
            let box_height = (bottom - top).saturating_sub(2 * inset);
            if box_width == 0 || box_height == 0 {
                break;
            }
            let rect = Rect::at((left + inset) as i32, (top + inset) as i32)
                .of_size(box_width, box_height);
            draw_hollow_rect_mut(image, rect, RED);
        }
        labels.push((detection, left, top));
    }

    for (detection, left, top) in labels {
        let label = format!(
            "{:?} | {:.0}% | {:.2} m",
            detection.name,
            detection.confidence * 100.0,
            detection.distance
        );
        let (text_width, text_height) = text_size(font_size, &font, &label);
        // Shrink long labels to fit rather than clipping their distance value.
        let scale = ((width.saturating_sub(2 * PADDING)) as f32 / text_width as f32)
            .min((height.saturating_sub(2 * PADDING)) as f32 / text_height as f32)
            .min(1.0);
        if scale <= 0.0 {
            continue;
        }
        let label_size = font_size * scale;
        let (text_width, text_height) = text_size(label_size, &font, &label);
        let label_width = (text_width + 2 * PADDING).min(width);
        let label_height = (text_height + 2 * PADDING).min(height);
        let label_x = left.min(width - label_width);
        let label_y = if top >= label_height {
            top - label_height
        } else {
            top.min(height - label_height)
        };
        let background =
            Rect::at(label_x as i32, label_y as i32).of_size(label_width, label_height);
        draw_filled_rect_mut(image, background, RED);
        draw_hollow_rect_mut(image, background, BLACK);
        draw_text_mut(
            image,
            WHITE,
            (label_x + PADDING) as i32,
            (label_y + PADDING) as i32,
            label_size,
            &font,
            &label,
        );
    }

    Ok(())
}
