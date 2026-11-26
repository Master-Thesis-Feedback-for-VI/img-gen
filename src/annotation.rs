use ab_glyph::FontRef;
use eyre::{Result, WrapErr};
use image::RgbImage;
use image_flow::image::detections::{DetectionType, ImageDetections};
use imageproc::{
    drawing::{draw_filled_rect_mut, draw_hollow_rect_mut, draw_text_mut, text_size},
    pixelops::interpolate,
    rect::Rect,
};

mod label_selection;

use crate::{
    cli::Cli,
    colors::{RED, WHITE},
};
use label_selection::maximum_non_overlapping_labels;

const PADDING: u32 = 5;
const LABEL_BORDER_WIDTH: u32 = 3;
const FONT_SIZE: (f32, f32) = (58.0, 60.0);
const VERTICAL_LINE_TINT_OPACITY: f32 = 0.3;

struct Label {
    text: String,
    font_size: f32,
    bounds: Rect,
    is_deprioritized: bool,
}

pub(super) fn draw_vertical_lines(image: &mut RgbImage, fraction: f64, tint_outer_areas: bool) {
    let (width, height) = image.dimensions();
    if width == 0 {
        return;
    }

    let offset = f64::from(width) * fraction;
    let [left, right] = [offset, f64::from(width) - offset]
        .map(|position| (position.round() as u32).min(width - 1));

    if tint_outer_areas {
        for (x, _, pixel) in image.enumerate_pixels_mut() {
            if x < left || x > right {
                *pixel = interpolate(RED, *pixel, VERTICAL_LINE_TINT_OPACITY);
            }
        }
    }

    for y in 0..height {
        image.put_pixel(left, y, RED);
        image.put_pixel(right, y, RED);
    }
}

pub(super) fn draw_detections(
    image: &mut RgbImage,
    detections: &ImageDetections,
    cli: &Cli,
) -> Result<()> {
    if cli.no_boxes && cli.no_labels {
        return Ok(());
    }

    let font = if cli.no_labels {
        None
    } else {
        Some(
            FontRef::try_from_slice(include_bytes!("../assets/LiberationSans-Bold.ttf"))
                .wrap_err("Could not load the embedded annotation font")?,
        )
    };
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

        if !cli.no_boxes {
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
        }

        let Some(font) = &font else {
            continue;
        };
        let mut text = format!(
            "{:?} | {:.0}%",
            detection.name,
            detection.confidence * 100.0
        );
        if !cli.no_label_distance {
            text.push_str(&format!(" | {:.2} m", detection.distance));
        }
        let (text_width, text_height) = text_size(font_size, font, &text);
        // Shrink long labels to fit rather than clipping their distance value.
        let scale = ((width.saturating_sub(2 * PADDING)) as f32 / text_width as f32)
            .min((height.saturating_sub(2 * PADDING)) as f32 / text_height as f32)
            .min(1.0);
        if scale <= 0.0 {
            continue;
        }
        let label_size = font_size * scale;
        let (text_width, text_height) = text_size(label_size, font, &text);
        let label_width = (text_width + 2 * PADDING).min(width);
        let label_height = (text_height + 2 * PADDING).min(height);
        let label_x = left.min(width - label_width);
        let label_y = if top >= label_height {
            top - label_height
        } else {
            top.min(height - label_height)
        };
        labels.push(Label {
            text,
            font_size: label_size,
            bounds: Rect::at(label_x as i32, label_y as i32).of_size(label_width, label_height),
            is_deprioritized: matches!(
                detection.name,
                DetectionType::Handbag | DetectionType::Unknown(_)
            ),
        });
    }

    let Some(font) = &font else {
        return Ok(());
    };
    let rectangles: Vec<_> = labels.iter().map(|label| label.bounds).collect();
    for index in maximum_non_overlapping_labels(&rectangles, |index| labels[index].is_deprioritized)
    {
        let label = &labels[index];
        let inset = LABEL_BORDER_WIDTH as i32;
        let interior = Rect::at(label.bounds.left() + inset, label.bounds.top() + inset).of_size(
            label.bounds.width() - 2 * LABEL_BORDER_WIDTH,
            label.bounds.height() - 2 * LABEL_BORDER_WIDTH,
        );
        draw_filled_rect_mut(image, label.bounds, RED);
        draw_filled_rect_mut(image, interior, RED);
        draw_text_mut(
            image,
            WHITE,
            label.bounds.left() + PADDING as i32,
            label.bounds.top() + PADDING as i32,
            label.font_size,
            font,
            &label.text,
        );
    }

    Ok(())
}
