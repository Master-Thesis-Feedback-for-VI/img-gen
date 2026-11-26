use std::path::Path;

use eyre::{OptionExt, Result, WrapErr, ensure};
use image::{DynamicImage, RgbImage};
use image_flow::image::{depth::DepthMap, detections::ImageDetections};
use ultralytics_inference::{
    YOLOModel,
    visualizer::color::{Colormap, DepthViz},
};

pub(super) struct YoloModels {
    objects: Option<YOLOModel>,
    depth: Option<YOLOModel>,
}

impl YoloModels {
    pub(super) fn load(output: &Path, detect_objects: bool, save_depthmap: bool) -> Result<Self> {
        let objects = detect_objects
            .then(|| YOLOModel::load(output.join("yolo26x.onnx")))
            .transpose()
            .wrap_err("Could not load the YOLO object model")?;
        // ImageDetections needs a depth map for object postprocessing.
        let depth = (detect_objects || save_depthmap)
            .then(|| YOLOModel::load(output.join("yolo26x-depth.onnx")))
            .transpose()
            .wrap_err("Could not load the YOLO depth model")?;
        Ok(Self { objects, depth })
    }

    pub(super) fn predict(
        &mut self,
        image: &DynamicImage,
        path: &Path,
        save_depthmap: bool,
    ) -> Result<(ImageDetections, Option<RgbImage>)> {
        let Some(depth_model) = &mut self.depth else {
            return Ok((ImageDetections::new(), None));
        };
        let source = path.to_string_lossy().into_owned();
        let objects = if let Some(model) = &mut self.objects {
            Some(
                model
                    .predict_image(image, source.clone())
                    .wrap_err("Object detection failed")?
                    .into_iter()
                    .next()
                    .ok_or_eyre("YOLO returned no object detection result")?,
            )
        } else {
            None
        };
        let depth = depth_model
            .predict_image(image, source)
            .wrap_err("Depth estimation failed")?
            .into_iter()
            .next()
            .and_then(|result| result.depth)
            .ok_or_eyre("YOLO returned no depth map")?;

        let (width, height) = (image.width(), image.height());
        ensure!(
            depth.data.dim() == (height as usize, width as usize),
            "YOLO depth map dimensions do not match the source image"
        );
        let heatmap = if save_depthmap {
            let colors = depth.colorize(Colormap::Jet, DepthViz::Disparity);
            Some(
                RgbImage::from_raw(width, height, colors.into_flattened())
                    .ok_or_eyre("Could not create the depth heatmap")?,
            )
        } else {
            None
        };
        let detections = objects.map_or_else(ImageDetections::new, |result| {
            ImageDetections::from_detection_result(&result, &DepthMap::from(depth), 0.1)
        });
        Ok((detections, heatmap))
    }
}
