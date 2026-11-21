use std::path::Path;

use eyre::{OptionExt, Result, WrapErr, ensure};
use image::{DynamicImage, RgbImage};
use image_flow::image::{depth::DepthMap, detections::ImageDetections};
use ultralytics_inference::{
    YOLOModel,
    visualizer::color::{Colormap, DepthViz},
};

pub(super) struct YoloModels {
    objects: YOLOModel,
    depth: YOLOModel,
}

impl YoloModels {
    pub(super) fn load(output: &Path) -> Result<Self> {
        let objects = YOLOModel::load(output.join("yolo26x.onnx"))
            .wrap_err("Could not load the YOLO object model")?;
        let depth = YOLOModel::load(output.join("yolo26x-depth.onnx"))
            .wrap_err("Could not load the YOLO depth model")?;
        Ok(Self { objects, depth })
    }

    pub(super) fn predict(
        &mut self,
        image: &DynamicImage,
        path: &Path,
    ) -> Result<(ImageDetections, RgbImage)> {
        let source = path.to_string_lossy().into_owned();
        let objects = self
            .objects
            .predict_image(image, source.clone())
            .wrap_err("Object detection failed")?
            .into_iter()
            .next()
            .ok_or_eyre("YOLO returned no object detection result")?;
        let depth = self
            .depth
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
        let colors = depth.colorize(Colormap::Jet, DepthViz::Disparity);
        let heatmap = RgbImage::from_raw(width, height, colors.into_flattened())
            .ok_or_eyre("Could not create the depth heatmap")?;
        let detections =
            ImageDetections::from_detection_result(&objects, &DepthMap::from(depth), 0.1);
        Ok((detections, heatmap))
    }
}
