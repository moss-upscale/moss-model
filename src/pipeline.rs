use crate::cancel::CancellationToken;
use crate::models::SuperResolution;
use fast_image_resize::images::Image;
use fast_image_resize::{FilterType, PixelType, ResizeAlg, ResizeOptions, Resizer};
use opencv::{core, prelude::*};

#[derive(Clone, Copy)]
pub enum ScaleStrategy {
    /// One SR pass at base_scale, then interpolate to target.
    SinglePass,
    /// SR passes so that base^passes is nearest to target (minimize final interpolation).
    NearestPower,
    /// SR passes so that base^passes >= target, favor slight downscale at the end.
    CeilPower,
    /// SR passes so that base^passes <= target, favor slight upscale at the end.
    FloorPower,
}

pub struct SrPipeline {
    model: Box<dyn SuperResolution>,
    base_scale: f64,
    strategy: ScaleStrategy,
    progress_cb: Option<std::sync::Arc<dyn Fn(f32) + Send + Sync>>,
}

impl SrPipeline {
    fn compute_passes(&self, target_scale: f64) -> i32 {
        match self.strategy {
            ScaleStrategy::SinglePass => 1,
            ScaleStrategy::NearestPower => {
                let n_real = target_scale.ln() / self.base_scale.ln();
                n_real.round() as i32
            }
            ScaleStrategy::CeilPower => {
                let n_real = target_scale.ln() / self.base_scale.ln();
                n_real.ceil() as i32
            }
            ScaleStrategy::FloorPower => {
                let n_real = target_scale.ln() / self.base_scale.ln();
                n_real.floor() as i32
            }
        }
        .max(0)
    }

    fn install_model_progress(&mut self, i: i32, passes: i32) {
        if let Some(cb) = &self.progress_cb {
            let total_steps = (passes + 1) as f32;
            let base = (i as f32) / total_steps;
            let span = 1.0f32 / total_steps;
            self.model.set_progress_callback(Some({
                let cb = cb.clone();
                std::sync::Arc::new(move |p| {
                    let v = (base + p.clamp(0.0, 1.0) * span).min(1.0);
                    cb(v);
                })
            }));
        } else {
            self.model.set_progress_callback(None);
        }
    }

    fn fast_resize(current: &Mat, w_target: i32, h_target: i32, ratio: f64) -> Result<Mat, String> {
        let w_cur = current.cols();
        let h_cur = current.rows();
        let channels = current.channels();
        let pixel_type = match channels {
            1 => PixelType::U8,
            3 => PixelType::U8x3,
            4 => PixelType::U8x4,
            _ => return Err(format!("Unsupported channels: {}", channels)),
        };
        let src_buf = current.data_bytes().map_err(|e| e.to_string())?.to_vec();
        let src_image = Image::from_vec_u8(w_cur as u32, h_cur as u32, src_buf, pixel_type).map_err(|e| e.to_string())?;
        let mut dst_image = Image::new(w_target as u32, h_target as u32, pixel_type);
        let alg = if ratio < 1.0 {
            ResizeAlg::Convolution(FilterType::Box)
        } else {
            ResizeAlg::Convolution(FilterType::Lanczos3)
        };
        let mut resizer = Resizer::new();
        let options = ResizeOptions::new().resize_alg(alg);
        resizer.resize(&src_image, &mut dst_image, &options).map_err(|e| e.to_string())?;
        let mat_type = match channels {
            1 => core::CV_8UC1,
            3 => core::CV_8UC3,
            4 => core::CV_8UC4,
            _ => unreachable!(),
        };
        let mut out = Mat::new_rows_cols_with_default(h_target, w_target, mat_type, core::Scalar::default()).map_err(|e| e.to_string())?;
        let out_bytes = out.data_bytes_mut().map_err(|e| e.to_string())?;
        out_bytes.copy_from_slice(dst_image.buffer());
        log::info!(
            "Pipeline resize: {}x{} -> {}x{}, method={}",
            w_cur,
            h_cur,
            w_target,
            h_target,
            match alg {
                ResizeAlg::Convolution(FilterType::Box) => "BOX",
                ResizeAlg::Convolution(FilterType::Lanczos3) => "LANCZOS3",
                _ => "UNKNOWN",
            }
        );
        Ok(out)
    }
    pub fn new(model: Box<dyn SuperResolution>, base_scale: f64) -> Self {
        // Default: NearestPower to minimize final interpolation from achieved scale to target.
        Self {
            model,
            base_scale,
            strategy: ScaleStrategy::NearestPower,
            progress_cb: None,
        }
    }

    pub fn set_strategy(&mut self, strategy: ScaleStrategy) {
        self.strategy = strategy;
        log::info!(
            "Pipeline strategy set: {}",
            match strategy {
                ScaleStrategy::SinglePass => "SinglePass",
                ScaleStrategy::NearestPower => "NearestPower",
                ScaleStrategy::CeilPower => "CeilPower",
                ScaleStrategy::FloorPower => "FloorPower",
            }
        );
    }

    pub fn set_progress_callback<F>(&mut self, cb: F)
    where
        F: Fn(f32) + Send + Sync + 'static,
    {
        self.progress_cb = Some(std::sync::Arc::new(cb));
    }

    pub fn run_to_scale(&mut self, input: Mat, target_scale: f64, token: &CancellationToken) -> Result<Mat, String> {
        // Strategy selects how many SR passes to run before final interpolation.
        let passes = self.compute_passes(target_scale);

        log::info!(
            "Pipeline run_to_scale: target_scale={}, base_scale={}, strategy_passes={}",
            target_scale,
            self.base_scale,
            passes
        );

        // Apply SR iteratively.
        let mut current = input;
        for i in 0..passes {
            if token.is_cancelled() {
                return Err("Cancelled".to_string());
            }
            log::debug!("Pipeline SR pass start");
            self.install_model_progress(i, passes);
            current = self.model.run(current, token)?;
            log::debug!("Pipeline SR pass end: current={}x{}", current.cols(), current.rows());
            if let Some(cb) = &self.progress_cb {
                let total_steps = (passes + 1) as f32;
                let v = ((i + 1) as f32) / total_steps;
                cb(v);
            }
        }

        // Ratio from achieved scale to target.
        let achieved_scale = if passes == 0 { 1.0 } else { self.base_scale.powi(passes) };
        let ratio = target_scale / achieved_scale;
        log::debug!("Pipeline achieved_scale={}, ratio={}", achieved_scale, ratio);

        if (ratio - 1.0).abs() < f64::EPSILON {
            if let Some(cb) = &self.progress_cb {
                cb(1.0);
            }
            return Ok(current);
        }

        if token.is_cancelled() {
            return Err("Cancelled".to_string());
        }
        let w_cur = current.cols();
        let h_cur = current.rows();
        let w_target = ((w_cur as f64) * ratio).round() as i32;
        let h_target = ((h_cur as f64) * ratio).round() as i32;
        let out = SrPipeline::fast_resize(&current, w_target, h_target, ratio)?;
        if let Some(cb) = &self.progress_cb {
            cb(1.0);
        }
        Ok(out)
    }
}
