use crate::cancel::CancellationToken;
use opencv::core::Mat;

pub trait SuperResolution {
    fn run(&mut self, input: Mat, token: &CancellationToken) -> Result<Mat, String>;
    fn set_progress_callback(&mut self, cb: Option<std::sync::Arc<dyn Fn(f32) + Send + Sync>>);
}

pub mod realesrgan;
