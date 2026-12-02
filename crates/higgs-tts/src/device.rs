//! Device selection by name, mirroring the omnivoice crate so both engines
//! understand the app's `settings.device` values.

use anyhow::{bail, Result};
use candle_core::Device;

pub fn select_device(sel: &str) -> Result<Device> {
    match sel {
        "cpu" => Ok(Device::Cpu),
        "metal" => Device::new_metal(0)
            .map_err(|e| anyhow::anyhow!("Metal device requested but unavailable: {e}")),
        #[cfg(feature = "cuda")]
        "cuda" => Device::new_cuda(0).map_err(|e| anyhow::anyhow!("CUDA device requested but unavailable: {e}")),
        #[cfg(not(feature = "cuda"))]
        "cuda" => bail!("CUDA support not compiled in"),
        "auto" => {
            #[cfg(feature = "metal")]
            if let Ok(d) = Device::new_metal(0) {
                return Ok(d);
            }
            #[cfg(feature = "cuda")]
            if let Ok(d) = Device::new_cuda(0) {
                return Ok(d);
            }
            Ok(Device::Cpu)
        }
        other => bail!("unknown device {other:?} (auto|cpu|metal|cuda)"),
    }
}
