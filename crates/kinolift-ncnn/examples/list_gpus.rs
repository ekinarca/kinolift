//! Print every Vulkan device ncnn sees, with its heap budget, as JSON.
//!
//! `cargo run -p kinolift-ncnn --example list_gpus` (set `KINOLIFT_VULKAN_DRIVER` to the
//! `libMoltenVK.dylib` printed by `tools/moltenvk/fetch.sh --print-path` on macOS).

use kinolift_ncnn::{GpuConfig, GpuInstance};

fn main() {
    println!("ncnn {}", kinolift_ncnn::ncnn_version());
    match GpuInstance::new(&GpuConfig::default()).and_then(|gpu| gpu.devices_with_budget()) {
        Ok(devices) => match serde_json::to_string_pretty(&devices) {
            Ok(json) => println!("{json}"),
            Err(e) => eprintln!("cannot serialise the device table: {e}"),
        },
        Err(e) => {
            eprintln!("no Vulkan devices: {e}");
            std::process::exit(1);
        }
    }
}
