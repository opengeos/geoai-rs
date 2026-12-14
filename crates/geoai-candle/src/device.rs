use std::fmt;
use std::str::FromStr;

use candle_core::Device;

use crate::{CandleError, Result};

/// Hardware device preference for Candle execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DevicePreference {
    /// Pick CUDA if compiled and available, then Metal, otherwise CPU.
    #[default]
    Auto,
    /// Run on the host CPU.
    Cpu,
    /// Run on the given NVIDIA CUDA ordinal (requires the `cuda` Cargo feature).
    Cuda(usize),
    /// Run on the given Apple Metal ordinal (requires the `metal` Cargo feature).
    Metal(usize),
}

impl fmt::Display for DevicePreference {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Auto => write!(f, "auto"),
            Self::Cpu => write!(f, "cpu"),
            Self::Cuda(idx) => write!(f, "cuda:{idx}"),
            Self::Metal(idx) => write!(f, "metal:{idx}"),
        }
    }
}

impl FromStr for DevicePreference {
    type Err = CandleError;

    fn from_str(s: &str) -> Result<Self> {
        let lower = s.trim().to_ascii_lowercase();
        match lower.as_str() {
            "auto" => Ok(Self::Auto),
            "cpu" => Ok(Self::Cpu),
            "cuda" => Ok(Self::Cuda(0)),
            "metal" => Ok(Self::Metal(0)),
            _ => {
                if let Some(rest) = lower.strip_prefix("cuda:") {
                    let idx = rest.parse::<usize>().map_err(|_| {
                        CandleError::UnsupportedDevice(format!("invalid CUDA ordinal '{s}'"))
                    })?;
                    return Ok(Self::Cuda(idx));
                }
                if let Some(rest) = lower.strip_prefix("metal:") {
                    let idx = rest.parse::<usize>().map_err(|_| {
                        CandleError::UnsupportedDevice(format!("invalid Metal ordinal '{s}'"))
                    })?;
                    return Ok(Self::Metal(idx));
                }
                Err(CandleError::UnsupportedDevice(format!(
                    "unknown device '{s}' (expected auto, cpu, cuda[:N], or metal[:N])"
                )))
            }
        }
    }
}

/// Resolves a [`DevicePreference`] into a concrete Candle [`Device`].
///
/// # Errors
///
/// Returns [`CandleError::UnsupportedDevice`] when an explicit GPU device is
/// requested without the matching Cargo feature, or [`CandleError::Candle`] when
/// GPU initialization fails.
pub fn resolve_device(pref: DevicePreference) -> Result<Device> {
    match pref {
        DevicePreference::Cpu => Ok(Device::Cpu),
        DevicePreference::Auto => {
            #[cfg(feature = "cuda")]
            if let Ok(dev) = Device::new_cuda(0) {
                return Ok(dev);
            }
            #[cfg(feature = "metal")]
            if let Ok(dev) = Device::new_metal(0) {
                return Ok(dev);
            }
            Ok(Device::Cpu)
        }
        DevicePreference::Cuda(ordinal) => {
            #[cfg(feature = "cuda")]
            {
                Ok(Device::new_cuda(ordinal)?)
            }
            #[cfg(not(feature = "cuda"))]
            {
                let _ = ordinal;
                Err(CandleError::UnsupportedDevice(
                    "CUDA requested, but geoai-candle was built without the `cuda` feature".into(),
                ))
            }
        }
        DevicePreference::Metal(ordinal) => {
            #[cfg(feature = "metal")]
            {
                Ok(Device::new_metal(ordinal)?)
            }
            #[cfg(not(feature = "metal"))]
            {
                let _ = ordinal;
                Err(CandleError::UnsupportedDevice(
                    "Metal requested, but geoai-candle was built without the `metal` feature"
                        .into(),
                ))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_device_preferences() {
        assert_eq!(
            "auto".parse::<DevicePreference>().unwrap(),
            DevicePreference::Auto
        );
        assert_eq!(
            "cpu".parse::<DevicePreference>().unwrap(),
            DevicePreference::Cpu
        );
        assert_eq!(
            "cuda".parse::<DevicePreference>().unwrap(),
            DevicePreference::Cuda(0)
        );
        assert_eq!(
            "cuda:1".parse::<DevicePreference>().unwrap(),
            DevicePreference::Cuda(1)
        );
        assert_eq!(
            "metal:0".parse::<DevicePreference>().unwrap(),
            DevicePreference::Metal(0)
        );
        assert!("tpu".parse::<DevicePreference>().is_err());
    }

    #[test]
    fn resolve_cpu_succeeds() {
        let dev = resolve_device(DevicePreference::Cpu).unwrap();
        assert!(matches!(dev, Device::Cpu));
    }
}
