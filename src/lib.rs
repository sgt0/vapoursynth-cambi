#![deny(clippy::all, clippy::pedantic, clippy::nursery, clippy::perf)]
#![allow(clippy::cast_possible_truncation)]
#![allow(clippy::cast_possible_wrap)]
#![allow(clippy::cast_sign_loss)]
#![allow(clippy::module_name_repetitions)]
#![allow(clippy::too_many_arguments)]
#![allow(clippy::unreadable_literal)]

#[macro_use]
extern crate num_derive;

mod cambi;
mod luminance;

use std::ffi::{CStr, CString, c_void};

use cambi::{CambiParams, CambiResult, ContrastArrays, adjust_window_size, cambi_score, get_tvi_for_diff};
use const_str::cstr;
use luminance::{Eotf, LumaRange};
use num_traits::FromPrimitive;
use vapours::{enums::ColorRange, frame::VapoursVideoFrameMut};
use vapoursynth4_rs::{
  ColorFamily, SampleType,
  core::CoreRef,
  declare_plugin,
  ffi::VSTransferCharacteristics,
  frame::{FrameContext, VideoFrame},
  key,
  map::{AppendMode, KeyStr, MapMut, MapRef, Value},
  node::{ActivationReason, Dependencies, Filter, FilterDependency, Node, RequestPattern, VideoNode},
  utils::is_constant_video_format,
};

#[derive(FromPrimitive)]
enum EotfParam {
  /// Automatically determine the EOTF from frame props.
  Auto = 0,

  /// ITU-R BT.1886.
  Bt1886 = 1,

  /// Perceptual quantizer (SMPTE ST 2084).
  Pq = 2,
}

/// Contrast Aware Multiscale Banding Index (CAMBI) as a VapourSynth plugin.
#[allow(clippy::doc_markdown)]
struct CambiFilter {
  node: VideoNode,

  /// CAMBI parameters that are constant across frames.
  cambi_params: CambiParams,
  tvi_threshold: f64,

  /// Electro-optical transfer function.
  eotf: EotfParam,

  /// Name of the frame property to store the CAMBI score in.
  prop: CString,

  /// Whether to store per-scale c-score frames as frame properties.
  scores: bool,

  /// Scaling factor applied to c-scores for each scale.
  scaling: f32,
}

impl Filter for CambiFilter {
  type Error = &'static CStr;
  type FrameType = VideoFrame;
  type FilterData = ();

  fn create(
    input: MapRef<'_>,
    mut output: MapMut<'_>,
    _data: Option<&Self::FilterData>,
    core: CoreRef,
  ) -> Result<(), Self::Error> {
    let Ok(node) = input.get_video_node(key!(c"clip"), 0) else {
      return Err(cstr!("cambi: failed to get clip."));
    };

    let n = node.clone();
    let vi = n.info();

    if !is_constant_video_format(vi) || vi.format.sample_type != SampleType::Integer || vi.format.bits_per_sample != 10
    {
      return Err(cstr!("cambi: only constant format 10-bit integer input is supported."));
    }

    let Some(eotf) = EotfParam::from_i64(input.get_int(key!(c"eotf"), 0).unwrap_or(0)) else {
      return Err(cstr!(
        "cambi: unrecognized `eotf` parameter value; expected one of 0, 1, or 2."
      ));
    };

    // CAMBI parameters.
    let window_size_param = input.get_int(key!(c"window_size"), 0).unwrap_or(65) as u16;
    let window_size = adjust_window_size(window_size_param, vi.width, vi.height);
    let topk = input.get_float(key!(c"topk"), 0).unwrap_or(0.6) as f32;
    let tvi_threshold = input.get_float(key!(c"tvi_threshold"), 0).unwrap_or(0.019);
    let max_log_contrast = input.get_int(key!(c"max_log_contrast"), 0).unwrap_or(2);
    let num_diffs: i32 = 1 << max_log_contrast;
    let contrast_arrays = ContrastArrays::new(num_diffs);
    let scores = input.get_int(key!(c"scores"), 0).unwrap_or(0) != 0;
    let scaling = input
      .get_float(key!(c"scaling"), 0)
      .unwrap_or_else(|_| 1.0 / f64::from(window_size_param)) as f32;
    let filter = Self {
      node,
      tvi_threshold,
      cambi_params: CambiParams {
        contrast_arrays,
        num_diffs,
        topk,
        window_size,
        width: vi.width,
        height: vi.height,
      },
      eotf,
      prop: CString::new(input.get_utf8(key!(c"prop"), 0).unwrap_or("CAMBI"))
        .expect("cambi: should be able to create a C-compatible prop name."),
      scores,
      scaling,
    };

    let deps = [FilterDependency {
      source: filter.node.as_ptr(),
      request_pattern: RequestPattern::StrictSpatial,
    }];

    core.create_video_filter(
      &mut output,
      Self::NAME,
      vi,
      Box::new(filter),
      Dependencies::new(&deps).unwrap(),
    );

    Ok(())
  }

  fn get_frame(
    &self,
    n: i32,
    activation_reason: ActivationReason,
    _frame_data: *mut *mut c_void,
    mut ctx: FrameContext,
    core: CoreRef,
  ) -> Result<Option<VideoFrame>, Self::Error> {
    match activation_reason {
      ActivationReason::Initial => {
        ctx.request_frame_filter(n, &self.node);
      }
      ActivationReason::AllFramesReady => {
        let src = self.node.get_frame_filter(n, &mut ctx);
        let format = src.get_video_format();

        // All of this `tvi_for_diff` initialization could be moved to filter
        // initialization at the cost of assuming constant color range and
        // transfer. Benchmarks indicate that this is would be a <1% performance
        // improvement, which is probably not worth the added limitation.
        let props = src.properties().expect("cambi: should be able to get frame props.");
        let range = match props
          .get_int_saturated(key!(c"_ColorRange"), 0)
          .unwrap_or(ColorRange::Limited as i32)
        {
          0 => ColorRange::Full,
          _ => ColorRange::Limited, // TODO: throw on unknown color range
        };

        let eotf = match self.eotf {
          EotfParam::Auto => match props
            .get_int_saturated(key!(c"_Transfer"), 0)
            .unwrap_or(VSTransferCharacteristics::VSC_TRANSFER_UNSPECIFIED as i32)
          {
            x if x == VSTransferCharacteristics::VSC_TRANSFER_ST2084 as i32 => Eotf::Pq,
            _ => Eotf::Bt1886,
          },
          EotfParam::Bt1886 => Eotf::Bt1886,
          EotfParam::Pq => Eotf::Pq,
        };
        let mut tvi_for_diff = Vec::<u16>::with_capacity(self.cambi_params.num_diffs as usize);
        for d in 0..self.cambi_params.num_diffs {
          tvi_for_diff.push(
            (get_tvi_for_diff(
              i32::from(self.cambi_params.contrast_arrays.diffs_to_consider[d as usize]),
              self.tvi_threshold,
              format.bits_per_sample,
              &LumaRange::new(format.bits_per_sample, range),
              &eotf,
            ) + self.cambi_params.num_diffs) as u16,
          );
        }

        let CambiResult { score, scale_c_values } = cambi_score(
          &mut core.copy_frame(&src),
          &mut core.copy_frame(&src),
          &tvi_for_diff,
          &self.cambi_params,
          self.scores,
        );

        let mut dst = core.copy_frame(&src);
        let mut props = dst.properties_mut().expect("cambi: should be able to get frame props.");
        props
          .set(KeyStr::from_cstr(&self.prop), Value::Float(score), AppendMode::Replace)
          .expect("cambi: should be able to set frame prop.");

        if let Some(scales) = scale_c_values {
          let grays = core
            .query_video_format(ColorFamily::Gray, SampleType::Float, 32, 0, 0)
            .expect("cambi: should be able to query GrayS format.");
          for (i, scale) in scales.into_iter().enumerate() {
            let mut frame = core.new_video_frame(&grays, scale.width, scale.height, Some(&src));
            let stride = frame.stride(0) as usize / size_of::<f32>();
            let plane = frame.as_mut_slice::<f32>(0);
            for (dst_row, src_row) in plane
              .chunks_exact_mut(stride)
              .zip(scale.c_values.chunks_exact(scale.width as usize))
            {
              for (dst, &c) in dst_row.iter_mut().zip(src_row) {
                *dst = c * self.scaling;
              }
            }
            let name = CString::new(format!("CAMBI_SCALE{i}"))
              .expect("cambi: should be able to create a C-compatible prop name.");
            props
              .set(
                KeyStr::from_cstr(&name),
                Value::VideoFrame(frame.freeze()),
                AppendMode::Replace,
              )
              .expect("cambi: should be able to set frame prop.");
          }
        }

        return Ok(Some(dst.freeze()));
      }
      ActivationReason::Error => {}
    }

    Ok(None)
  }

  const NAME: &'static CStr = cstr!("Cambi");
  const ARGS: &'static CStr = cstr!(
    "clip:vnode;\
    window_size:int:opt;\
    topk:float:opt;\
    tvi_threshold:float:opt;\
    max_log_contrast:int:opt;\
    eotf:int:opt;\
    prop:data:opt;\
    scores:int:opt;\
    scaling:float:opt;"
  );
  const RETURN_TYPE: &'static CStr = cstr!("clip:vnode;");
}

declare_plugin!(
  c"sgt.cambi",
  c"cambi",
  c"Contrast Aware Multiscale Banding Index (CAMBI).",
  (1, 4),
  VAPOURSYNTH_API_VERSION,
  0,
  (CambiFilter, None)
);
