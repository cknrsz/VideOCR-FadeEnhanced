# Compilation instructions
# nuitka-project: --standalone
# nuitka-project: --no-prefer-source-code
# nuitka-project: --include-windows-runtime-dlls=yes
# nuitka-project-if: {OS} == "Windows":
#     nuitka-project: --output-filename=videocr-cli
# nuitka-project-if: {OS} == "Linux":
#     nuitka-project: --output-filename=videocr-cli.bin

# Windows-specific metadata for the executable
# nuitka-project-if: {OS} == "Windows":
#     nuitka-project-set: APP_VERSION = (__import__("sys").path.insert(0, "..") or __import__("_version").__version__)
#     nuitka-project: --file-description="VideOCR CLI"
#     nuitka-project: --file-version={APP_VERSION}
#     nuitka-project: --product-name="VideOCR-CLI"
#     nuitka-project: --product-version={APP_VERSION}
#     nuitka-project: --copyright="timminator"

from __future__ import annotations

import argparse
import os
import sys
from contextlib import nullcontext
from typing import Callable

from wakepy import keep

from videocr import save_subtitles_to_file, utils
from videocr.frame_change import (
    DEFAULT_BLOCK_SIZE,
    DEFAULT_FRAME_CHANGE_METHOD,
    DEFAULT_MAE_THRESHOLD,
    DEFAULT_SSIM_THRESHOLD,
    DEFAULT_TIGHT_BOX_SSIM_THRESHOLD,
)
from videocr.lang_dictionaries import GOOGLE_LENS_LANGS, PADDLEOCR_LANGS


# custom validators for argparse
def valid_video_path(arg: str) -> str:
    if not os.path.isfile(arg):
        raise argparse.ArgumentTypeError(f"Video file does not exist or is not a valid file: '{arg}'")
    return arg


def valid_output_path(arg: str) -> str:
    dir_name = os.path.dirname(arg) or '.'
    if not os.path.isdir(dir_name):
        raise argparse.ArgumentTypeError(f"Output directory does not exist: '{dir_name}'")
    if not os.access(dir_name, os.W_OK):
        raise argparse.ArgumentTypeError(f"Output directory is not writable: '{dir_name}'")
    return arg


def valid_output_dir_path(arg: str) -> str:
    if os.path.exists(arg) and not os.path.isdir(arg):
        raise argparse.ArgumentTypeError(f"Path exists and is not a directory: '{arg}'")
    parent_dir = os.path.dirname(os.path.abspath(arg)) or '.'
    if not os.path.isdir(parent_dir):
        raise argparse.ArgumentTypeError(f"Parent directory does not exist: '{parent_dir}'")
    if not os.access(parent_dir, os.W_OK):
        raise argparse.ArgumentTypeError(f"Parent directory is not writable: '{parent_dir}'")
    return arg


def restricted_int(min_val: int | None = None, max_val: int | None = None) -> Callable[[str], int]:
    def validator(arg: str) -> int:
        try:
            value = int(arg)
        except ValueError:
            raise argparse.ArgumentTypeError(f"Must be an integer. Got '{arg}'") from None

        if min_val is not None and value < min_val:
            raise argparse.ArgumentTypeError(f"Value must be >= {min_val}")
        if max_val is not None and value > max_val:
            raise argparse.ArgumentTypeError(f"Value must be <= {max_val}")
        return value
    return validator


def restricted_float(min_val: float | None = None, max_val: float | None = None) -> Callable[[str], float]:
    def validator(arg: str) -> float:
        try:
            value = float(arg)
        except ValueError:
            raise argparse.ArgumentTypeError(f"Must be a decimal number. Got '{arg}'") from None

        if min_val is not None and value < min_val:
            raise argparse.ArgumentTypeError(f"Value must be >= {min_val}")
        if max_val is not None and value > max_val:
            raise argparse.ArgumentTypeError(f"Value must be <= {max_val}")
        return value
    return validator


def valid_mae_threshold(arg: str) -> float:
    value = restricted_float(0, 255)(arg)
    if not 0 <= value <= 255:
        raise argparse.ArgumentTypeError("MAE Threshold must be a finite number from 0 to 255.")
    return value


def valid_time_string(arg: str) -> str:
    if not arg:
        return ""
    try:
        utils.get_ms_from_time_str(arg)
        return arg
    except ValueError:
        raise argparse.ArgumentTypeError(f"Invalid time format '{arg}'. Use MM:SS or HH:MM:SS.") from None


def valid_alignment_name(arg: str) -> str | None:
    if not arg:
        return None
    if arg in utils.VALID_ALIGNMENT_NAMES:
        return utils.ALIGNMENT_MAP[arg]
    allowed_values = ", ".join(sorted(list(utils.VALID_ALIGNMENT_NAMES)))
    raise argparse.ArgumentTypeError(f"Invalid alignment '{arg}'. Allowed values are: {allowed_values}")


def main() -> None:
    parser = argparse.ArgumentParser(description='Extract subtitles from a video using PaddleOCR or Google Lens.')

    parser.add_argument('--video_path', type=valid_video_path, required=True, help='Path to the video file')
    parser.add_argument('--output', type=valid_output_path, help='Output subtitle file path (default: subtitle.srt or subtitle.ass)')
    parser.add_argument('--subtitle_format', choices=['srt', 'ass'], help='Subtitle format (defaults to the output path extension)')
    parser.add_argument('--refine_subtitle_tracks', nargs='?', const=True, type=lambda x: x.lower() == 'true', default=False,
                        help='Recover subtitle boundaries and attach missed or incomplete frames (default: false)')
    parser.add_argument('--restore_fade_animation', nargs='?', const=True, type=lambda x: x.lower() == 'true', default=False,
                        help='Estimate fade-in/out and emit ASS animation. Requires boundary recovery and ASS output.')
    parser.add_argument('--ass_review_hints', nargs='?', const=True, type=lambda x: x.lower() == 'true', default=False,
                        help='Write timeline review hints into ASS Effect column for suspicious cues (ASS + boundary recovery only, default: false)')
    parser.add_argument('--refinement_debug', type=valid_output_path,
                        help='Write recovery evidence and decisions as JSON Lines. Without boundary recovery, analyze only.')
    parser.add_argument('--ocr_engine', type=str, choices=['paddleocr', 'google_lens'], default='paddleocr', help='OCR engine to use in the recognition step (default: paddleocr)')
    parser.add_argument('--lang', type=str, default='en', help='OCR language code (default: en)')
    parser.add_argument('--time_start', type=valid_time_string, default='0:00', help='Start time (MM:SS or HH:MM:SS)')
    parser.add_argument('--time_end', type=valid_time_string, default='', help='End time (MM:SS or HH:MM:SS)')
    parser.add_argument('--conf_threshold', type=restricted_int(0, 100), default=75, help='Confidence threshold (PaddleOCR only, default: 75)')
    parser.add_argument('--sim_threshold', type=restricted_int(0, 100), default=80, help='Similarity threshold (default: 80)')
    parser.add_argument('--max_merge_gap', type=restricted_float(min_val=0.0), default=0.1, help='Maximum time gap in seconds to merge similar subtitles (default: 0.1)')
    parser.add_argument('--use_fullframe', type=lambda x: x.lower() == 'true', default=False, help='Use full frame for OCR (default: false)')
    parser.add_argument('--use_gpu', type=lambda x: x.lower() == 'true', default=False, help='Enable GPU usage (default: false)')
    parser.add_argument('--use_angle_cls', type=lambda x: x.lower() == 'true', default=False, help='Enable Classification (PaddleOCR only, default: false)')
    parser.add_argument('--use_server_model', type=lambda x: x.lower() == 'true', default=False, help='Enable usage of server model (default: false)')
    parser.add_argument('--det_model', choices=['standard', 'server', 'manga'], default=None, help='PaddleOCR text detection model (standard, server, or manga)')
    parser.add_argument('--rec_model', choices=['standard', 'server', 'manga', 'hayai'], default=None, help='Recognition model. Hayai requires horizontal Japanese, Manga/Server DET and no angle classification. Confidence threshold applies to Paddle REC.')
    parser.add_argument('--brightness_threshold', type=restricted_int(0, 255), default=None, help='Brightness threshold')
    parser.add_argument('--ssim_threshold', type=restricted_int(0, 100), default=DEFAULT_SSIM_THRESHOLD, help='SSIM similarity threshold for initial frame filtering in Step 1 (default: 90)')
    parser.add_argument('--tight_ssim_threshold', type=restricted_int(0, 100), default=DEFAULT_TIGHT_BOX_SSIM_THRESHOLD, help='Tight-box SSIM similarity threshold for Step 2b recognition deduplication (default: 80)')
    parser.add_argument('--frame_change_method', choices=['ssim', 'block_mae'], default=DEFAULT_FRAME_CHANGE_METHOD,
                        help='Initial frame filtering method (default: ssim)')
    parser.add_argument('--block_size', type=restricted_int(min_val=1), default=DEFAULT_BLOCK_SIZE,
                        help='Block MAE window edge in pixels (default: 8)')
    parser.add_argument('--mae_threshold', type=valid_mae_threshold, default=DEFAULT_MAE_THRESHOLD,
                        help='Block MAE change threshold on the 0-255 scale (default: 2.5)')
    parser.add_argument('--subtitle_position', type=str, choices=['center', 'left', 'right', 'any'], default='center', help='Subtitle position alignment (default: center)')
    parser.add_argument('--frames_to_skip', type=restricted_int(min_val=0), default=1, help='Frames to skip (default: 1)')
    parser.add_argument('--normalize_to_simplified_chinese', type=lambda x: x.lower() == 'true', default=True, help='Normalize Traditional Chinese characters to Simplified Chinese (default: true)')
    parser.add_argument('--post_processing', type=lambda x: x.lower() == 'true', default=False, help='Enable post processing of subtitles (default: false)')
    parser.add_argument('--min_subtitle_duration', type=restricted_float(min_val=0.0), default=0.2, help='Minimum subtitle duration in seconds (default: 0.2)')
    parser.add_argument('--ocr_image_max_width', type=restricted_int(min_val=1), default=720, help='Maximum image width used for OCR (default: 720)')
    parser.add_argument('--disable_stitching', type=lambda x: x.lower() == 'true', default=False, help='Disable frame stitching for the detection pass, processing one frame at a time for maximum accuracy at the cost of speed (default: false)')
    parser.add_argument('--crop_x', type=int, default=None, help='(Zone 1) Crop start X')
    parser.add_argument('--crop_y', type=int, default=None, help='(Zone 1) Crop start Y')
    parser.add_argument('--crop_width', type=int, default=None, help='(Zone 1) Crop width')
    parser.add_argument('--crop_height', type=int, default=None, help='(Zone 1) Crop height')
    parser.add_argument('--crop_x2', type=int, default=None, help='(Zone 2) Crop start X')
    parser.add_argument('--crop_y2', type=int, default=None, help='(Zone 2) Crop start Y')
    parser.add_argument('--crop_width2', type=int, default=None, help='(Zone 2) Crop width')
    parser.add_argument('--crop_height2', type=int, default=None, help='(Zone 2) Crop height')
    parser.add_argument('--subtitle_alignment', type=valid_alignment_name, default=None, help='(Zone 1) Subtitle alignment. Allowed: bottom-left, bottom-center, bottom-right, middle-left, middle-center, middle-right, top-left, top-center, top-right')
    parser.add_argument('--subtitle_alignment2', type=valid_alignment_name, default=None, help='(Zone 2) Subtitle alignment. See --subtitle_alignment for allowed values.')
    parser.add_argument('--allow_system_sleep', type=lambda x: x.lower() == 'true', default=False, help='Allow the system to sleep during processing (default: false)')
    parser.add_argument('--save_ocr_images', type=lambda x: x.lower() == 'true', default=False, help='Save annotated detection and recognition images to disk. Recognition output is PaddleOCR only; not yet supported for Google Lens (default: false)')
    parser.add_argument('--ocr_images_output_dir', type=valid_output_dir_path, default='ocr_images', help='Directory to save OCR images to when --save_ocr_images is enabled (default: ocr_images)')
    parser.add_argument('--log_level', choices=['off', 'basic', 'enhanced'], default=None, help='Diagnostic logging level: off, basic, or enhanced (default: enhanced if --save_ocr_images is true, otherwise off)')
    parser.add_argument('--log_dir', type=valid_output_dir_path, default=None, help='Root directory for diagnostic OCR logs (defaults to --ocr_images_output_dir)')
    parser.add_argument('--boundary_model', choices=['off', 'shadow', 'active'], default=None,
                        help='1D-CNN boundary/alpha model mode: active (default when --refine_subtitle_tracks is true and bundled weights exist), shadow (diagnostic only), or off')
    parser.add_argument('--boundary_model_path', type=str, default=None,
                        help='Optional path to .npz or .onnx weights for --boundary_model')

    args = parser.parse_args()
    if args.output is None:
        args.output = f'subtitle.{args.subtitle_format or "srt"}'

    try:
        if args.ocr_engine == 'paddleocr':
            args.lang = args.lang.lower()
            if args.lang not in (set().union(*PADDLEOCR_LANGS.values())):
                raise ValueError(f"Unsupported language code '{args.lang}' for PaddleOCR.")
        if args.ocr_engine == 'google_lens' and args.lang not in GOOGLE_LENS_LANGS:
            raise ValueError(f"Unsupported language code '{args.lang}' for Google Lens.")

        if args.time_start and args.time_end:
            start_ms = utils.get_ms_from_time_str(args.time_start)
            end_ms = utils.get_ms_from_time_str(args.time_end)
            if start_ms > end_ms:
                raise ValueError(f"Start Time ({args.time_start}) cannot be after End Time ({args.time_end}).")

        crop_zones: list[dict[str, int]] = []
        if not args.use_fullframe:
            zone1_vars = [args.crop_x, args.crop_y, args.crop_width, args.crop_height]

            is_zone1_full = all(v is not None for v in zone1_vars)
            is_zone1_empty = all(v is None for v in zone1_vars)

            if is_zone1_full:
                crop_zones.append({
                    'x': args.crop_x, 'y': args.crop_y,
                    'width': args.crop_width, 'height': args.crop_height
                })
            elif not is_zone1_empty:
                raise ValueError("Partial crop coordinates detected for Zone 1. You must provide ALL four: --crop_x, --crop_y, --crop_width, and --crop_height.")

            zone2_vars = [args.crop_x2, args.crop_y2, args.crop_width2, args.crop_height2]

            is_zone2_full = all(v is not None for v in zone2_vars)
            is_zone2_empty = all(v is None for v in zone2_vars)

            if is_zone2_full:
                crop_zones.append({
                    'x': args.crop_x2, 'y': args.crop_y2,
                    'width': args.crop_width2, 'height': args.crop_height2
                })
            elif not is_zone2_empty:
                raise ValueError("Partial crop coordinates detected for Zone 2. You must provide ALL four: --crop_x2, --crop_y2, --crop_width2, and --crop_height2.")

        effective_boundary_model = args.boundary_model
        if effective_boundary_model is None:
            if args.refine_subtitle_tracks:
                from videocr.ml_boundary import resolve_default_boundary_model_path
                has_weights = bool(args.boundary_model_path) or (resolve_default_boundary_model_path() is not None)
                effective_boundary_model = 'active' if has_weights else 'off'
            else:
                effective_boundary_model = 'off'

        disable_wakelock = args.allow_system_sleep or utils.is_running_in_container()
        keep_awake_manager = nullcontext() if disable_wakelock else keep.running()

        with keep_awake_manager:
            save_subtitles_to_file(
                video_path=args.video_path,
                file_path=args.output,
                ocr_engine=args.ocr_engine,
                lang=args.lang,
                time_start=args.time_start,
                time_end=args.time_end,
                conf_threshold=args.conf_threshold,
                sim_threshold=args.sim_threshold,
                max_merge_gap_sec=args.max_merge_gap,
                use_fullframe=args.use_fullframe,
                use_gpu=args.use_gpu,
                use_angle_cls=args.use_angle_cls,
                use_server_model=args.use_server_model,
                det_model=args.det_model,
                rec_model=args.rec_model,
                brightness_threshold=args.brightness_threshold,
                ssim_threshold=args.ssim_threshold,
                subtitle_position=args.subtitle_position,
                frames_to_skip=args.frames_to_skip,
                crop_zones=crop_zones,
                normalize_to_simplified_chinese=args.normalize_to_simplified_chinese,
                post_processing=args.post_processing,
                min_subtitle_duration_sec=args.min_subtitle_duration,
                ocr_image_max_width=args.ocr_image_max_width,
                disable_stitching=args.disable_stitching,
                subtitle_alignments=[args.subtitle_alignment, args.subtitle_alignment2],
                save_ocr_images=args.save_ocr_images,
                ocr_images_output_dir=args.ocr_images_output_dir,
                frame_change_method=args.frame_change_method,
                block_size=args.block_size,
                mae_threshold=args.mae_threshold,
                tight_ssim_threshold=args.tight_ssim_threshold,
                subtitle_format=args.subtitle_format,
                refine_subtitle_tracks=args.refine_subtitle_tracks,
                restore_fade_animation=args.restore_fade_animation,
                ass_review_hints=args.ass_review_hints,
                refinement_debug=args.refinement_debug,
                log_level=args.log_level,
                log_dir=args.log_dir,
                boundary_model=effective_boundary_model,
                boundary_model_path=args.boundary_model_path,
            )
    except ValueError as e:
        print(f"Error: {e}")
        sys.exit(1)


if __name__ == '__main__':
    main()
