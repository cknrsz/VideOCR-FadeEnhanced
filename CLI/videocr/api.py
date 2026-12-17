from __future__ import annotations

import sys
from os import PathLike
from pathlib import Path

from . import utils
from .ass_export import select_format
from .diagnostics import DiagnosticLogger, resolve_log_level
from .frame_change import (
    DEFAULT_BLOCK_SIZE,
    DEFAULT_FRAME_CHANGE_METHOD,
    DEFAULT_MAE_THRESHOLD,
    DEFAULT_SSIM_THRESHOLD,
    DEFAULT_TIGHT_BOX_SSIM_THRESHOLD,
)
from .video import Video


def save_subtitles_to_file(
        video_path: str, file_path: str | PathLike[str] = 'subtitle.srt', ocr_engine: str = 'google_lens', lang: str = 'en',
        time_start: str = '0:00', time_end: str = '', conf_threshold: int = 75, sim_threshold: int = 80, max_merge_gap_sec: float = 0.1,
        use_fullframe: bool = False, use_gpu: bool = False, use_angle_cls: bool = False, use_server_model: bool = False,
        brightness_threshold: int | None = None, ssim_threshold: int = DEFAULT_SSIM_THRESHOLD, subtitle_position: str = "center", frames_to_skip: int = 1,
        crop_zones: list[dict[str, int]] | None = None, ocr_image_max_width: int = 720, disable_stitching: bool = False, post_processing: bool = False,
        min_subtitle_duration_sec: float = 0.2, normalize_to_simplified_chinese: bool = True, subtitle_alignments: list[str | None] | None = None,
        save_ocr_images: bool = False, ocr_images_output_dir: str = 'ocr_images', *,
        frame_change_method: str = DEFAULT_FRAME_CHANGE_METHOD, block_size: int = DEFAULT_BLOCK_SIZE,
        mae_threshold: float = DEFAULT_MAE_THRESHOLD, tight_ssim_threshold: int = DEFAULT_TIGHT_BOX_SSIM_THRESHOLD,
        subtitle_format: str | None = None,
        refine_subtitle_tracks: bool = False, restore_fade_animation: bool = False,
        ass_review_hints: bool = False,
        refinement_debug: str | None = None, det_model: str | None = None, rec_model: str | None = None,
        log_level: str | None = None, log_dir: str | None = None,
        boundary_model: str = 'off', boundary_model_path: str | None = None) -> None:

    subtitle_format = select_format(file_path, subtitle_format)
    if restore_fade_animation and (subtitle_format != 'ass' or not refine_subtitle_tracks):
        raise ValueError('Fade animation requires ASS output and subtitle boundary recovery.')
    if refinement_debug is not None and Path(refinement_debug).resolve() in {Path(file_path).resolve(), Path(video_path).resolve()}:
        raise ValueError('The refinement debug file must differ from the input video and subtitle output.')

    if crop_zones is None:
        crop_zones = []

    if subtitle_alignments is None:
        subtitle_alignments = [None, None]
    elif len(subtitle_alignments) == 1:
        subtitle_alignments.append(None)

    effective_log_level = resolve_log_level(log_level, save_ocr_images)
    effective_log_dir = log_dir if log_dir is not None else ocr_images_output_dir

    paddleocr_path = utils.find_executable("paddleocr")
    if use_gpu and utils.is_cpu_only_paddleocr(paddleocr_path):
        print("Note: CPU-only PaddleOCR runtime detected; using CPU mode.", flush=True)
        use_gpu = False
    try:
        utils.perform_hardware_check(paddleocr_path, use_gpu)
    except SystemExit as e:
        print(e, flush=True)
        sys.exit(1)

    if ocr_engine == 'paddleocr':
        det_model_dir, rec_model_dir, cls_model_dir = utils.resolve_model_dirs(
            lang, use_server_model, det_model=det_model, rec_model=rec_model
        )
    else:
        # For the Text-Detection-Only Pass just the detection model is needed
        det_model_dir, rec_model_dir, cls_model_dir = utils.resolve_model_dirs(
            'en', use_server_model, det_model=det_model, rec_model=None
        )

    google_lens_path = utils.find_executable("chrome-lens")

    diag_logger: DiagnosticLogger | None = None
    if effective_log_level != 'off':
        diag_logger = DiagnosticLogger(effective_log_level, effective_log_dir, managed_externally=True)

    run_status = 'failed'
    run_error: str | None = None
    try:
        v = Video(video_path, paddleocr_path, det_model_dir, rec_model_dir, cls_model_dir, google_lens_path)
        if diag_logger is not None:
            import os
            try:
                video_size = os.path.getsize(video_path)
            except OSError:
                video_size = None
            diag_logger.set_environment_and_config(
                video_props={
                    'path': str(Path(video_path).resolve()) if Path(video_path).exists() else video_path,
                    'file_size_bytes': video_size,
                    'width': v.width,
                    'height': v.height,
                    'coded_width': v.coded_width,
                    'sample_aspect_ratio': v.sample_aspect_ratio,
                    'duration_ms': v.duration_ms,
                    'start_time_offset_ms': v.start_time_offset_ms,
                },
                models={
                    'ocr_engine': ocr_engine,
                    'effective_rec_engine': 'hayai' if (ocr_engine == 'paddleocr' and rec_model == 'hayai') else ocr_engine,
                    'det_model_mode': det_model or ('server' if use_server_model else 'standard'),
                    'rec_model_mode': rec_model or ('server' if use_server_model else 'standard') if ocr_engine == 'paddleocr' else 'google_lens',
                    'det_model_dir': det_model_dir,
                    'rec_model_dir': rec_model_dir,
                    'cls_model_dir': cls_model_dir,
                    'det_model_name': utils.get_paddle_model_name(det_model_dir) if det_model_dir else None,
                    'rec_model_name': utils.get_paddle_model_name(rec_model_dir) if (rec_model_dir and rec_model != 'hayai') else rec_model,
                },
                effective_config={
                    'output_path': str(file_path),
                    'subtitle_format': subtitle_format,
                    'lang': lang,
                    'time_start': time_start,
                    'time_end': time_end,
                    'conf_threshold': conf_threshold,
                    'sim_threshold': sim_threshold,
                    'max_merge_gap_sec': max_merge_gap_sec,
                    'use_fullframe': use_fullframe,
                    'use_gpu': use_gpu,
                    'use_angle_cls': use_angle_cls,
                    'use_server_model': use_server_model,
                    'brightness_threshold': brightness_threshold,
                    'ssim_threshold': ssim_threshold,
                    'tight_ssim_threshold': tight_ssim_threshold,
                    'frame_change_method': frame_change_method,
                    'block_size': block_size,
                    'mae_threshold': mae_threshold,
                    'subtitle_position': subtitle_position,
                    'frames_to_skip': frames_to_skip,
                    'crop_zones': crop_zones,
                    'ocr_image_max_width': ocr_image_max_width,
                    'disable_stitching': disable_stitching,
                    'post_processing': post_processing,
                    'min_subtitle_duration_sec': min_subtitle_duration_sec,
                    'normalize_to_simplified_chinese': normalize_to_simplified_chinese,
                    'subtitle_alignments': subtitle_alignments,
                    'refine_subtitle_tracks': refine_subtitle_tracks,
                    'restore_fade_animation': restore_fade_animation,
                    'ass_review_hints': ass_review_hints,
                    'refinement_debug': refinement_debug,
                    'boundary_model': boundary_model,
                    'boundary_model_path': boundary_model_path,
                    'log_level': effective_log_level,
                    'log_dir': effective_log_dir,
                    'save_ocr_images_arg': save_ocr_images,
                    'cli_argv': list(sys.argv),
                },
                use_gpu=use_gpu,
                paddleocr_path=paddleocr_path,
            )

        try:
            v.run_ocr(
                use_gpu, ocr_engine, lang, use_angle_cls, time_start, time_end, conf_threshold,
                use_fullframe, brightness_threshold, ssim_threshold, subtitle_position,
                frames_to_skip, crop_zones, ocr_image_max_width, disable_stitching,
                normalize_to_simplified_chinese, save_ocr_images, effective_log_dir,
                frame_change_method=frame_change_method, block_size=block_size, mae_threshold=mae_threshold,
                tight_ssim_threshold=tight_ssim_threshold,
                refine_subtitle_tracks=refine_subtitle_tracks, refinement_debug=refinement_debug,
                rec_model=rec_model if ocr_engine == "paddleocr" else None,
                log_level=effective_log_level, log_dir=effective_log_dir, _diagnostics=diag_logger
            )
        except Exception as e:
            run_error = str(e)
            if diag_logger is not None:
                diag_logger.log_event('ocr', 'ocr_failed', error=run_error)
            print(f"\nError: {e}", flush=True)
            sys.exit(1)

        subtitles = v.get_subtitles(sim_threshold, max_merge_gap_sec, lang, post_processing, min_subtitle_duration_sec, subtitle_alignments,
                                    subtitle_format=subtitle_format, restore_fade_animation=restore_fade_animation,
                                    ass_review_hints=ass_review_hints,
                                    boundary_model=boundary_model, boundary_model_path=boundary_model_path)

        with open(file_path, 'w+', encoding='utf-8') as f:
            f.write(subtitles)
        if diag_logger is not None:
            diag_logger.set_export_summary({
                'output_path': str(Path(file_path).resolve()) if Path(file_path).exists() else str(file_path),
                'subtitle_format': subtitle_format,
                'bytes_written': len(subtitles.encode('utf-8')),
                'exported_count': len(v.pred_subs),
                'status': 'written',
            })
        run_status = 'completed'
    except KeyboardInterrupt:
        run_status = 'interrupted'
        run_error = 'KeyboardInterrupt'
        raise
    except SystemExit as exc:
        if exc.code in (0, None):
            run_status = 'completed'
        else:
            run_status = 'failed'
            run_error = run_error or f'SystemExit({exc.code})'
        raise
    except Exception as exc:
        run_status = 'failed'
        run_error = str(exc)
        raise
    finally:
        if diag_logger is not None:
            try:
                diag_logger.finalize(status=run_status, error=run_error)
            except Exception:
                pass
