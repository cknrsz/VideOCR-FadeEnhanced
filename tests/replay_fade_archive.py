"""Replay archived OCR responses through the production pipeline for an A/B comparison."""
from __future__ import annotations

import argparse
import contextlib
import csv
import json
import os
import re
import statistics
import sys
import time
from functools import partial
from pathlib import Path
from unittest.mock import patch

import psutil

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'CLI'))

from videocr import utils
from videocr.video import Video


def archive_outputs(archive, arguments, *_options):
    source = Path(arguments[arguments.index('--input') + 1])
    stage = 'detection' if arguments[1] == 'text_detection' else 'recognition'
    for picture in sorted(source.glob('*.jpg')):
        raw = json.loads((archive / f'{stage}_output' / f'{picture.stem}_res.json').read_bytes())
        yield f'ppocr INFO: **********{picture}**********'
        if stage == 'detection':
            for box, score in zip(raw['dt_polys'], raw['dt_scores']):
                yield f'ppocr INFO: {[box, score]!r}'
        else:
            for box, word, score in zip(raw['rec_polys'], raw['rec_texts'], raw['rec_scores']):
                yield f'ppocr INFO: {[box, [word, score]]!r}'


def compare_boundaries(annotation, srt, v):
    cues = re.split(r'\r?\n\s*\r?\n', srt.read_text(encoding='utf-8-sig').strip())
    with annotation.open(encoding='utf-8-sig', newline='') as source:
        rows = list(csv.DictReader(source))
    errors = []
    for row in rows:
        number = int(row['srt'])
        side = row['edge']
        truth = int(row['manual'])
        text = '\n'.join(cues[number - 1].splitlines()[2:])
        closest = min((sub for sub in v.pred_subs if sub.text == text),
                      key=lambda sub: abs((sub.index_start if side == 'left' else sub.index_end + 1) - truth),
                      default=None)
        if closest is not None:
            measured = closest.index_start if side == 'left' else closest.index_end + 1
            errors.append((number, side, truth, measured, measured - truth))
    absolute_errors = [abs(error[-1]) for error in errors]
    return {
        'annotated': len(rows), 'matched': len(errors),
        'mean_absolute_error_frames': statistics.mean(absolute_errors) if errors else None,
        'max_error_frames': max(absolute_errors, default=None), 'exact': absolute_errors.count(0),
        'errors': errors,
    }


def measure(args):
    runs = {'legacy': [], 'refined': [], 'animation': []}
    latest = {}
    for _ in range(args.repeats):
        for mode in runs:
            v = Video(str(args.video), '', '', '', '', '')
            apply = mode != 'legacy'
            started = time.perf_counter()
            mock = partial(archive_outputs, args.archives)
            with open(os.devnull, 'w') as discard, contextlib.redirect_stdout(discard), patch.object(utils, 'stream_cli_process', mock):
                v.run_ocr(False, 'paddleocr', 'ja', False, '0:00', '', 75, False, None, 94, 'center', 0,
                          [{'x': 0, 'y': 660, 'width': 1280, 'height': 60}], 720, False, False, False, '',
                          frame_change_method='block_mae', block_size=8, mae_threshold=2.5,
                          refine_subtitle_tracks=apply,
                          refinement_debug=str(args.output / (mode + '.jsonl')) if apply else None)
                content = v.get_subtitles(80, .25, 'ja', False, 0, [None, None],
                                          subtitle_format='ass' if mode == 'animation' else 'srt',
                                          restore_fade_animation=mode == 'animation')
            elapsed = time.perf_counter() - started
            memory = psutil.Process().memory_info()
            runs[mode].append((elapsed, getattr(memory, 'peak_wset', memory.rss)))
            (args.output / (mode + ('.ass' if mode == 'animation' else '.srt'))).write_text(content, encoding='utf-8')
            latest[mode] = [(s.index_start, s.index_end + 1, s.text) for s in v.pred_subs]
            with (args.output / (mode + '.csv')).open('w', encoding='utf-8', newline='') as output:
                csv.writer(output).writerows(latest[mode])
            print(mode, round(elapsed, 2), round(runs[mode][-1][1] / 2**20, 1), len(v.pred_subs), flush=True)
            if args.reference and args.boundaries and mode != 'animation':
                stats = compare_boundaries(args.boundaries, args.reference, v)
                (args.output / (mode + '-endpoints.json')).write_text(json.dumps(stats, indent=2), encoding='utf-8')
                print({k: v for k, v in stats.items() if k != 'errors'}, flush=True)
        assert latest['refined'] == latest['animation'], 'ASS animation changed the resolved identity or interval'
    for mode, observations in runs.items():
        print(mode, 'wall median seconds', statistics.median(x[0] for x in observations), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('video', type=Path)
    parser.add_argument('archives', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--reference', type=Path)
    parser.add_argument('--boundaries', type=Path)
    parser.add_argument('--repeats', type=int, default=1)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    measure(args)
