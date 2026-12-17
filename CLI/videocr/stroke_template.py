"""Local RGB stroke templates and their frame-level projections."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

Rect = tuple[int, int, int, int]


def _mad(values: np.ndarray, axis: int | None = None) -> np.ndarray:
    center = np.median(values, axis=axis, keepdims=True)
    return np.asarray(1.4826 * np.median(np.abs(values - center), axis=axis))


def _highpass(image: np.ndarray, x: np.ndarray, y: np.ndarray, radius: np.ndarray) -> np.ndarray:
    # Preserve signed RGB and both directional derivatives. Avoid unsigned subtraction.
    h, w = image.shape[:2]
    center = image[y, x].astype(np.float32)
    dx = center - .5 * (image[y, np.maximum(0, x - radius)].astype(np.float32)
                        + image[y, np.minimum(w - 1, x + radius)])
    dy = center - .5 * (image[np.maximum(0, y - radius), x].astype(np.float32)
                        + image[np.minimum(h - 1, y + radius), x])
    return np.concatenate(((dx + dy) * .5, (dx - dy) * .35), axis=-1)


@dataclass
class StrokeResponse:
    value: float
    blocks: np.ndarray
    support: float
    control: float
    noise: float
    strong: float
    weak: float
    level: int
    offset: tuple[int, int] = (0, 0)
    block_p25: float = 0.0
    block_p75: float = 0.0
    block_iqr: float = 0.0
    block_std: float = 0.0
    block_min: float = 0.0


@dataclass
class StrokeTemplate:
    x: np.ndarray
    y: np.ndarray
    radius: np.ndarray
    block: np.ndarray
    line: np.ndarray
    weights: np.ndarray
    clear: np.ndarray
    background: np.ndarray
    noise: np.ndarray
    locations: np.ndarray
    coefficients: np.ndarray
    control_center: np.ndarray
    valid: np.ndarray
    clear_count: int
    background_count: int

    def _project_positions(self, image: np.ndarray, positions: np.ndarray) -> np.ndarray:
        pixels = np.take(image.reshape(-1, 3), positions, axis=0)
        votes = np.einsum('cnpr,npr->cn', pixels, self.coefficients, dtype=np.float32)
        return np.stack([np.bincount(self.block, weights=v, minlength=len(self.clear)) for v in votes])

    def project(self, image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        votes = self._project_positions(image, self.locations)
        return votes[0], votes[1:]

    def project_strokes(self, image: np.ndarray) -> np.ndarray:
        return self._project_positions(image, self.locations[:1])[0]

    def project_shifted(self, image: np.ndarray, dx: int, dy: int) -> StrokeResponse | None:
        h, w = image.shape[:2]
        x, y = self.locations % w, self.locations // w
        if x.min() + dx < 0 or x.max() + dx >= w or y.min() + dy < 0 or y.max() + dy >= h:
            return None
        votes = self._project_positions(image, self.locations + (dy * w + dx))
        response = self.response(votes[0], votes[1:])
        response.offset = dx, dy
        return response

    def response(self, main: np.ndarray, negative: np.ndarray) -> StrokeResponse:
        valid = self.valid
        scale = np.maximum(.25, self.clear - self.background)
        blocks = (main - self.background) / scale
        noise = self.noise / scale
        valid_blocks = blocks[valid]
        nv = int(valid_blocks.size)
        controls = np.abs((negative - self.control_center) / scale)[:, valid]
        if nv > 0:
            controls.sort(axis=1)
            mid = nv >> 1
            c_med = controls[:, mid] if (nv & 1) else 0.5 * (controls[:, mid - 1] + controls[:, mid])
            control = float(c_med.max())
            n_sorted = np.sort(noise[valid])
            dynamic_noise = float(4.0 * (n_sorted[mid] if (nv & 1) else 0.5 * (n_sorted[mid - 1] + n_sorted[mid])))
        else:
            control = 0.0
            dynamic_noise = 0.0
        # A local edge can excite one control position. Its influence is bounded,
        # while agreement at the expected location is still required below.
        conservative = nv < 3 or self.background_count < 2
        strong = max(.10 if not conservative else .16, dynamic_noise, .45 * control)
        weak = max(.025 if not conservative else .055, .5 * dynamic_noise, .28 * control)
        if nv > 0:
            sv = np.sort(valid_blocks)
            mid = nv >> 1
            value = float(sv[mid] if (nv & 1) else 0.5 * (sv[mid - 1] + sv[mid]))
            i25 = 0.25 * (nv - 1)
            f25 = int(i25)
            block_p25 = float(sv[f25] + (i25 - f25) * (sv[min(f25 + 1, nv - 1)] - sv[f25]))
            i75 = 0.75 * (nv - 1)
            f75 = int(i75)
            block_p75 = float(sv[f75] + (i75 - f75) * (sv[min(f75 + 1, nv - 1)] - sv[f75]))
            block_iqr = float(block_p75 - block_p25)
            block_std = float(valid_blocks.std())
            block_min = float(sv[0])
        else:
            value = 0.0
            block_p25 = block_p75 = block_iqr = block_std = block_min = 0.0
        weak_support = valid & (blocks > np.maximum(weak, 2 * noise))
        support = float(np.count_nonzero(weak_support) / nv) if nv > 0 else 0.0
        # One persistently visible line is insufficient to extend a multiline event.
        spatial = self.line[-1] == 0 or np.unique(self.line[weak_support]).size == self.line[-1] + 1
        level = 0
        control_ok = value - .55 * control >= (.025 if conservative else .012)
        if spatial and control_ok and value >= weak:
            if value >= strong and support >= .5:
                level = 2
            elif support >= .58 and (not conservative or value >= .025 + .85 * control):
                level = 1
        return StrokeResponse(
            value,
            valid_blocks,
            support,
            control,
            dynamic_noise,
            strong,
            weak,
            level,
            block_p25=block_p25,
            block_p75=block_p75,
            block_iqr=block_iqr,
            block_std=block_std,
            block_min=block_min,
        )

    def quality_summary(self) -> dict[str, float]:
        valid = self.valid
        valid_count = int(np.count_nonzero(valid))
        scale = np.maximum(.25, self.clear - self.background)
        if valid_count > 0:
            scale_median = float(np.median(scale[valid]))
            noise_median = float(np.median((self.noise / scale)[valid]))
        else:
            scale_median = 0.25
            noise_median = 0.0
        line_count = int(self.line[-1]) + 1 if len(self.line) else 1
        return {
            'valid_block_count': float(valid_count),
            'clear_count': float(self.clear_count),
            'background_count': float(self.background_count),
            'scale_median': scale_median,
            'noise_median': noise_median,
            'line_count': float(line_count),
        }


def _project(signal: np.ndarray, weights: np.ndarray, block: np.ndarray, count: int) -> np.ndarray:
    return np.bincount(block, weights=np.sum(signal * weights, axis=1), minlength=count)


def build_template(source: np.ndarray, nearby: list[np.ndarray], exterior: list[np.ndarray],
                   rects: tuple[Rect, ...]) -> StrokeTemplate | None:
    h, w = source.shape[:2]
    xs, ys, radii, block_ids, templates, lines = [], [], [], [], [], []
    block_count = 0
    for line, (x0, y0, x1, y1) in enumerate(rects):
        height = y1 - y0
        radius = max(1, min(6, round(height / 13)))
        # Include the outline outside the text detector's tight polygon.
        y_grid, x_grid = np.mgrid[max(0, y0-radius):min(h, y1+radius), max(0, x0-radius):min(w, x1+radius)]
        if x_grid.size == 0:
            continue
        high = _highpass(source, x_grid, y_grid, radius)
        energy = np.sum(high**2, axis=-1)
        # Screen for source strokes before computing time medians. A
        # generous source mask retains weaker outlines and colored strokes.
        seed = energy >= max(18, np.quantile(energy, .66))
        if np.count_nonzero(seed) < 12:
            continue
        x_seed, y_seed, seed_strokes = x_grid[seed], y_grid[seed], high[seed]
        denom = float(np.sum(seed_strokes**2))
        far_features = [_highpass(im, x_seed, y_seed, radius) for im in exterior]
        bg_features = [features for features in far_features if np.sum(features * seed_strokes) / denom < .27]
        if len(bg_features) > 3:
            bg_features = [bg_features[0], bg_features[len(bg_features) // 2], bg_features[-1]]
        background = np.median(np.stack(bg_features), axis=0) if bg_features else 0
        base = seed_strokes - background
        denom = max(1, float(np.sum(base**2)))
        local_features = [_highpass(im, x_seed, y_seed, radius) for im in nearby]
        clear = [seed_strokes]
        clear.extend(features for features in local_features if np.sum((features - background) * base) / denom >= .55)
        stable = np.median(np.stack(clear), axis=0) - background
        energy = np.zeros(x_grid.shape, dtype=np.float32)
        energy[seed] = np.sum(stable**2, axis=-1)
        lookup = np.zeros(x_grid.shape, dtype=np.intp)
        lookup[seed] = np.arange(len(stable))
        # Half to one character per block, even for one-character subtitles.
        parts = max(2, min(40, round(x_grid.shape[1] / max(9, height * .8))))
        for columns in np.array_split(np.arange(x_grid.shape[1]), parts):
            if not columns.size:
                continue
            block_energy = energy[:, columns]
            active = np.flatnonzero(block_energy.ravel() >= max(30, np.quantile(block_energy, .82)))
            if active.size < 8:
                continue
            if active.size > 104:
                active = active[np.argpartition(block_energy.ravel()[active], -104)[-104:]]
            ry, rx = np.unravel_index(active, block_energy.shape)
            rx = columns[rx]
            values = stable[lookup[ry, rx]]
            xs.append(x_grid[ry, rx])
            ys.append(y_grid[ry, rx])
            radii.append(np.full(ry.size, radius))
            block_ids.append(np.full(ry.size, block_count))
            templates.append(values / np.sum(values**2))
            lines.append(line)
            block_count += 1
    if block_count < 2 or set(lines) != set(range(len(rects))):
        return None

    x, y, radius, block, weights = (np.concatenate(parts) for parts in (xs, ys, radii, block_ids, templates))
    # Sideways offset and both outer line strips supply matched and non-stroke controls.
    line_index = np.asarray(lines)
    boxes = np.asarray(rects)[line_index[block]]
    height = boxes[:, 3] - boxes[:, 1]
    shift = np.maximum(2, (height * .32).astype(int))
    ctrl_x = np.clip(np.stack((x - shift, x + shift, x, x), axis=1), 0, w - 1)
    ctrl_y = np.clip(np.stack((y, y, boxes[:, 1] - radius - 1 - (y % 3),
                             boxes[:, 3] + radius + 1 + (y % 3)), axis=1), 0, h - 1)

    px = np.column_stack((x, ctrl_x)).T
    py = np.column_stack((y, ctrl_y)).T
    center = py * w + px
    locations = np.stack((center, py * w + np.maximum(0, px - radius),
                          py * w + np.minimum(w - 1, px + radius),
                          np.maximum(0, py - radius) * w + px,
                          np.minimum(h - 1, py + radius) * w + px), axis=-1)
    average, directional = weights[:, :3], weights[:, 3:]
    horizontal = -.25 * average - .175 * directional
    vertical = -.25 * average + .175 * directional
    coefficients = np.stack((average, horizontal, horizontal, vertical, vertical), axis=1)

    size = np.zeros(block_count)
    template = StrokeTemplate(x, y, radius, block, line_index, weights, size, size, size,
                              locations, coefficients, np.zeros((4, block_count)), size.astype(bool), 0, 0)
    source_main = template.project_strokes(source)
    raw_clear = [source_main]
    for im in nearby:
        projection = template.project_strokes(im)
        if np.median(projection - .55 * source_main) > 0 and np.mean(projection > .38 * source_main) >= .65:
            raw_clear.append(projection)
    template.clear_count = len(raw_clear)
    template.clear = np.median(np.stack(raw_clear), axis=0)
    bg = []
    neg = []
    for im in exterior:
        main, control = template.project(im)
        if np.median(main - .22 * template.clear) < 0:
            bg.append(main)
            neg.append(control)
    template.background_count = len(bg)
    if bg:
        raw = np.stack(bg)
        controls = np.stack(neg)
        exterior_level = np.median(raw / np.maximum(.25, template.clear), axis=1)
        if (len(raw) >= 4 and exterior_level[-1] - exterior_level[0] > .085
                and np.mean(np.diff(exterior_level) >= -.025) >= .75):
            # Monotone, spatially coherent samples near the boundary may
            # already carry strokes. Calibrate on the earlier quiet cluster.
            quiet = exterior_level <= min(exterior_level[:2]) + .045
            if np.count_nonzero(quiet) >= 2:
                raw, controls = raw[quiet], controls[quiet]
                template.background_count = len(raw)
        template.background = np.median(raw, axis=0)
        template.noise = _mad(raw, axis=0)
        if len(raw) >= 5:
            # Slowly changing projections can come from the rival line on
            # this side. Retain the noise of the detrended local background.
            positions = np.arange(len(raw), dtype=np.float64)
            slope = np.median(np.diff(raw, axis=0), axis=0)
            residual = raw - positions[:, None] * slope
            template.noise = np.minimum(template.noise, _mad(residual, axis=0) * 1.35)
        template.control_center = np.median(controls, axis=0)

    scale = template.clear - template.background
    template.valid = (scale > .26) & (template.noise < .22 * scale)
    if np.count_nonzero(template.valid) < 2 or set(template.line[template.valid]) != set(lines):
        return None
    return template


@dataclass
class DistinctStrokes:
    x: np.ndarray
    y: np.ndarray
    radius: np.ndarray
    block: np.ndarray
    weights: np.ndarray
    count: int
    block_fraction: float = 0.
    pixel_fraction: float = 0.

    def score(self, image: np.ndarray) -> float:
        projection = _project(_highpass(image, self.x, self.y, self.radius), self.weights, self.block, self.count)
        return float(np.median(projection))


def distinct_strokes(own: StrokeTemplate, other: StrokeTemplate, width: int) -> DistinctStrokes | None:
    # Remove pixels with comparable signed strokes in the competing template.
    # Distinct geometry alone is insufficient to vote if there are too few remaining strokes.
    own_ids = (own.y * width + own.x) * 8 + own.radius
    other_ids = (other.y * width + other.x) * 8 + other.radius
    order = np.argsort(other_ids)
    match = order[np.clip(np.searchsorted(other_ids[order], own_ids), 0, len(order) - 1)]
    a, b = own.weights, other.weights[match]
    cosine = np.sum(a * b, axis=1) / np.maximum(1e-10, np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
    valid_pixels = own.valid[own.block]
    unique = ((other_ids[match] != own_ids) | (cosine < .57)) & valid_pixels
    blocks, count = np.unique(own.block[unique], return_counts=True)
    eligible = blocks[count >= 16]
    mask = unique & np.isin(own.block, eligible)
    if np.count_nonzero(mask) < 32:
        return None
    remap = np.searchsorted(eligible, own.block[mask])
    weights = own.weights[mask]
    # Weight is originally normalized by full block energy. Restore the sub-mask scale.
    energy_fraction = np.bincount(own.block, weights=np.sum(own.weights**2, axis=1))
    subset_fraction = np.bincount(own.block[mask], weights=np.sum(weights**2, axis=1), minlength=len(energy_fraction))
    weights = weights * (energy_fraction[own.block[mask]] / subset_fraction[own.block[mask]])[:, None]
    valid_blocks = max(1, int(np.count_nonzero(own.valid)))
    total_valid_pixels = max(1, int(np.count_nonzero(valid_pixels)))
    return DistinctStrokes(
        own.x[mask], own.y[mask], own.radius[mask], remap, weights, len(eligible),
        len(eligible) / valid_blocks, int(np.count_nonzero(mask)) / total_valid_pixels,
    )


def independent_levels(rects: tuple[Rect, ...], frames: list[np.ndarray]) -> list[float] | None:
    """Two clear own frames, two disputed frames, two clear rival frames."""
    template = build_template(frames[0], [frames[1]], [], rects)
    if template is None:
        return None
    features = np.stack([_highpass(im, template.x, template.y, template.radius) for im in frames])
    ref = features[:2].mean(axis=0)
    strength = np.linalg.norm(ref, axis=1)
    # Select by actual local contrast on both sides. A difference template
    # alone also responds when a bright rival disappears into a blank.
    keep = (template.valid[template.block] & (strength >= 30)
            & (np.linalg.norm(features[0] - features[1], axis=1) < .15 * strength)
            & (np.linalg.norm(features[4:], axis=2).max(axis=0) < .12 * strength))
    blocks = template.block[keep]
    counts = np.bincount(blocks, minlength=len(template.valid))
    valid = counts >= 10
    if valid.sum() < max(3, .25 * template.valid.sum()):
        return None
    scale = np.bincount(blocks, weights=strength[keep] ** 2, minlength=len(template.valid))[valid]
    levels = []
    for frame in features[2:4]:
        dot = np.sum(frame[keep] * ref[keep], axis=1)
        votes = np.bincount(blocks, weights=dot, minlength=len(template.valid))[valid] / scale
        levels.append(float(np.median(votes)))
    return levels
