"""Masked, subpixel digital image correlation for measured camera subsets."""

from dataclasses import dataclass
from math import ceil, floor, sqrt

import numpy as np
from scipy import ndimage, signal

from .contracts import Error, boolean, finite, integer, list_, matrix, number, point, vector


@dataclass(frozen=True)
class MatchOptions:
    radius: int
    search: int
    min_overlap: float
    min_texture: float
    min_score: float
    separation: float
    affine: bool
    repeat_limit: float
    saturation: bool

    @classmethod
    def read(cls, values):
        return cls(integer(values.get('subset_radius_px', 6), 'Subset radius', 3, 24),
                   integer(values.get('search_radius_px', 14), 'Correlation search radius', 1, 48),
                   number(values.get('minimum_overlap', .90), 'Minimum paired subset support', .55, 1),
                   number(values.get('minimum_texture', .011), 'Minimum reference texture (normalized)', .00001, .5),
                   number(values.get('minimum_score', .74), 'Minimum normalized correlation', .1, .9999),
                   number(values.get('minimum_peak_separation', .015), 'Minimum distinct peak margin', 0, .5),
                   boolean(values.get('refine_affine', False), 'Local affine refinement'),
                   number(values.get('reverse_check_px', .9), 'Bidirectional native pixel tolerance', 0, 12),
                   boolean(values.get('mask_saturation', True), 'Exclude clipped sensor points'))

    def public(self):
        return {'subset_radius_px': self.radius, 'search_radius_px': self.search,
                'minimum_overlap': self.min_overlap, 'minimum_texture': self.min_texture,
                'minimum_score': self.min_score, 'minimum_peak_separation': self.separation,
                'refine_affine': self.affine, 'reverse_check_px': self.repeat_limit, 'mask_saturation': self.saturation}


@dataclass
class Match:
    anchor: tuple
    destination: tuple | None
    code: str
    score: float | None = None
    support: float | None = None
    alternative_margin: float | None = None
    texture: float | None = None
    covariance: object = None
    affine: object = None
    round_trip: float | None = None
    residual: float | None = None
    local_observations: int = 0

    @property
    def valid(self):
        return self.code == 'measured' and self.destination is not None

    @property
    def change(self):
        if self.destination is None:
            return None
        return np.subtract(self.destination, self.anchor)

    def public(self):
        return {'reference_xy': vector(self.anchor),
                'target_xy': None if self.destination is None else vector(self.destination),
                'displacement_px': None if self.change is None else vector(self.change),
                'status': self.code, 'correlation': finite(self.score), 'native_overlap_fraction': finite(self.support),
                'next_peak_separation': finite(self.alternative_margin), 'reference_texture': finite(self.texture),
                'subpixel_covariance_px2': None if self.covariance is None else matrix(self.covariance),
                'local_target_affine': None if self.affine is None else matrix(self.affine),
                'reverse_reference_error_px': finite(self.round_trip), 'normalized_residual': finite(self.residual),
                'observed_local_native_count': self.local_observations}


def _window(array, x, y, radius):
    rows = slice(y - radius, y + radius + 1)
    cols = slice(x - radius, x + radius + 1)
    return array[rows, cols]


def _possible(array, x, y, margin):
    return margin <= x < array.shape[1] - margin and margin <= y < array.shape[0] - margin


def _range(center, radius, search, size):
    begin = max(0, center - radius - search)
    end = min(size, center + radius + search + 1)
    return begin, end


def _template(source, support, anchor, radius):
    ax, ay = (int(round(entry)) for entry in anchor)
    if not _possible(source, ax, ay, radius):
        return None
    return _window(source, ax, ay, radius), _window(support, ax, ay, radius), (ax, ay)


def _score_grid(fixed, fixed_mask, search, search_mask, min_samples):
    fixed_mask = fixed_mask.astype(float)
    search_mask = search_mask.astype(float)
    left = fixed * fixed_mask
    right = search * search_mask

    def relate(a, b):
        return signal.correlate(a, b, mode='valid', method='fft')

    count = np.rint(relate(search_mask, fixed_mask)).clip(0)
    count_safe = np.maximum(count, 1)
    total_a = relate(search_mask, left)
    total_b = relate(right, fixed_mask)
    moment_aa = relate(search_mask, left * fixed) - total_a * total_a / count_safe
    moment_bb = relate(right * search, fixed_mask) - total_b * total_b / count_safe
    total_pair = relate(right, left) - total_a * total_b / count_safe
    scale = np.sqrt(moment_aa.clip(0) * moment_bb.clip(0))
    good = (count >= min_samples) & (scale > 1e-10)
    score = np.full(count.shape, -np.inf, dtype=float)
    score[good] = np.clip(total_pair[good] / scale[good], -1, 1)
    return score, count


def _quadratic_patch(scores, y, x):
    if x == 0 or y == 0 or x == scores.shape[1] - 1 or y == scores.shape[0] - 1:
        return np.zeros(2), None
    local = scores[y - 1:y + 2, x - 1:x + 2]
    if not np.isfinite(local).all():
        return np.zeros(2), None
    dx = (local[1, 2] - local[1, 0]) / 2
    dy = (local[2, 1] - local[0, 1]) / 2
    xx = local[1, 2] - 2 * local[1, 1] + local[1, 0]
    yy = local[2, 1] - 2 * local[1, 1] + local[0, 1]
    xy = (local[2, 2] - local[0, 2] - local[2, 0] + local[0, 0]) / 4
    hessian = np.array([[xx, xy], [xy, yy]])
    if np.linalg.eigvalsh(hessian)[1] > -1e-6:
        return np.zeros(2), None
    offset = -np.linalg.solve(hessian, [dx, dy])
    if np.max(np.abs(offset)) > .85:
        return np.zeros(2), None
    uncertainty = max(1e-5, 1 - local[1, 1]) * np.linalg.inv(-hessian)
    return offset, uncertainty


def _alternative(scores, y, x):
    yy, xx = np.ogrid[:scores.shape[0], :scores.shape[1]]
    others = scores[(yy - y) ** 2 + (xx - x) ** 2 > 5]
    highest = float(scores[y, x])
    if not np.isfinite(others).any():
        return None
    return highest - float(np.max(others))


def _candidate(left, lim_left, right, lim_right, anchor, prediction, options):
    radius = options.radius
    piece = _template(left, lim_left, anchor, radius)
    if piece is None:
        return Match(anchor, None, 'reference subset extends beyond the sensor')
    ref, refmask, integer_anchor = piece
    wanted = ceil(options.min_overlap * refmask.size - 1e-9)
    if np.count_nonzero(refmask) < wanted:
        return Match(anchor, None, 'reference subset has insufficient original support')
    texture = float(ref[refmask].std())
    if texture < options.min_texture:
        return Match(anchor, None, 'reference subset has weak speckle texture', texture=texture)
    px, py = (int(round(n)) for n in prediction)
    xa, xb = _range(px, radius, options.search, right.shape[1])
    ya, yb = _range(py, radius, options.search, right.shape[0])
    if xb - xa < ref.shape[1] or yb - ya < ref.shape[0]:
        return Match(anchor, None, 'predicted correspondence leaves the recorded sensor', texture=texture)
    scores, counts = _score_grid(ref, refmask, right[ya:yb, xa:xb], lim_right[ya:yb, xa:xb], wanted)
    jy, ix = np.unravel_index(np.argmax(scores), scores.shape)
    score = float(scores[jy, ix])
    if not np.isfinite(score):
        return Match(anchor, None, 'current window has no suitable paired support', texture=texture)
    fraction = float(counts[jy, ix] / refmask.size)
    separation = _alternative(scores, jy, ix)
    if score < options.min_score:
        return Match(anchor, None, 'pair correlation falls below the threshold', score, fraction, separation, texture)
    if separation is not None and separation < options.separation:
        return Match(anchor, None, 'separated camera locations fit the same subset', score, fraction, separation, texture)
    shift, covariance = _quadratic_patch(scores, jy, ix)
    center = np.array([xa + radius + ix, ya + radius + jy], dtype=float)
    destination = center + shift + np.subtract(anchor, integer_anchor)
    return Match(anchor, tuple(destination), 'measured', score, fraction, separation, texture,
                 covariance, local_observations=int(counts[jy, ix]))


def _interpolate(array, xy, order=1):
    return ndimage.map_coordinates(array, xy.T[::-1], order=order, mode='constant', cval=0, prefilter=False)


def _residual_signal(moving, template, good):
    native = template[good]
    sample = moving[good]
    fit = np.column_stack((np.ones(len(native)), sample))
    beta, *_ = np.linalg.lstsq(fit, native, rcond=None)
    return fit @ beta - native, beta


def _affine(left, left_mask, right, right_mask, match, options):
    radius = options.radius
    gy, gx = np.mgrid[-radius:radius + 1, -radius:radius + 1]
    local = np.column_stack((gx.ravel(), gy.ravel())).astype(float)
    reference = local + np.array(match.anchor)
    anchor_ok = _interpolate(left_mask.astype(float), reference) > .99
    template = _interpolate(left, reference)
    gradients = np.gradient(right.astype(float))
    moving_mask = right_mask.astype(float)
    center = np.array(match.destination)
    shape = np.eye(2)
    min_samples = ceil(options.min_overlap * len(local) - 1e-9)
    last_scale = np.inf
    estimate = None
    for _ in range(14):
        warped = local @ shape.T + center
        paired = anchor_ok & (_interpolate(moving_mask, warped) > .99)
        if np.count_nonzero(paired) < min_samples:
            break
        intensity = _interpolate(right, warped)
        residual, light = _residual_signal(intensity, template, paired)
        if light[1] <= 0:
            break
        rms = float(np.sqrt(np.mean(residual ** 2)))
        if rms > last_scale * 1.18:
            break
        xder = _interpolate(gradients[1], warped)[paired] * light[1]
        yder = _interpolate(gradients[0], warped)[paired] * light[1]
        local_x, local_y = (local[paired] / radius).T
        design = np.column_stack((xder, yder, xder * local_x, xder * local_y, yder * local_x, yder * local_y))
        mad = max(1e-5, float(np.median(abs(residual - np.median(residual)))) * 1.4826)
        weights = np.sqrt(np.minimum(1., 2.4 * mad / np.maximum(abs(residual), 1e-10)))
        solution, _, rank, singular_values = np.linalg.lstsq(design * weights[:, None], -residual * weights, rcond=None)
        if rank < 6 or float(singular_values[0] / singular_values[-1]) > 10**5:
            break
        covariance = np.linalg.pinv(design.T @ design)[:2, :2] * rms ** 2
        estimate = (tuple(center), shape.copy(), rms, covariance, int(np.count_nonzero(paired)))
        last_scale = rms
        if np.linalg.norm(solution) < .0005:
            break
        change = np.clip(solution, -.65, .65)
        next_shape = shape + change[2:].reshape(2, 2) / radius
        if np.linalg.det(next_shape) < .4 or np.linalg.det(next_shape) > 2.4:
            break
        if np.linalg.norm(center + change[:2] - match.destination) > 3:
            break
        center = center + change[:2]
        shape = next_shape
    if estimate is not None:
        match.destination, match.affine, match.residual, match.covariance, match.local_observations = estimate
    return match


class Correlator:
    def __init__(self, reference, current, sensor, options):
        self.sensor = sensor
        self.options = options
        self.left_frame = reference
        self.right_frame = current
        self.left, self.left_mask = reference.sensor_arrays(sensor, ignored_saturation=options.saturation)
        self.right, self.right_mask = current.sensor_arrays(sensor, ignored_saturation=options.saturation)

    def measure(self, anchor, predicted=None):
        options = self.options
        if predicted is None:
            predicted = anchor
        observed = _candidate(self.left, self.left_mask, self.right, self.right_mask, anchor, predicted, options)
        if not observed.valid:
            return observed
        if options.affine:
            observed = _affine(self.left, self.left_mask, self.right, self.right_mask, observed, options)
        if options.repeat_limit:
            returned = _candidate(self.right, self.right_mask, self.left, self.left_mask, observed.destination, anchor, options)
            if returned.valid:
                observed.round_trip = float(np.linalg.norm(np.subtract(returned.destination, anchor)))
            if not returned.valid or observed.round_trip > options.repeat_limit:
                observed.code = 'forward and backward reads disagree'
        return observed


def reference_points(config, sensor, radius):
    declared = config.get('points')
    if declared is not None:
        references = [point(value, 'Material tracking location') for value in list_(declared, 'Tracking locations', 1, 850)]
        if len(set(references)) != len(references):
            raise Error('A tracking location may appear only once.')
        if any(not sensor.bounds.contains(*view) for view in references):
            raise Error('An original material tracking point lies outside the native frame.')
        return references
    region = sensor.window(config.get('window'), 'Reference material window', minimum=2 * radius + 1)
    step = integer(config.get('spacing_px', max(12, radius * 2)), 'Native sampling pitch', 3, 140)
    origin_x = region.x0 + radius
    origin_y = region.y0 + radius
    count_x = max(0, (region.x1 - radius - origin_x - 1) // step + 1)
    count_y = max(0, (region.y1 - radius - origin_y - 1) // step + 1)
    if not 0 < count_x * count_y <= 850:
        raise Error('Choose a material window and sampling pitch giving 1–850 subsets.')
    return [(float(x), float(y)) for y in range(origin_y, region.y1 - radius, step)
            for x in range(origin_x, region.x1 - radius, step)]


def measured_displacements(correlator, points, predictions=None):
    if predictions is None:
        return [correlator.measure(point_) for point_ in points]
    return [correlator.measure(point_, estimated) for point_, estimated in zip(points, predictions, strict=True)]
