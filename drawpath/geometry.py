"""Independent fixture scale and camera pose on a common material plane."""

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from .contracts import Error, boolean, choice, finite, ident, integer, list_, matrix, number, object_, point, vector


@dataclass
class Marker:
    key: str
    seed: tuple
    world: tuple
    center: tuple | None
    weight: float
    status: str
    support: int
    extent: tuple | None = None
    signal: float | None = None

    @property
    def valid(self):
        return self.center is not None

    def public(self):
        return {'label': self.key, 'operator_original_xy': vector(self.seed), 'surveyed_mm': vector(self.world),
                'measured_native_center_xy': None if self.center is None else vector(self.center),
                'status': self.status, 'original_pixels': self.support, 'relative_weight': finite(self.weight),
                'native_extent_xyxy': self.extent, 'native_contrast': finite(self.signal)}


def _local_pixels(frame, approx, radius):
    x, y = (int(round(value)) for value in approx)
    if not frame.roi.contains(x, y, radius):
        return None
    xloc, yloc = x - frame.roi.x0, y - frame.roi.y0
    win_y = slice(yloc - radius, yloc + radius + 1)
    win_x = slice(xloc - radius, xloc + radius + 1)
    values = frame.values[win_y, win_x].astype(float)
    mask = frame.supported[win_y, win_x]
    return values, mask, (x - radius, y - radius)


def _peak_component(signal, supported, threshold, given):
    weights = np.maximum(signal - threshold, 0) * supported
    labeled, total = ndimage.label(weights > 0)
    if not total:
        return None
    components = ndimage.find_objects(labeled)
    evaluated = []
    for key, (yrange, xrange) in enumerate(components, 1):
        tag = labeled[yrange, xrange] == key
        if np.count_nonzero(tag) < 4:
            continue
        iy, ix = np.nonzero(tag)
        peak = weights[yrange, xrange][tag]
        xy = np.column_stack((ix + xrange.start, iy + yrange.start))
        center = np.average(xy, axis=0, weights=peak)
        distance = np.linalg.norm(center - given)
        box = (int(xrange.start), int(yrange.start), int(xrange.stop), int(yrange.stop))
        evaluated.append((distance, center, box, peak, xy))
    if not evaluated:
        return None
    evaluated.sort(key=lambda row: row[0])
    if len(evaluated) > 1 and evaluated[1][0] - evaluated[0][0] < .45:
        return None
    return evaluated[0]


def marker(frame, raw, radius_default, contrast_default):
    setting = object_(raw, 'Fixture marker')
    key = ident(setting.get('id'), 'Fixture marker identity')
    initial = point(setting.get('native'), 'Marker native seed')
    surveyed = point(setting.get('world_mm'), 'Independently surveyed marker position')
    radius = integer(setting.get('radius_px', radius_default), 'Marker search radius', 3, 32)
    polarity = choice(setting.get('polarity', 'dark'), 'Marker polarity', ('dark', 'bright', 'operator'))
    weight = number(setting.get('weight', 1), 'Marker nominal confidence weight', .001, 1000)
    quality = number(setting.get('contrast_fraction', contrast_default), 'Original marker contrast', .001, .9)
    sample = _local_pixels(frame, initial, radius)
    if sample is None:
        return Marker(key, initial, surveyed, None, weight, 'marker window is outside the captured sensor region', 0)
    pixels, supported, origin = sample
    count = int(supported.sum())
    if count < int(.72 * supported.size):
        return Marker(key, initial, surveyed, None, weight, 'marker window lacks original support', count)
    if polarity == 'operator':
        status = frame.at(*(int(round(value)) for value in initial))[1]
        if status != 'original detector code':
            return Marker(key, initial, surveyed, None, weight, status, count)
        return Marker(key, initial, surveyed, initial, weight, 'operator marked original coordinate', count)
    by, bx = np.indices(pixels.shape)
    rim = supported & ((by <= 1) | (bx <= 1) | (by >= pixels.shape[0] - 2) | (bx >= pixels.shape[1] - 2))
    if np.count_nonzero(rim) < radius * 2:
        return Marker(key, initial, surveyed, None, weight, 'no measured marker background', count)
    background = float(np.median(pixels[rim]))
    sign = -1 if polarity == 'dark' else 1
    signed = sign * (pixels - background)
    enough = quality * frame.saturation
    found = _peak_component(signed, supported, enough, np.subtract(initial, origin))
    if found is None:
        return Marker(key, initial, surveyed, None, weight, 'no unique native marker contrast', count)
    distance, center, box, peak, xy = found
    if distance > radius * .7:
        return Marker(key, initial, surveyed, None, weight, 'detected dark or bright component lies outside the allowed seed shift', count)
    if box[0] == 0 or box[1] == 0 or box[2] == pixels.shape[1] or box[3] == pixels.shape[0]:
        return Marker(key, initial, surveyed, None, weight, 'native marker touches the selected search border', count)
    spread = float(np.average(np.sum((xy - center) ** 2, axis=1), weights=peak))
    center = tuple(np.add(center, origin))
    bounds = tuple(int(value + origin[i % 2]) for i, value in enumerate(box))
    contrast = (enough + float(np.max(peak))) / frame.saturation
    return Marker(key, initial, surveyed, center, weight / max(1, spread), 'centroid from original supported component',
                  int(len(peak)), bounds, contrast)


@dataclass
class Transform:
    linear: np.ndarray
    offset: np.ndarray
    form: str
    residuals: np.ndarray
    weighted_rms: float
    source_scale: tuple
    keep: np.ndarray

    def forward(self, values):
        return np.asarray(values) @ self.linear.T + self.offset

    def reverse(self, values):
        return (np.asarray(values) - self.offset) @ np.linalg.inv(self.linear).T

    def forward_jacobian(self):
        return self.linear

    def public(self):
        singular = np.linalg.svd(self.linear, compute_uv=False)
        return {'form': self.form, 'target_from_original_linear': matrix(self.linear),
                'target_origin_from_original': vector(self.offset), 'determinant': finite(np.linalg.det(self.linear)),
                'singular_length_scales': vector(singular), 'weighted_rms': finite(self.weighted_rms),
                'fitted_positions': int(np.count_nonzero(self.keep)), 'initial_positions': int(len(self.keep)),
                'container': list(self.source_scale)}


def _linear_fit(source, target, weights, form):
    total = float(weights.sum())
    if total <= 1e-9:
        raise Error('No usable independent fixture points remain.')
    mean_a = np.average(source, axis=0, weights=weights)
    mean_b = np.average(target, axis=0, weights=weights)
    zr_a = source - mean_a
    zr_b = target - mean_b
    if form == 'translation':
        return np.eye(2), mean_b - mean_a
    if form == 'affine':
        weighted = zr_a * np.sqrt(weights[:, None])
        change, _, rank, singular = np.linalg.lstsq(weighted, zr_b * np.sqrt(weights[:, None]), rcond=None)
        if rank < 2 or singular[-1] < 1e-6 or singular[0] / singular[-1] > 1e4:
            raise Error('Independent fixture markers do not span a stable two-axis sensor calibration.')
        result = change.T
    else:
        variance = float(np.sum(weights * np.sum(zr_a ** 2, axis=1)))
        if variance <= 1e-9:
            raise Error('Fixture points need separation to estimate in-plane pose.')
        origin_matrix = (zr_a * weights[:, None]).T @ zr_b
        u, singular, vt = np.linalg.svd(origin_matrix)
        orientation = np.eye(2)
        orientation[1, 1] = np.linalg.det(vt.T @ u.T)
        move = vt.T @ orientation @ u.T
        scale = 1 if form == 'rigid' else float(np.sum(singular * np.diag(orientation))) / variance
        result = move * scale
    det = float(np.linalg.det(result))
    if det <= 1e-10:
        raise Error('The declared fixture fit reverses orientation or collapses a physical axis.')
    return result, mean_b - result @ mean_a


FIT_TYPES = ('translation', 'rigid', 'similarity', 'affine')
FIT_COUNTS = {'translation': 1, 'rigid': 2, 'similarity': 2, 'affine': 3}


def fit_coordinates(source, target, weights, form, robust, physical_reject=None):
    source, target = np.asarray(source, dtype=float), np.asarray(target, dtype=float)
    weights = np.asarray(weights, dtype=float)
    if source.shape != target.shape or source.ndim != 2 or source.shape[1] != 2 or len(weights) != len(source):
        raise Error('Fixture fit needs corresponding two-axis pairs and one confidence weight per pair.')
    needed = FIT_COUNTS[form]
    if len(source) < needed:
        raise Error(f'The {form} fit needs at least {needed} distinct supported coordinate pairs.')
    initial = weights.copy()
    for _ in range(8 if robust else 1):
        linear, offset = _linear_fit(source, target, weights, form)
        difference = source @ linear.T + offset - target
        distances = np.linalg.norm(difference, axis=1)
        if not robust or len(source) == needed:
            break
        deviation = max(1e-4, float(np.median(np.abs(distances - np.median(distances)))) * 1.4826)
        limit = max(deviation * 3, float(np.median(distances)) * 1.2, 1e-3)
        candidate = initial * np.minimum(1., limit / np.maximum(1e-7, distances))
        if np.max(np.abs(candidate - weights)) <= 1e-5 * np.max(weights):
            break
        weights = candidate
    kept = np.ones(len(source), dtype=bool)
    if physical_reject is not None:
        kept = distances <= physical_reject
        if np.count_nonzero(kept) >= needed and not kept.all():
            linear, offset = _linear_fit(source, target, weights * kept, form)
            difference = source @ linear.T + offset - target
            distances = np.linalg.norm(difference, axis=1)
        else:
            kept[:] = True
    weighted = weights * kept
    rms = float(np.sqrt(np.average(distances ** 2, weights=weighted)))
    limits = (float(source[:, 0].min()), float(source[:, 1].min()), float(source[:, 0].max()), float(source[:, 1].max()))
    return Transform(linear, offset, form, distances, rms, limits, kept)


def _records(frame, config, field, minimum):
    raw = list_(config.get(field, []), field.replace('_', ' '), minimum, 96)
    radius = integer(config.get('marker_radius_px', 7), 'Fixture marker subset radius', 3, 32)
    contrast = number(config.get('marker_minimum_brightness_fraction', .15), 'Default marker contrast', .001, .9)
    items = [marker(frame, row, radius, contrast) for row in raw]
    if len(items) != len({row.key for row in items}):
        raise Error('Fixture marker names must be unique within one set.')
    return items


def fixture_calibration(case, frame, config):
    supplied = list_(config.get('markers', []), 'Fit markers', 0, 96)
    if not supplied:
        supplied = list_(case.dictionary.get('fixture_markers', []), 'Declared original fixture markers', 0, 96)
    active_config = {**config, 'markers': supplied}
    form = choice(config.get('fixture_form', 'affine'), 'Fixture transformation', FIT_TYPES)
    supported = _records(frame, active_config, 'markers', FIT_COUNTS[form])
    held = _records(frame, config, 'held_markers', 0)
    if {row.key for row in held} & {row.key for row in supported}:
        raise Error('Held-out marker identities cannot participate in fixture fitting.')
    limit = number(config.get('fixture_tolerance_mm', .12), 'Fixture acceptance tolerance (mm)', 1e-6, 1000)
    robust = boolean(config.get('robust_fit', True), 'Use robust fixture estimation')
    rejected_limit = number(config.get('exclude_marker_residual_mm', 0), 'Fixture outlier removal limit (mm)', 0, 1000)
    existing = [row for row in supported if row.valid]
    transform = fit_coordinates([row.center for row in existing], [row.world for row in existing],
                                [row.weight for row in existing], form, robust, rejected_limit or None)
    side = []
    for i, item in enumerate(existing):
        side.append({'id': item.key, 'residual_mm': finite(transform.residuals[i]), 'included': bool(transform.keep[i]),
                     'predicted_mm': vector(transform.forward(item.center)), 'original_xy': vector(item.center),
                     'independent_surveyed_mm': vector(item.world)})
    checks = []
    for item in held:
        predicted = transform.forward(item.center) if item.valid else None
        error = None if predicted is None else np.linalg.norm(predicted - item.world)
        checks.append({**item.public(), 'predicted_mm': None if predicted is None else vector(predicted),
                       'residual_mm': finite(error), 'status_against_tolerance': 'hold' if error is None else
                       'accept' if error <= limit else 'reject'})
    status = 'reject' if transform.weighted_rms > limit or any(row['status_against_tolerance'] == 'reject' for row in checks) else 'hold' if any(row['status_against_tolerance'] == 'hold' for row in checks) else 'calibrated' if checks else 'fit only'
    return transform, {'camera_exposure': frame.ref(), 'status': status, 'tolerance_mm': limit,
                       'fit': transform.public(), 'fixture_markers': [row.public() for row in supported],
                       'fitted_marker_residuals': side, 'held_out_markers': checks}


def declared_coordinate_transform(sensor, config):
    # Coordinates always have a physical scale. A saved external calibration can override
    # this only with an explicitly declared finite map in the current reference frame.
    mapping = config.get('native_to_material')
    if mapping is None:
        return np.diag(sensor.pitch), sensor.origin
    config_map = object_(mapping, 'Declared native-to-material calibration')
    rows = list_(config_map.get('linear'), 'Material transform rows', 2)
    linear = np.array([point(row, 'Material coordinate coefficient') for row in rows])
    offset = np.array(point(config_map.get('origin_mm'), 'Material plane origin'))
    if np.linalg.det(linear) <= 1e-9 or np.linalg.cond(linear) > 10000:
        raise Error('Declared material plane calibration must preserve a supported orientation and two axes.')
    return linear, offset
