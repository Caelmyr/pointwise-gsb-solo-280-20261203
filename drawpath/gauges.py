"""Virtual extensometers measured from the same tracked material, with chronological support."""

from dataclasses import dataclass
import numpy as np

from .contracts import Error, finite, ident, list_, number, object_, point, unique, vector
from .trajectory import follow, sequence_arrays


@dataclass(frozen=True)
class Gauge:
    key: str
    front: tuple
    back: tuple
    axis: tuple
    minimum_strain: float | None
    maximum_strain: float | None

    def public(self):
        return {'id': self.key, 'from_sensor_xy': list(self.front), 'to_sensor_xy': list(self.back),
                'positive_material_axis': list(self.axis), 'minimum_permitted_strain': self.minimum_strain,
                'maximum_permitted_strain': self.maximum_strain}


def _default_gauges(case):
    custom = case.dictionary.get('gauges', [])
    if custom:
        return custom
    if case.regions:
        result = []
        for region in case.regions:
            box = region.native
            y = (box.y0 + box.y1 - 1) / 2
            x1 = box.x0 + .22 * box.width
            x2 = box.x0 + .78 * box.width
            result.append({'id': region.key, 'from': [x1, y], 'to': [x2, y], 'axis': list(region.axis)})
        return result
    crop = case.sensor.bounds
    return [{'id': 'Centerline', 'from': [crop.width * .22, crop.height * .5], 'to': [crop.width * .78, crop.height * .5]}]


def _threshold(value, name):
    return None if value is None else number(value, name, -.99, 100.)


def read_gauges(case, config):
    descriptions = list_(config.get('gauges', _default_gauges(case)), 'Material extensometers', 1, 32)
    result = []
    for description in descriptions:
        raw = object_(description, 'Material extensometer')
        base = point(raw.get('from'), 'Material extensometer start')
        end = point(raw.get('to'), 'Material extensometer end')
        if not case.sensor.bounds.contains(*base) or not case.sensor.bounds.contains(*end):
            raise Error('Each gauge anchor must lie inside the native sensor.')
        physical = (np.array(end) - base) * case.sensor.pitch
        if np.linalg.norm(physical) < 1e-5:
            raise Error('A material extensometer needs two distinct original positions.')
        axis = np.array(point(raw.get('axis', physical.tolist()), 'Positive gauge direction'))
        if np.linalg.norm(axis) < 1e-5:
            raise Error('The positive gauge direction must be nonzero.')
        axis = axis / np.linalg.norm(axis)
        floor = _threshold(raw.get('minimum_strain'), 'Minimum observed gauge strain')
        ceiling = _threshold(raw.get('maximum_strain'), 'Maximum observed gauge strain')
        if floor is not None and ceiling is not None and floor > ceiling:
            raise Error('The gauge strain acceptance range is inverted.')
        result.append(Gauge(ident(raw.get('id'), 'Material extensometer name'), base, end, tuple(axis), floor, ceiling))
    unique([current.key for current in result], 'Virtual gauge keys')
    return result


def _measurement(gauge, joint, physical):
    line = physical[:, 1, :] - physical[:, 0, :]
    length = np.linalg.norm(line, axis=1)
    anchor_length = float(length[0])
    if not joint[0] or not np.isfinite(anchor_length) or anchor_length < 1e-7:
        empty = np.full(len(joint), np.nan)
        return empty, empty.copy(), empty.copy(), empty.copy(), empty.copy(), None
    e = length / anchor_length - 1
    valid_length = np.where((length > 1e-7) & (joint), length, np.nan)
    axial_mm = line @ gauge.axis
    transverse_axis = np.array([-gauge.axis[1], gauge.axis[0]])
    transverse_mm = line @ transverse_axis
    angle = np.degrees(np.arctan2(transverse_mm, axial_mm))
    rotation = (angle - angle[0] + 180) % 360 - 180
    return (valid_length, np.where(joint, e, np.nan), np.where(joint, np.log(valid_length / anchor_length), np.nan),
            np.where(joint, axial_mm, np.nan), np.where(joint, rotation, np.nan), anchor_length)


def _interval_change(times, e, continuously):
    previous = np.full(len(times), np.nan)
    selected = np.flatnonzero(continuously & np.isfinite(e) & np.r_[False, np.isfinite(e[:-1])])
    previous[selected] = (e[selected] - e[selected - 1]) * 1000 / (times[selected] - times[selected - 1])
    return previous


def limit_status(gauge, value, support_complete):
    if not np.isfinite(value):
        return 'unavailable'
    if ((gauge.minimum_strain is not None and value < gauge.minimum_strain) or
            (gauge.maximum_strain is not None and value > gauge.maximum_strain)):
        return 'observed limit exceeded'
    if not support_complete:
        return 'observed within limits; preceding span unverified'
    return 'observed within limits'


def gauge_report(case, settings):
    guides = read_gauges(case, settings)
    endpoints = list(dict.fromkeys(location for gauge in guides for location in (gauge.front, gauge.back)))
    endpoint_indices = {loc: i for i, loc in enumerate(endpoints)}
    sequence = follow(case, settings, anchors=endpoints)
    stored = sequence_arrays(sequence)
    all_readings = []
    dates = []
    for guide_idx, gauge in enumerate(guides):
        start, end = endpoint_indices[gauge.front], endpoint_indices[gauge.back]
        linked = sequence.directly_observed[:, start] & sequence.directly_observed[:, end]
        active = sequence.continuity[:, start] & sequence.continuity[:, end]
        areas = sequence.world_places[:, [start, end], :]
        results = _measurement(gauge, linked, areas)
        length, engineering, logarithmic, projection, rotation, native_length = results
        rates = _interval_change(sequence.native_ms, engineering, active)
        keys = ['length_mm', 'engineering_strain', 'logarithmic_strain', 'projected_span_mm', 'axial_rotation_deg']
        for key, values in zip(keys, results[:5], strict=True):
            stored[f'gauge_{guide_idx}_{key}'] = values
        stored[f'gauge_{guide_idx}_observed_strain_rate_per_s'] = rates
        stored[f'gauge_{guide_idx}_interval_support'] = active
        history = []
        for i, frame in enumerate(sequence.frame_list):
            current = {key: finite(values[i]) for key, values in zip(keys, results[:5], strict=True)}
            history.append({'frame': frame.key, 'time_ns': str(sequence.native_ns[i]), 'camera_elapsed_ms': finite(sequence.native_ms[i]),
                            **current, 'strain_rate_per_s': finite(rates[i]), 'both_material_ends_supported': bool(linked[i]),
                            'same_observed_previous_interval': bool(active[i]), 'original_status': limit_status(gauge, engineering[i], bool(active[i])),
                            'left_native_xy': vector(sequence.places[i, start]), 'right_native_xy': vector(sequence.places[i, end])})
        use = np.isfinite(engineering)
        dates += [row['camera_elapsed_ms'] for row in history if row['both_material_ends_supported']]
        all_readings.append({**gauge.public(), 'reference_gauge_length_mm': finite(native_length),
                             'measured_exposure_count': int(np.count_nonzero(use)), 'observed_adjacent_intervals': int(np.sum(active)),
                             'measured_strain_bounds': [None, None] if not use.any() else vector([engineering[use].min(), engineering[use].max()]),
                             'observed_limit_exposures': [row['frame'] for row in history if row['original_status'] == 'observed limit exceeded'],
                             'observed_history': history})
    return {'original_reference': sequence.origin.ref(), 'settings': sequence.settings, 'gauges': all_readings,
            'original_visit_count': sequence.frame_count, 'observed_time_extent_ms': None if not dates else [min(dates), max(dates)]}, stored
