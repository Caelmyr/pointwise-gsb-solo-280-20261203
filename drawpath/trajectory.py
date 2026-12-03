"""Keep material point identities and measured intervals through the original image sequence."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from math import sqrt

import numpy as np

from .contracts import Error, choice, finite, integer, number, point, vector
from .correlation import Correlator, MatchOptions, reference_points
from .geometry import declared_coordinate_transform


DIRECT = 'fixed reference'
ADJACENT = 'last supported frame'
TIME_MODES = (DIRECT, ADJACENT)


@dataclass
class Travel:
    origin: tuple
    original_id: str
    latest_position: tuple
    latest_good: str
    prior_clock_ns: int
    prior_previous_clock_ns: int | None = None
    prior_position: tuple | None = None
    missed: int = 0
    samples: int = 1

    def traced(self, mode):
        if mode == DIRECT:
            return self.original_id, self.origin
        return self.latest_good, self.latest_position

    def guess(self, current, max_prediction):
        if self.prior_position is None or self.prior_previous_clock_ns is None:
            return self.latest_position
        duration = self.prior_clock_ns - self.prior_previous_clock_ns
        stretch = min(2., max(0, (current.capture.clock_ns - self.prior_clock_ns) / duration))
        predict = np.subtract(self.latest_position, self.prior_position) * stretch
        length = np.linalg.norm(predict)
        return tuple(np.add(self.latest_position, predict * min(1., max_prediction / max(length, 1e-8))))

    def update(self, clock, new_key, coordinate):
        self.prior_previous_clock_ns = self.prior_clock_ns
        self.prior_position = self.latest_position
        self.latest_good = new_key
        self.latest_position = coordinate
        self.prior_clock_ns = clock
        self.missed = 0
        self.samples += 1


@dataclass
class Sequence:
    native_ms: np.ndarray
    native_ns: list
    frame_list: list
    anchors: np.ndarray
    places: np.ndarray
    world_places: np.ndarray
    directly_observed: np.ndarray
    continuity: np.ndarray
    observed_scores: np.ndarray
    point_details: list
    origin: object
    settings: dict

    @property
    def frame_count(self):
        return len(self.frame_list)

    @property
    def point_count(self):
        return len(self.anchors)

    def same_interval(self, selected):
        chosen = np.asarray(selected, dtype=int)
        return np.all(self.continuity[:, chosen], axis=1)


def _frames(case, config):
    anchor = case.frame(config.get('reference'))
    visits = case.intervals(config.get('frames'), anchor)
    if anchor.capture.role != 'trajectory' or any(frame.capture.role != 'trajectory' for frame in visits):
        raise Error('Independent pull or calibration frames cannot stand in for a material trajectory exposure.')
    if any(frame.capture.clock_ns <= anchor.capture.clock_ns for frame in visits):
        raise Error('All tracked exposures must come after the material reference exposure.')
    count = integer(config.get('frame_limit', 42), 'Maximum sequence visits', 1, 120)
    if len(visits) > count:
        raise Error('Choose a shorter set of recorded visits or raise the explicit frame allowance.')
    if not visits:
        raise Error('Select at least one independent frame after the material reference.')
    return anchor, visits


def _confidence_bounds(match):
    if match.covariance is None:
        return None
    noise = np.linalg.eigvalsh(match.covariance).clip(0)
    return finite(sqrt(noise[-1]))


def _row(frame, candidate, point_number, based, support_interval, did_return, state):
    record = candidate.public()
    return {**record, 'chronological_camera_frame': frame.key, 'time_ns': str(frame.capture.clock_ns),
            'elapsed_camera_ms': finite(frame.capture.relative_ms), 'material_point': point_number,
            'matching_original_frame': based, 'precise_previous_interval_supported': support_interval,
            'previous_frame_absence_then_reobserved': did_return, 'point_identity_fit_count': state.samples,
            'uncertainty_major_std_px': _confidence_bounds(candidate)}


def _start_rows(anchor, references):
    base_data = []
    for index, where in enumerate(references):
        raw, explanation = anchor.at(*np.rint(where).astype(int))
        base_data.append({'chronological_camera_frame': anchor.key, 'time_ns': str(anchor.capture.clock_ns),
                          'elapsed_camera_ms': finite(anchor.capture.relative_ms), 'material_point': index,
                          'matching_original_frame': anchor.key, 'precise_previous_interval_supported': False,
                          'previous_frame_absence_then_reobserved': False,
                          'point_identity_fit_count': 1 if raw is not None else 0,
                          'target_xy': vector(where) if raw is not None else None,
                          'reference_xy': vector(where), 'status': 'reference' if raw is not None else explanation,
                          'original_volt_code': raw})
    return base_data


def follow(case, config, anchors=None):
    origin, rest = _frames(case, config)
    method = choice(config.get('reference_mode', DIRECT), 'Tracking original policy', TIME_MODES)
    controls = MatchOptions.read(config)
    if anchors is None:
        anchors = reference_points(config, case.sensor, controls.radius)
    if (len(rest) + 1) * len(anchors) > 13_000:
        raise Error('The selected material subset and visit dimensions exceed this run’s 13,000 correspondence limit.', 413)
    if any(not case.sensor.bounds.contains(*anchor) for anchor in anchors):
        raise Error('A material reference anchor is outside the recorded full sensor.')
    times = [origin.capture.clock_ns] + [frame.capture.clock_ns for frame in rest]
    relative = np.array([(value - origin.capture.clock_ns) / 1e6 for value in times], dtype=float)
    baseline = _start_rows(origin, anchors)
    valid_home = np.array([value['status'] == 'reference' for value in baseline], dtype=bool)
    gap_max = number(config.get('continuity_gap_ms', 32.), 'Maximum measured camera interval (ms)', .00001, 1e8)
    link_miss = integer(config.get('maximum_reobservation_missed_frames', 2), 'Maximum camera frames to skip during reobservation', 0, 30)
    predict_limit = number(config.get('motion_prediction_limit_px', min(9, controls.search * .65)), 'Maximum predicted motion correction (pixels)', 0, 60)
    frame_ids = [origin.key, *[entry.key for entry in rest]]
    states = [Travel(tuple(where), origin.key, tuple(where), origin.key, times[0]) for where in anchors]
    records = [baseline]
    positions = np.full((len(frame_ids), len(anchors), 2), np.nan)
    statuses = np.zeros(positions.shape[:2], dtype=bool)
    connecting = np.zeros(statuses.shape, dtype=bool)
    confidence = np.full(statuses.shape, np.nan)
    positions[0, valid_home] = np.array(anchors)[valid_home]
    statuses[0], confidence[0, valid_home] = valid_home, 1
    for frm_index, frame in enumerate(rest, 1):
        lookup = {}
        rows = []
        for k, current in enumerate(states):
            if not valid_home[k]:
                rows.append({'chronological_camera_frame': frame.key, 'material_point': k, 'status': 'missing reference origin'})
                continue
            base, point_ = current.traced(method)
            if current.missed > link_miss and method == ADJACENT:
                base, point_ = origin.key, current.origin
            if base not in lookup:
                lookup[base] = Correlator(case.frame(base), frame, case.sensor, controls)
            projected = current.guess(frame, predict_limit)
            candidate = lookup[base].measure(point_, projected)
            interval_is_supported = (candidate.valid and current.latest_good == frame_ids[frm_index - 1] and
                                     (times[frm_index] - times[frm_index - 1]) <= gap_max * 1e6)
            rediscovered = candidate.valid and current.missed > 0
            rows.append(_row(frame, candidate, k, base, interval_is_supported, rediscovered, current))
            if candidate.valid:
                current.update(times[frm_index], frame.key, candidate.destination)
                positions[frm_index, k] = candidate.destination
                statuses[frm_index, k] = True
                connecting[frm_index, k] = interval_is_supported
                confidence[frm_index, k] = candidate.score
            else:
                current.missed += 1
        records.append(rows)
    linear, offset = declared_coordinate_transform(case.sensor, config)
    physical = positions @ linear.T + offset
    return Sequence(relative, times, [origin, *rest], np.array(anchors), positions, physical,
                    statuses, connecting, confidence, records, origin,
                    {**controls.public(), 'maximum_native_gap_ms': gap_max, 'tracking_mode': method,
                     'maximum_reobservation_missed_frames': link_miss})


def intervals(sequence, point_number):
    index = integer(point_number, 'Tracked material point number', 0, sequence.point_count - 1)
    joined = sequence.continuity[:, index]
    groups = []
    head = None
    for i, measured in enumerate(sequence.directly_observed[:, index]):
        if not measured or (head is not None and not joined[i]):
            if head is not None:
                groups.append((head, i - 1))
                head = None
        if measured and head is None:
            head = i
    if head is not None:
        groups.append((head, sequence.frame_count - 1))
    spans = []
    for first, last in groups:
        subset = sequence.world_places[first:last + 1, index]
        travel = np.linalg.norm(np.diff(subset, axis=0), axis=1).sum()
        spans.append({'first_original_frame': sequence.frame_list[first].key, 'last_original_frame': sequence.frame_list[last].key,
                      'first_absolute_clock_ns': str(sequence.native_ns[first]), 'end_absolute_clock_ns': str(sequence.native_ns[last]),
                      'measured_elapsed_ms': finite(sequence.native_ms[last] - sequence.native_ms[first]),
                      'actually_observed_sites': last - first + 1, 'path_distance_mm': finite(travel)})
    return spans


def sequence_arrays(sequence):
    return {'original_time_from_reference_ms': sequence.native_ms, 'reference_subset_xy': sequence.anchors,
            'observed_sensor_positions_xy': sequence.places,
            'observed_material_positions_mm': sequence.world_places,
            'direct_original_support': sequence.directly_observed, 'qualified_previous_interval': sequence.continuity,
            'point_match_confidence': sequence.observed_scores}


def trajectory_report(case, config):
    sequence = follow(case, config)
    point_records = []
    for idx, initial in enumerate(sequence.anchors):
        spans = intervals(sequence, idx)
        valid = sequence.directly_observed[:, idx]
        positions = sequence.world_places[valid, idx]
        origin_origin = np.linalg.norm(positions - positions[0], axis=-1) if len(positions) else np.empty(0)
        point_records.append({'material_point': idx, 'original_reference_xy': vector(initial),
                              'visible_original_observations': int(np.count_nonzero(valid)),
                              'continuous_evidence_spans': spans, 'measured_path_length_only_mm': finite(sum(s['path_distance_mm'] for s in spans)),
                              'maximum_displacement_from_first_observed_mm': None if not len(positions) else finite(origin_origin.max())})
    reasons = Counter(item['status'] for frame in sequence.point_details for item in frame)
    observations = []
    attached = {}
    for frame, rows in zip(sequence.frame_list, sequence.point_details, strict=True):
        record = {'frame': frame.ref(), 'original_observed_points': sum(row.get('status') in ('measured', 'reference') for row in rows),
                  'verified_preceding_intervals': sum(row.get('precise_previous_interval_supported', False) for row in rows)}
        observations.append(record)
        attached[frame.key] = rows
    reported = {'reference': sequence.origin.ref(), 'policy': sequence.settings, 'status_counts': dict(reasons),
                'actual_exposure_order': observations, 'material_point_paths': point_records,
                'coordinate_witnesses_by_frame': attached}
    return reported, sequence_arrays(sequence)
