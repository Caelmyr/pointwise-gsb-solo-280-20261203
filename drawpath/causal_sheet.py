"""Causal one-camera value-machine (值机单) workflow.

Three operations share the same original-clock discipline from the work card
(``data/causal-camera-inputs/工卡.md``):

* ``cuesheet``  - fit the same machine's camera readout envelope (trial 15 held
  out), detect the independent junction edges at the 19000 ADU report level,
  encode the G1/G2/G3 in-situ actions from the real calibration offsets, and
  replay the two candidate programs chronologically.  Already issued commands
  are never rewritten by later edges and the single camera never receives a new
  command inside the conservative readout guard.
* ``sheetaudit`` - reopen an actual return (M) bag and check each exposure's
  real start clock, recorded command clock, cue edge, original crop rows and
  separate mask against the signed sheet; measure the in-situ axial engineering
  stretch from the identical front reference and the return exposure.  Target
  windows that were never legally captured stay pending.
* ``oblique``   - for an O oblique-clamp return, localize the two real clamp
  mouths, read the actual feed direction, fit the r0->r1 local affine from the
  four G2 prints (three non-collinear matches minimum) and convert the jaw
  unit vector through that transform into oblique microstrain with a
  conservative marker-error interval.  The old longitudinal instrument read
  cannot sign the oblique direction.

All clock values that cross the JSON receipt are decimal strings (nanosecond
integers stay exact); pixel coordinates are native sensor coordinates with rows
increasing down.
"""

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from .contracts import (Error, boolean, finite, ident, integer, list_, number, object_,
                        point, vector)
from .correlation import Correlator, MatchOptions
from .instruments import table
from .readout import fit_camera, read_native
from .pull_image import inspect_optical_pull

CUE_THRESHOLD_ADU = 19000
SAMPLE_ROWS = 31
CLOCK_VERIFY_LIMIT_MS = 0.15
HOLDOUT_LIMIT_MS = 0.060
EXTRA_GUARD_MS = 0.03
MEASUREMENT_LINE_STRAIN = 0.103
OBLIQUE_LIMIT_MICRO = 13350
MARKER_ERROR_PX = 0.04

# Material in-situ encoding from the work card: center sensor row and the
# independent-cue -> target-exposure conversion for each station.
STATION_DEFAULTS = [
    {'id': 'G1', 'center_row': 29, 'exposure_offset_ms': 4.07, 'marker_columns': [50, 210]},
    {'id': 'G2', 'center_row': 83, 'exposure_offset_ms': 2.07, 'marker_columns': [50, 210]},
    {'id': 'G3', 'center_row': 139, 'exposure_offset_ms': 11.07, 'marker_columns': [50, 210]},
]
COMMIT_FIRST = 'commit_first'
CAMERA_RESERVE = 'camera_reserve'
POLICY_LABELS = {
    COMMIT_FIRST: 'Early issue / first-cue priority (提前下发)',
    CAMERA_RESERVE: 'Camera reserve / protect the tight next station (留出相机)',
}


# --------------------------------------------------------------------------- helpers

def _ns(value):
    return str(int(value))


def _stations(config, sensor_width, sensor_height):
    """Validate the station encoding and build the fixed 31-row sample windows.

    The card centers (29/83/139) are exact for the 260x168 causal bench sensor.
    On a different sensor the built-in encoding adapts the same three relative
    stations so the 31-row window stays inside; explicit settings are always
    validated strictly against the current sensor.
    """
    raw = config.get('stations')
    if raw is None:
        specs = [dict(row) for row in STATION_DEFAULTS]
        half = (SAMPLE_ROWS - 1) // 2
        for spec in specs:
            center = spec['center_row']
            if center - half < 0 or center + half + 1 > sensor_height:
                fraction = center / 168.0
                adapted = int(round(fraction * sensor_height))
                spec['center_row'] = max(half, min(sensor_height - half - 1, adapted))
            if spec['marker_columns'][1] > sensor_width:
                spec['marker_columns'] = [max(0, sensor_width // 5), min(sensor_width, sensor_width * 4 // 5)]
    else:
        specs = []
        for body in list_(raw, 'Value-machine stations', 1, 12):
            item = object_(body, 'Station encoding')
            sid = ident(item.get('id'), 'Station identity')
            center = integer(item.get('center_row'), f'{sid} material center row', 0, sensor_height - 1)
            offset = number(item.get('exposure_offset_ms'), f'{sid} edge-to-exposure ms', 0, 10000)
            cols = item.get('marker_columns', [50, 210])
            col_pair = list_(cols, f'{sid} marker columns', 2)
            c0 = integer(col_pair[0], f'{sid} marker column start', 0, sensor_width - 1)
            c1 = integer(col_pair[1], f'{sid} marker column end', c0 + 1, sensor_width)
            specs.append({'id': sid, 'center_row': center, 'exposure_offset_ms': offset,
                          'marker_columns': [c0, c1]})
    seen = set()
    result = []
    half = (SAMPLE_ROWS - 1) // 2
    for spec in specs:
        sid = spec['id']
        if sid in seen:
            raise Error(f'Duplicate value-machine station {sid}.')
        seen.add(sid)
        center = spec['center_row']
        y0, y1 = center - half, center + half + 1
        if y0 < 0 or y1 > sensor_height:
            raise Error(f'{sid} 31-row sample window rows [{y0},{y1}) leaves the {sensor_height}-row sensor.')
        result.append({**spec, 'sample_rows': SAMPLE_ROWS, 'roi': [0, y0, sensor_width, y1]})
    return result


def _cue_series(case, stations, threshold):
    raw = case.asset('cues')
    if raw is None:
        return None
    expected = ['time_ns', *[f"{s['id']}_adu" for s in stations]]
    lines = table(raw, expected, maximum=2400)
    times, series = [], {s['id']: [] for s in stations}
    for line in lines:
        times.append(int(line['time_ns']))
        for station in stations:
            value = line[f"{station['id']}_adu"]
            series[station['id']].append(int(value))
    return {'times_ns': np.array(times, dtype=np.int64), 'adu': {k: np.array(v, dtype=np.int64) for k, v in series.items()},
            'threshold': threshold}


def _edge_for(series, sid, threshold):
    values = series['adu'][sid]
    times = series['times_ns']
    rising = [i for i, value in enumerate(values) if value >= threshold and (i == 0 or values[i - 1] < threshold)]
    if not rising:
        return None
    first = rising[0]
    return {'station': sid, 'edge_ns': int(times[first]), 'edge_index': int(first),
            'report_adu': int(values[first]), 'previous_adu': int(values[first - 1]) if first > 0 else None,
            'rising_edges_observed': len(rising), 'retriggered_after_first': len(rising) - 1}


def _latency_ns(case):
    shots = read_native(case)
    latencies = [shot.exposure - shot.command for shot in shots]
    return int(np.median(np.array(latencies, dtype=np.int64))), {
        'minimum_ns': int(min(latencies)), 'maximum_ns': int(max(latencies)),
        'trials': len(shots)}


def _guard_ns(timing, rows):
    return int(round(timing.guarded(rows) * 1e6))


# --------------------------------------------------------------------------- sheet build

def _build_actions(stations, edges, latency_ns, timing):
    actions = {}
    for spec in stations:
        sid = spec['id']
        edge = edges[sid]
        if edge is None:
            actions[sid] = None
            continue
        edge_ns = edge['edge_ns']
        target_ns = edge_ns + int(round(spec['exposure_offset_ms'] * 1_000_000))
        command_ns = target_ns - latency_ns
        guard_ms = timing.guarded(spec['sample_rows'])
        direct_ms = timing.direct(spec['sample_rows'])
        actions[sid] = {
            'station': sid, 'center_row': spec['center_row'], 'sample_rows': spec['sample_rows'],
            'roi': list(spec['roi']),
            'marker_columns': list(spec['marker_columns']),
            'edge_clock_ns': _ns(edge_ns), 'edge_index': edge['edge_index'],
            'report_adu': edge['report_adu'], 'previous_adu': edge['previous_adu'],
            'rising_edges_observed': edge['rising_edges_observed'],
            'edge_to_exposure_offset_ms': spec['exposure_offset_ms'],
            'trigger_latency_ns': _ns(latency_ns),
            'target_exposure_ns': _ns(target_ns), 'command_ns': _ns(command_ns),
            'direct_readout_wait_ms': finite(direct_ms),
            'conservative_guard_wait_ms': finite(guard_ms),
            'conservative_guard_ns': _ns(_guard_ns(timing, spec['sample_rows'])),
        }
    return actions


def _conflicts(actions, order):
    rows = []
    ordered = [actions[sid] for sid in order if actions.get(sid) is not None]
    for earlier, later in zip(ordered, ordered[1:]):
        gap = int(later['command_ns']) - int(earlier['command_ns'])
        required = int(earlier['conservative_guard_ns'])
        rows.append({'between': [earlier['station'], later['station']],
                     'command_gap_ms': finite(gap / 1e6),
                     'previous_station_rows': earlier['sample_rows'],
                     'conservative_wait_ms': earlier['conservative_guard_wait_ms'],
                     'hard_conflict': bool(gap < required),
                     'slack_ms': finite((gap - required) / 1e6)})
    return rows


def _replay(policy, actions, edge_order, capture_stations, timing):
    """Chronological causal replay of one pre-registered program.

    Edge events are revealed in ``edge_order``; a command may only be emitted at
    its calibrated slot and never before the previous *issued* command plus the
    conservative row guard.  Blocked slots are recorded, never silently moved,
    and issued commands are immutable.
    """
    events = []
    decisions = []
    issued = []
    blocked = []
    blank = []
    last_command = None
    last_guard_ns = 0

    for sid in edge_order:
        action = actions.get(sid)
        edge_ns = int(action['edge_clock_ns']) if action else None
        events.append({'t_ns': _ns(edge_ns) if edge_ns is not None else None,
                       'kind': 'cue_edge_reported', 'station': sid,
                       'adu_at_report': action['report_adu'] if action else None,
                       'threshold_adu': CUE_THRESHOLD_ADU,
                       'note': 'First ADU >= threshold is the station report; later repeats do not retrigger.'})
        if action is None:
            decisions.append({'station': sid, 'decision': 'no_edge_never_arrived', 'detail': 'Station did not report in the archived segment.'})
            continue
        if sid not in capture_stations:
            blank.append(sid)
            decisions.append({'station': sid, 'decision': 'sheet_slot_left_blank',
                              'detail': f'{policy} program does not command {sid}; the slot waits empty by design.'})
            events.append({'t_ns': action['command_ns'], 'kind': 'command_skipped_blank_slot', 'station': sid,
                           'note': 'No command issued for this deliberately empty sheet slot.'})
            continue
        command_ns = int(action['command_ns'])
        guard_ns = int(action['conservative_guard_ns'])
        if last_command is not None and command_ns < last_command + last_guard_ns:
            gap_ms = (command_ns - last_command) / 1e6
            required_ms = last_guard_ns / 1e6
            late_earliest = last_command + last_guard_ns
            late_exposure = late_earliest + int(action['trigger_latency_ns'])
            target = int(action['target_exposure_ns'])
            late_error_ms = (late_exposure - target) / 1e6
            blocked.append({'station': sid, 'command_ns': action['command_ns'],
                            'target_exposure_ns': action['target_exposure_ns'],
                            'reason': 'camera still inside the conservative readout guard of the previous issued command',
                            'command_gap_ms': finite(gap_ms), 'required_wait_ms': finite(required_ms),
                            'earliest_legal_command_ns': _ns(late_earliest),
                            'earliest_legal_exposure_ns': _ns(late_exposure),
                            'queued_late_clock_error_ms': finite(late_error_ms),
                            'clock_limit_ms': CLOCK_VERIFY_LIMIT_MS,
                            'certifiable': False})
            decisions.append({'station': sid, 'decision': 'blocked_camera_busy',
                              'detail': f'ideal command gap {gap_ms:.3f} ms < guard {required_ms:.3f} ms; '
                                       f'a queued exposure would be {late_error_ms:+.3f} ms from the calibrated target '
                                       f'(limit {CLOCK_VERIFY_LIMIT_MS}); no legal certified exposure.'})
            events.append({'t_ns': action['command_ns'], 'kind': 'command_blocked', 'station': sid,
                           'note': 'Camera not ready; prior issued command cannot be rewritten.'})
            events.append({'t_ns': action['target_exposure_ns'], 'kind': 'target_window_missed', 'station': sid,
                            'note': 'Target exposure time passes without a legal command.'})
            continue
        busy_until = command_ns + guard_ns
        issued.append(sid)
        last_command = command_ns
        last_guard_ns = guard_ns
        decisions.append({'station': sid, 'decision': 'command_issued_and_schedulable',
                           'detail': f'command {action["command_ns"]} ns; target exposure {action["target_exposure_ns"]} ns; '
                                     f'camera guarded until {_ns(busy_until)} ns.'})
        events.append({'t_ns': action['command_ns'], 'kind': 'command_issued', 'station': sid,
                       'command_ns': action['command_ns'], 'target_exposure_ns': action['target_exposure_ns'],
                       'roi': action['roi'], 'camera_guarded_until_ns': _ns(busy_until)})
        events.append({'t_ns': action['target_exposure_ns'], 'kind': 'target_exposure_due', 'station': sid,
                       'roi': action['roi'], 'clock_check_limit_ms': CLOCK_VERIFY_LIMIT_MS})

    events.sort(key=lambda event: int(event['t_ns']) if event.get('t_ns') else 0)
    first_edge = min((int(a['edge_clock_ns']) for a in actions.values() if a), default=None)
    for event in events:
        if event.get('t_ns') and first_edge is not None:
            event['relative_ms_from_first_edge'] = finite((int(event['t_ns']) - first_edge) / 1e6)
    return {'policy': policy, 'policy_label': POLICY_LABELS[policy],
            'capture_stations': list(capture_stations), 'issued_stations': issued,
            'blank_stations': blank, 'blocked_stations': [row['station'] for row in blocked],
            'blocked': blocked, 'decisions': decisions, 'timeline': events,
            'certified_plan_stations': issued}


def build_cuesheet(case, config):
    threshold = number(config.get('cue_threshold_adu', CUE_THRESHOLD_ADU), 'Cue report ADU threshold', 1, 65535)
    stations = _stations(config, case.sensor.width, case.sensor.height)
    timing = fit_camera(case, config)
    latency_ns, latency_info = _latency_ns(case)
    cue = _cue_series(case, stations, threshold)
    if cue is None:
        report = {'status': 'no_independent_cue_file',
                  'message': 'This study has no independent-cue instrument file; the value-machine sheet needs the original junction CSV from a P0 bench bag.',
                  'calibration': timing.public(), 'latency': latency_info, 'stations': [s['id'] for s in stations]}
        return report, {'cuesheet_station_order': np.array([s['id'] for s in stations], dtype=object)}

    edges = {spec['id']: _edge_for(cue, spec['id'], threshold) for spec in stations}
    missing_edges = [sid for sid, edge in edges.items() if edge is None]
    edge_order = [sid for sid in (s['id'] for s in stations) if edges[sid] is not None]
    # Actual chronological arrival order (the card: junctions arrive in their own clocks).
    edge_order = sorted(edge_order, key=lambda sid: edges[sid]['edge_ns'])
    actions = _build_actions(stations, edges, latency_ns, timing)

    order = [sid for sid in edge_order if actions.get(sid)]
    conflicts = _conflicts(actions, order)
    hard_conflicts = [row for row in conflicts if row['hard_conflict']]

    reserve_default = list(config.get('reserve_capture_stations', ['G2', 'G3']))
    reserve_stations = [sid for sid in reserve_default if sid in actions and actions[sid] is not None]
    replay_first = _replay(COMMIT_FIRST, actions, edge_order, order, timing)
    replay_reserve = _replay(CAMERA_RESERVE, actions, edge_order, reserve_stations, timing)

    blocked_by_first = set(replay_first['blocked_stations'])
    conflict_text = '; '.join(
        f"{c['between'][0]}->{c['between'][1]} gap {c['command_gap_ms']:.3f} ms "
        f"< guard {c['conservative_wait_ms']:.3f} ms" for c in hard_conflicts)
    if hard_conflicts or blocked_by_first:
        recommended = CAMERA_RESERVE
        reason = ('The same camera cannot certify both sides of the tight pair: the early program issues the '
                  'earlier station and its 31-row conservative guard blocks the next calibrated command '
                  f"({conflict_text}). A late queue misses the 0.15 ms clock limit by milliseconds. The reserve "
                  'program leaves the earlier slot explicitly blank and certifies the tight next station (the '
                  'documented missed-spike station and the G2 oblique-clamp position) together with the far later station.')
    else:
        recommended = COMMIT_FIRST
        reason = ('No command pair violates the conservative readout guard on this actual cue segment, so the '
                  'early-issue program certifies every reported station at its calibrated target time; reserving '
                  'camera would only discard an already schedulable earlier capture.')
    chosen = config.get('selected_policy', 'recommended')
    if chosen in ('recommended', None, ''):
        chosen = recommended
    if chosen not in (COMMIT_FIRST, CAMERA_RESERVE):
        raise Error('selected_policy must be commit_first, camera_reserve or recommended.')
    chosen_replay = replay_reserve if chosen == CAMERA_RESERVE else replay_first
    chosen_capture = chosen_replay['capture_stations']

    held_rows = []
    for shot in timing.held_out:
        estimate = timing.direct(shot.row_count)
        residual = shot.dead_ms - estimate
        held_rows.append({'trial': shot.number, 'row_count': shot.row_count,
                          'observed_busy_ms': finite(shot.dead_ms), 'fit_prediction_ms': finite(estimate),
                          'residual_ms': finite(residual), 'holdout_limit_ms': timing.manual_check,
                          'holdout_pass': bool(abs(residual) <= timing.manual_check)})
    fit_rows = [{'trial': shot.number, 'row_count': shot.row_count, 'residual_ms': finite(r)}
                for shot, r in zip(timing.in_fit, timing.residuals, strict=True)]

    signed_stations = []
    for spec in stations:
        sid = spec['id']
        action = actions[sid]
        if action is None:
            continue
        role = 'capture' if sid in chosen_capture else 'blank'
        signed_stations.append({
            'id': sid, 'role': role, 'center_row': spec['center_row'], 'sample_rows': spec['sample_rows'],
            'roi': action['roi'], 'marker_columns': spec['marker_columns'],
            'edge_clock_ns': action['edge_clock_ns'], 'report_adu': action['report_adu'],
            'edge_to_exposure_offset_ms': spec['exposure_offset_ms'],
            'target_exposure_ns': action['target_exposure_ns'], 'command_ns': action['command_ns'],
            'trigger_latency_ns': action['trigger_latency_ns'],
            'conservative_guard_wait_ms': action['conservative_guard_wait_ms'],
            'clock_verify_limit_ms': CLOCK_VERIFY_LIMIT_MS})

    signed_sheet = {
        'schema': 'drawpath-cuesheet/1',
        'specimen': case.specimen, 'source_case_id': case.key, 'source_label': case.label,
        'source_archive_sha256': case.version,
        'clock_origin_ns': _ns(case.start), 'clock_convention': 'Each bag uses its own start_clock_ns axis zero; never mix bag zeros.',
        'cue_threshold_adu': threshold, 'clock_verify_limit_ms': CLOCK_VERIFY_LIMIT_MS,
        'selected_policy': chosen, 'policy_label': POLICY_LABELS[chosen],
        'recommended_policy': recommended,
        'calibration': {'fixed_time_ms': timing.base_ms, 'additional_time_per_row_ms': timing.slope_ms,
                        'max_positive_fit_residual_ms': timing.fit_top_ms,
                        'operator_guard_ms': timing.guard_ms,
                        'guarded_wait_for_31_rows_ms': timing.guarded(SAMPLE_ROWS),
                        'trigger_latency_ns': _ns(latency_ns), 'latency_measurements': latency_info,
                        'held_out_trial_15': held_rows[-1] if held_rows else None,
                        'holdout_limit_ms': timing.manual_check},
        'stations': signed_stations,
        'issued_plan': [{'station': row['id'], 'command_ns': row['command_ns'],
                         'target_exposure_ns': row['target_exposure_ns'], 'roi': row['roi']}
                        for row in signed_stations if row['role'] == 'capture'],
        'candidate_programs': {
            COMMIT_FIRST: {'label': POLICY_LABELS[COMMIT_FIRST],
                           'issued_stations': replay_first['issued_stations'],
                           'blank_stations': replay_first['blank_stations'],
                           'blocked_stations': replay_first['blocked_stations'],
                           'actions': [_public_action(actions[sid]) for sid in replay_first['issued_stations']],
                           'blocked_detail': replay_first['blocked']},
            CAMERA_RESERVE: {'label': POLICY_LABELS[CAMERA_RESERVE],
                             'issued_stations': replay_reserve['issued_stations'],
                             'blank_stations': replay_reserve['blank_stations'],
                             'blocked_stations': replay_reserve['blocked_stations'],
                             'actions': [_public_action(actions[sid]) for sid in replay_reserve['issued_stations']],
                             'blocked_detail': replay_reserve['blocked']}},
        'immutability': 'Commands once issued are fixed; later cue edges never rewrite them; a command is never emitted while the camera is inside the prior guarded readout.',
        'pending_rule': 'A target window without a legally certified exposure stays pending; other runs, out-of-period photos or another bag cannot fill it.'}

    comparison = []
    for key, replay, saves, loses in (
            (COMMIT_FIRST, replay_first,
             [f"{sid} 标定时刻原照" for sid in replay_first['issued_stations']],
             [f"{sid} 目标时窗被相机占用冲突，无合法曝光（尖峰留待证）" for sid in replay_first['blocked_stations']]
             + [f"{sid} 未报到" for sid in replay_first['blank_stations']]),
            (CAMERA_RESERVE, replay_reserve,
             [f"{sid} 标定时刻原照" for sid in replay_reserve['issued_stations']],
             [f"{sid} 按策略留空（不发令）" for sid in replay_reserve['blank_stations']]
             + [f"{sid} 冲突阻塞" for sid in replay_reserve['blocked_stations']])):
        comparison.append({'policy': key, 'policy_label': POLICY_LABELS[key],
                           'preserves': saves, 'sacrifices_or_pending': loses,
                           'issued_stations': replay['issued_stations'],
                           'blocked_stations': replay['blocked_stations'],
                           'blank_stations': replay['blank_stations']})

    report = {
        'status': 'sheet ready for trial run',
        'sheet_kind': 'causal_value_machine',
        'case_label': case.label, 'specimen': case.specimen, 'clock_origin_ns': _ns(case.start),
        'calibration': timing.public(), 'calibration_fit_rows': fit_rows,
        'held_out_checks': held_rows, 'latency': latency_info,
        'cue_threshold_adu': threshold,
        'cue_edges': [_edge_public(edges[sid]) for sid in edge_order],
        'station_encoding': [{'id': s['id'], 'center_row': s['center_row'], 'sample_rows': s['sample_rows'],
                              'roi': s['roi'], 'marker_columns': s['marker_columns'],
                              'edge_to_exposure_offset_ms': s['exposure_offset_ms']} for s in stations],
        'ideal_sheet': [_public_action(actions[sid]) for sid in order],
        'command_conflicts': conflicts, 'hard_conflict_count': len(hard_conflicts),
        'replays': {COMMIT_FIRST: replay_first, CAMERA_RESERVE: replay_reserve},
        'policy_comparison': comparison,
        'recommended_policy': recommended, 'recommendation_reason': reason,
        'selected_policy': chosen,
        'signed_sheet': signed_sheet,
        'decision': ('Save the camera-reserve sheet: protect the tight G2 station.' if chosen == CAMERA_RESERVE
                     else 'Save the early-issue sheet: every reported station is schedulable.'),
    }
    arrays = {
        'cue_edge_clock_ns': np.array([edges[sid]['edge_ns'] for sid in edge_order], dtype=np.int64),
        'cue_edge_adu': np.array([edges[sid]['report_adu'] for sid in edge_order], dtype=np.int64),
        'fit_height_rows': np.array([shot.row_count for shot in timing.in_fit], dtype=np.int64),
        'fit_busy_ms': np.array([shot.dead_ms for shot in timing.in_fit], dtype=np.float64),
        'fit_residual_ms': timing.residuals.astype(np.float64),
        'ideal_command_ns': np.array([int(actions[sid]['command_ns']) for sid in order], dtype=np.int64),
        'ideal_exposure_ns': np.array([int(actions[sid]['target_exposure_ns']) for sid in order], dtype=np.int64),
    }
    return report, arrays


def _public_action(action):
    return {k: v for k, v in action.items()}


def _edge_public(edge):
    return {'station': edge['station'], 'edge_clock_ns': _ns(edge['edge_ns']),
            'edge_index': edge['edge_index'], 'report_adu': edge['report_adu'],
            'previous_adu': edge['previous_adu'],
            'rising_edges_observed': edge['rising_edges_observed'],
            'retriggered_after_first': edge['retriggered_after_first']}


# --------------------------------------------------------------------------- return audit

def _dic_axial_strain(reference, target, sensor, center_row, config):
    options = MatchOptions.read({
        'subset_radius_px': integer(config.get('dic_radius_px', 7), 'DIC subset radius', 3, 24),
        'search_radius_px': integer(config.get('dic_search_radius_px', 26), 'DIC search radius', 1, 48),
        'minimum_score': number(config.get('dic_minimum_score', 0.60), 'DIC minimum score', 0.1, 0.9999),
        'minimum_overlap': number(config.get('dic_minimum_overlap', 0.90), 'DIC minimum overlap', .55, 1),
        'minimum_texture': number(config.get('dic_minimum_texture', 0.004), 'DIC minimum texture', .00001, .5),
        'reverse_check_px': number(config.get('dic_reverse_check_px', 0), 'DIC reverse tolerance', 0, 12),
    })
    col_start = integer(config.get('dic_column_start', 56), 'DIC column start', 0, 1599)
    col_end = integer(config.get('dic_column_end', 206), 'DIC column end', col_start + 2, 1600)
    col_step = integer(config.get('dic_column_step', 10), 'DIC column step', 2, 200)
    offsets = list_(config.get('dic_row_offsets', [-4, -2, 0, 2, 4]), 'DIC row offsets', 1, 11)
    points = [(float(x), float(center_row + dy)) for dy in offsets
              for x in range(col_start, col_end, col_step)]
    correlator = Correlator(reference, target, sensor, options)
    matches = [correlator.measure(point) for point in points]
    rows = []
    for match in matches:
        if match.valid:
            ax, ay = match.anchor
            tx, ty = match.destination
            rows.append({'anchor_xy': [float(ax), float(ay)], 'target_xy': [float(tx), float(ty)],
                         'displacement_xy': [float(tx - ax), float(ty - ay)],
                         'score': finite(match.score), 'status': match.code})
    strain = None
    slope_se = None
    if len(rows) >= 6:
        arr = np.array([[r['anchor_xy'][0], r['displacement_xy'][0]] for r in rows])
        coeff, residuals, rank, _ = np.linalg.lstsq(
            np.column_stack([arr[:, 0], np.ones(len(arr))]), arr[:, 1], rcond=None)
        slope = float(coeff[0])
        fitted = arr[:, 0] * coeff[0] + coeff[1]
        resid = arr[:, 1] - fitted
        dof = max(1, len(arr) - 2)
        s2 = float(np.sum(resid ** 2) / dof)
        sxx = float(np.sum((arr[:, 0] - arr[:, 0].mean()) ** 2))
        slope_se = float(np.sqrt(s2 / max(sxx, 1e-9)))
        strain = slope
    scores = [r['score'] for r in rows if r['score'] is not None]
    return {'requested_points': len(points), 'measured_points': len(rows), 'matches': rows,
            'axial_engineering_strain': finite(strain, 6) if strain is not None else None,
            'strain_slope_standard_error': finite(slope_se, 6) if slope_se is not None else None,
            'median_correlation': finite(float(np.median(scores)), 4) if scores else None,
            'track_columns': [col_start, col_end, col_step], 'row_offsets': list(offsets)}


def _sensor_of(frame):
    # Frame itself does not carry the sensor; the Bench is passed by the caller in practice.
    raise RuntimeError('sensor must be supplied')


def audit_sheet(case, config):
    sheet_body = config.get('signed_sheet')
    if not isinstance(sheet_body, dict):
        return {'status': 'signed_sheet_required',
                'message': 'Attach the signed drawpath-cuesheet/1 sheet (open the saved 值机单 finding and attach it, or pass signed_sheet in settings).'}, \
               {'dic_anchor_xy': np.zeros((0, 2)), 'dic_displacement_xy': np.zeros((0, 2)),
                'dic_correlation_score': np.zeros(0), 'station_axial_engineering_strain': np.zeros(0)}
    sheet = object_(sheet_body, 'Signed value-machine sheet embedded in the review settings')
    if sheet.get('schema') != 'drawpath-cuesheet/1':
        raise Error('The review needs the signed drawpath-cuesheet/1 sheet (attach it from the saved commitment).')
    stations = list_(sheet.get('stations'), 'Signed sheet stations', 1, 12)
    limit_ms = number(sheet.get('clock_verify_limit_ms', CLOCK_VERIFY_LIMIT_MS), 'Clock verification limit ms', 0.001, 100)
    line = number(config.get('measurement_line_strain', MEASUREMENT_LINE_STRAIN), 'Retained measurement strain line', 0, 10)
    min_support = number(config.get('minimum_material_window_support', 0.90), 'Minimum material-window mask support', .1, 1)

    identity = {'signed_specimen': sheet.get('specimen'), 'current_specimen': case.specimen,
                'signed_source_case_id': sheet.get('source_case_id'), 'current_case_id': case.key,
                'specimen_matches': sheet.get('specimen') == case.specimen,
                'archive_sha_matches_commitment_source': sheet.get('source_archive_sha256') == case.version}

    raw_frames = {item['id']: item for item in case.dictionary.get('frames', [])}
    station_frames = [frame for frame in case.timeline if not frame.capture.reference]
    reference = case.reference

    def center_of(frame):
        roi = frame.roi
        return (roi.y0 + roi.y1 - 1) / 2.0

    audits = []
    used_frame_ids = set()
    for station in stations:
        sid = ident(station['id'], 'Signed station')
        planned_roi = list_(station.get('roi'), f'{sid} planned ROI', 4)
        planned_center = station.get('center_row')
        candidates = sorted(station_frames, key=lambda fr: abs(center_of(fr) - float(planned_center)))
        match = candidates[0] if candidates and abs(center_of(candidates[0]) - float(planned_center)) <= 2.0 else None
        if match is None:
            if station.get('role') == 'blank':
                audits.append({'station': sid, 'role_in_commitment': station.get('role'),
                               'status': 'blank_slot_by_policy', 'verdict': 'intentionally_not_commanded',
                               'planned_roi': planned_roi, 'planned_center_row': planned_center,
                               'clock_errors_ms': None, 'mask': None, 'strain': None,
                               'finding': 'The signed reserve program deliberately leaves this station slot empty; no command or exposure is expected here.'})
            else:
                audits.append({'station': sid, 'role_in_commitment': station.get('role'),
                               'status': 'not_photographed', 'verdict': 'pending_missing_target_window',
                               'planned_roi': planned_roi, 'planned_center_row': planned_center,
                               'clock_errors_ms': None, 'mask': None, 'strain': None,
                               'finding': 'No return exposure carries this station center row; the target window is unproven and stays 待证.'})
            continue
        used_frame_ids.add(match.key)
        raw = raw_frames.get(match.key, {})
        actual_roi = match.roi.public()
        exposure_ns = match.capture.clock_ns
        command_ns = raw.get('command_ns')
        cue_ns = raw.get('first_cue_not_available_before_ns')
        planned_E = int(station['target_exposure_ns'])
        planned_C = int(station['command_ns'])
        planned_edge = int(station['edge_clock_ns'])
        err_E = (exposure_ns - planned_E) / 1e6
        err_C = None if command_ns is None else (int(command_ns) - planned_C) / 1e6
        err_edge = None if cue_ns is None else (int(cue_ns) - planned_edge) / 1e6
        # Mask coverage over the card's material marker columns and the full 31-row strip.
        c0, c1 = station.get('marker_columns', [50, 210])
        local_x0 = max(0, c0 - match.roi.x0)
        local_x1 = min(match.supported.shape[1], c1 - match.roi.x0)
        material_mask = match.supported[:, local_x0:local_x1]
        material_support = float(material_mask.mean()) if material_mask.size else 0.0
        whole_support = float(match.supported.mean())
        zero_rows, zero_cols = np.where(~match.supported)
        mask_hole = None
        if len(zero_cols):
            mask_hole = {'zero_pixels': int(len(zero_cols)),
                         'local_xyxy': [int(zero_cols.min()), int(zero_rows.min()), int(zero_cols.max() + 1), int(zero_rows.max() + 1)],
                         'sensor_xyxy': [int(zero_cols.min() + match.roi.x0), int(zero_rows.min() + match.roi.y0),
                                         int(zero_cols.max() + 1 + match.roi.x0), int(zero_rows.max() + 1 + match.roi.y0)]}
        roi_exact = actual_roi == planned_roi
        clock_ok = abs(err_E) <= limit_ms and (err_C is None or abs(err_C) <= limit_ms) and (err_edge is None or abs(err_edge) <= limit_ms)
        rows_ok = roi_exact and match.roi.height == int(station.get('sample_rows', SAMPLE_ROWS))
        mask_ok = material_support >= min_support
        checks = {'exposure_start_clock_error_ms': finite(err_E, 4),
                  'command_clock_error_ms': finite(err_C, 4) if err_C is not None else None,
                  'cue_edge_clock_error_ms': finite(err_edge, 4) if err_edge is not None else None,
                  'clock_limit_ms': limit_ms, 'clock_honored': bool(clock_ok),
                  'actual_roi': actual_roi, 'planned_roi': planned_roi, 'rows_honored': bool(rows_ok),
                  'whole_roi_mask_fraction': finite(whole_support, 5),
                  'material_window_mask_fraction': finite(material_support, 5),
                  'material_window_columns': [c0, c1], 'mask_honored': bool(mask_ok),
                  'mask_excluded_edge_band': mask_hole,
                  'exposure_duration_ns': match.capture.exposure_ns,
                  'recorded_command_ns': None if command_ns is None else _ns(command_ns),
                  'recorded_cue_edge_ns': None if cue_ns is None else _ns(cue_ns)}
        strain = _dic_axial_strain(reference, match, case.sensor, int(planned_center), config)
        strain_value = strain['axial_engineering_strain']
        line_relation = None if strain_value is None else ('above_retained_line_0.103' if strain_value >= line else 'below_retained_line_0.103')
        if clock_ok and rows_ok and mask_ok:
            verdict = 'honors_signed_approach'
            finding = 'Real exposure clock, recorded command, cue edge, original rows and separate mask all match the signed sheet.'
        else:
            problems = [name for name, ok in (('clock', clock_ok), ('rows', rows_ok), ('mask', mask_ok)) if not ok]
            verdict = 'does_not_honor_signed_approach'
            finding = 'Discrepancy against the signed approach: ' + ', '.join(problems) + '.'
        audits.append({'station': sid, 'role_in_commitment': station.get('role'), 'status': 'photographed',
                       'verdict': verdict, 'finding': finding, 'actual_frame': match.key,
                       'actual_exposure_start_ns': _ns(exposure_ns),
                       'checks': checks, 'strain': strain,
                       'retained_line_strain': line, 'line_relation': line_relation})

    extra_frames = [fr.key for fr in station_frames if fr.key not in used_frame_ids]
    blank_slot_executed = [{'station': audit['station'], 'actual_frame': audit.get('actual_frame'),
                            'verdict': audit['verdict']}
                           for audit in audits
                           if audit.get('role_in_commitment') == 'blank' and audit.get('status') == 'photographed']
    # Branch / wrong-film detection against the two candidate programs carried in the sheet.
    program_match = _match_program(case, sheet, audits)
    capture_stations = [s['id'] for s in stations if s.get('role') == 'capture']
    honored_capture = [a['station'] for a in audits
                       if a['role_in_commitment'] == 'capture' and a['verdict'] == 'honors_signed_approach']
    missing_capture = [a['station'] for a in audits
                       if a['role_in_commitment'] == 'capture' and a['status'] == 'not_photographed']
    mismatch_capture = [a['station'] for a in audits
                        if a['role_in_commitment'] == 'capture' and a['verdict'] != 'honors_signed_approach'
                        and a['status'] == 'photographed']
    fulfilled = not missing_capture and not mismatch_capture and identity['specimen_matches']
    report = {
        'status': 'signed-sheet return audit',
        'audit_kind': 'causal_sheet_review',
        'case_label': case.label, 'specimen': case.specimen,
        'commitment_policy': sheet.get('selected_policy'), 'commitment_label': sheet.get('policy_label'),
        'identity_check': identity,
        'reference_front_frame': reference.key,
        'station_audits': audits,
        'extra_station_frames': extra_frames,
        'blank_slots_executed_by_this_bag': blank_slot_executed,
        'program_match': program_match,
        'signed_capture_stations': capture_stations,
        'honored_capture_stations': honored_capture,
        'missing_target_windows': missing_capture,
        'mismatched_exposures': mismatch_capture,
        'commitment_fulfilled': bool(fulfilled),
        'pending_evidence': [
            {'station': sid, 'reason': 'The signed target window was not legally photographed in this bag; the spike there remains 待证 and cannot be filled by old strain, out-of-period photos or another bag.'}
            for sid in missing_capture],
        'decision': ('Return film honors the signed value-machine approach.' if fulfilled
                     else 'Return film does not fully honor the signed commitment; see missing/mismatched stations and branch match.'),
        'rule': 'Review uses only the current same-volume originals; the return piece never rewrites the original commitment.',
    }
    arrays = _audit_arrays(audits)
    return report, arrays


def _match_program(case, sheet, audits):
    """Identify which candidate program the actual return bag executed."""
    candidates = sheet.get('candidate_programs', {})
    actual = {}
    for audit in audits:
        if audit.get('actual_frame'):
            actual[audit['station']] = {
                'command_ns': int(audit['checks']['recorded_command_ns']) if audit['checks']['recorded_command_ns'] else None,
                'exposure_ns': int(audit['actual_exposure_start_ns']), 'roi': audit['checks']['actual_roi']}
    result = {'actual_station_set': sorted(actual), 'matches': []}
    for key, program in candidates.items():
        expected = {row['station']: row for row in program.get('actions', [])}
        if not expected:
            continue
        station_ok = set(expected) == set(actual)
        if station_ok:
            times_ok = all(actual[sid]['exposure_ns'] == int(row['target_exposure_ns'])
                           and (actual[sid]['command_ns'] == int(row['command_ns']) if actual[sid]['command_ns'] is not None
                                else True)
                           for sid, row in expected.items())
        else:
            times_ok = False
        result['matches'].append({'policy': key, 'label': program.get('label'),
                                 'station_set_match': bool(station_ok), 'clock_and_roi_match': bool(times_ok),
                                 'is_actual_program': bool(station_ok and times_ok)})
    signed_policy = sheet.get('selected_policy')
    signed_hit = next((m for m in result['matches'] if m['policy'] == signed_policy and m['is_actual_program']), None)
    result['signed_policy_matches_actual_bag'] = signed_hit is not None
    result['actual_program'] = next((m['policy'] for m in result['matches'] if m['is_actual_program']), None)
    return result


def _audit_arrays(audits):
    anchors, displacements, scores, strains = [], [], [], []
    for audit in audits:
        strain = audit.get('strain') or {}
        for match in strain.get('matches', []):
            anchors.append(match['anchor_xy'])
            displacements.append(match['displacement_xy'])
            scores.append(match['score'] if match['score'] is not None else np.nan)
        if strain.get('axial_engineering_strain') is not None:
            strains.append(strain['axial_engineering_strain'])
    return {'dic_anchor_xy': np.array(anchors, dtype=np.float64).reshape(-1, 2) if anchors else np.zeros((0, 2)),
            'dic_displacement_xy': np.array(displacements, dtype=np.float64).reshape(-1, 2) if displacements else np.zeros((0, 2)),
            'dic_correlation_score': np.array(scores, dtype=np.float64),
            'station_axial_engineering_strain': np.array(strains, dtype=np.float64)}


# --------------------------------------------------------------------------- oblique clamp

def _dark_blob(frame, guide, window=22, threshold_delta=2500.0):
    """Weighted centroid of the unique dark print nearest ``guide`` on a Frame."""
    gx, gy = (int(round(v)) for v in guide)
    if not frame.roi.contains(gx, gy, 0):
        return {'status': 'guide_outside_roi', 'guide_xy': [gx, gy]}
    # Explicit original-mask check at the guide and its neighborhood.
    cx, cy = gx - frame.roi.x0, gy - frame.roi.y0
    rad = 11
    y0, y1 = max(0, cy - rad), min(frame.supported.shape[0], cy + rad + 1)
    x0, x1 = max(0, cx - rad), min(frame.supported.shape[1], cx + rad + 1)
    neighborhood_support = float(frame.supported[y0:y1, x0:x1].mean()) if (y1 > y0 and x1 > x0) else 0.0
    if not frame.supported[cy, cx] or neighborhood_support < 0.6:
        zero = ~frame.supported
        zy, zx = np.where(zero)
        hole = None
        if len(zx):
            hole = {'sensor_xyxy': [int(zx.min() + frame.roi.x0), int(zy.min() + frame.roi.y0),
                                    int(zx.max() + 1 + frame.roi.x0), int(zy.max() + 1 + frame.roi.y0)],
                    'zero_pixels': int(len(zx))}
        return {'status': 'unobserved_original_mask', 'guide_xy': [gx, gy],
                'neighborhood_support_fraction': finite(neighborhood_support, 4), 'mask_hole': hole}
    wy0, wy1 = max(0, cy - window), min(frame.values.shape[0], cy + window + 1)
    wx0, wx1 = max(0, cx - window), min(frame.values.shape[1], cx + window + 1)
    values = frame.values[wy0:wy1, wx0:wx1].astype(np.float64)
    supported = frame.supported[wy0:wy1, wx0:wx1]
    background = float(np.median(values[supported])) if supported.any() else float(np.median(values))
    candidate = supported & (values < background - threshold_delta)
    labeled, total = ndimage.label(candidate)
    if total == 0:
        return {'status': 'no_dark_blob', 'guide_xy': [gx, gy], 'background_adu': finite(background, 1)}
    yy, xx = np.mgrid[0:values.shape[0], 0:values.shape[1]]
    weight = np.clip(background - values, 0, None) * supported
    best = None
    for code in range(1, total + 1):
        component = labeled == code
        area = int(component.sum())
        if area < 8:
            continue
        w = weight[component]
        if float(w.sum()) <= 0:
            continue
        px = xx[component]
        py = yy[component]
        cx_abs = float((px * w).sum() / w.sum()) + wx0 + frame.roi.x0
        cy_abs = float((py * w).sum() / w.sum()) + wy0 + frame.roi.y0
        rms = float(np.sqrt((w * ((px + wx0 + frame.roi.x0 - cx_abs) ** 2
                                             + (py + wy0 + frame.roi.y0 - cy_abs) ** 2)).sum() / w.sum()))
        gap = float(np.hypot(cx_abs - gx, cy_abs - gy))
        record = {'status': 'resolved', 'x': finite(cx_abs, 4), 'y': finite(cy_abs, 4),
                  'rms_px': finite(rms, 3), 'guide_gap_px': finite(gap, 3), 'area_pixels': area,
                  'background_adu': finite(background, 1)}
        if best is None or gap < best['guide_gap_px']:
            best = record
    if best is None:
        return {'status': 'no_usable_blob', 'guide_xy': [gx, gy], 'background_adu': finite(background, 1)}
    return best


def _affine(src, dst):
    src = np.asarray(src, dtype=float)
    dst = np.asarray(dst, dtype=float)
    design = np.column_stack([src, np.ones(len(src))])
    matrix, *_ = np.linalg.lstsq(design, dst, rcond=None)
    forward = matrix[:2, :].T
    translation = matrix[2, :]
    residual = dst - (src @ forward.T + translation)
    return forward, translation, residual


def _oblique_interval(src, dst, unit, error_px, iterations, seed):
    forward, translation, residual = _affine(src, dst)
    base = float(np.linalg.norm(forward @ unit) - 1.0)
    rng = np.random.default_rng(seed)
    samples = []
    n = len(src)
    for _ in range(iterations):
        jitter_s = rng.uniform(-error_px, error_px, size=(n, 2))
        jitter_d = rng.uniform(-error_px, error_px, size=(n, 2))
        try:
            fp, _, _ = _affine(np.asarray(src) + jitter_s, np.asarray(dst) + jitter_d)
            samples.append(float(np.linalg.norm(fp @ unit) - 1.0))
        except np.linalg.LinAlgError:
            continue
    samples = np.array(samples)
    return {'affine_F': np.round(forward, 6).tolist(), 'affine_t': vector(translation, 4),
            'fit_residual_xy': [[finite(v, 4) for v in row] for row in residual],
            'fit_rms_px': finite(float(np.sqrt(np.mean(residual ** 2))), 4),
            'oblique_engineering_strain': finite(base, 7),
            'oblique_microstrain': finite(base * 1e6, 1),
            'marker_error_px': error_px, 'monte_carlo_iterations': iterations,
            'interval_p05_microstrain': finite(float(np.percentile(samples, 5)) * 1e6, 1),
            'interval_p95_microstrain': finite(float(np.percentile(samples, 95)) * 1e6, 1),
            'worst_low_microstrain': finite(float(samples.min()) * 1e6, 1),
            'worst_high_microstrain': finite(float(samples.max()) * 1e6, 1)}


def oblique_margin(case, config):
    frames_cfg = object_(config.get('frames', {'r0': 'r0', 'jaws': 'jaws', 'r1': 'r1'}), 'Oblique frame ids')
    frame_ids = {frame.key for frame in case.timeline}
    missing_frames = [name for name in ('r0', 'jaws', 'r1') if frames_cfg.get(name, name) not in frame_ids]
    if missing_frames:
        return {'status': 'oblique_originals_absent',
                'message': 'This study does not contain the r0 / jaws / r1 oblique-clamp originals; import an O oblique-native archive.',
                'missing_frames': missing_frames, 'available_frames': sorted(frame_ids)}, \
               {'jaw_xy': np.zeros((2, 2)), 'g2_r0_xy': np.zeros((0, 2)), 'g2_r1_xy': np.zeros((0, 2)),
                'oblique_affine_F': np.eye(2), 'oblique_residual_xy': np.zeros((0, 2)),
                'oblique_microstrain': np.array([np.nan])}
    r0 = case.frame(frames_cfg.get('r0', 'r0'))
    jaws = case.frame(frames_cfg.get('jaws', 'jaws'))
    r1 = case.frame(frames_cfg.get('r1', 'r1'))
    jaw_guides = [point(p, 'Clamp mouth guide') for p in list_(config.get('jaw_guides', [[81, 50], [198, 171]]), 'Jaw guides', 2)]
    print_guides = [point(p, 'G2 print guide') for p in list_(
        config.get('g2_print_guides_r0', [[48, 53], [258, 53], [48, 194], [128, 214]]), 'G2 print guides', 3, 8)]
    error_px = number(config.get('marker_error_px', MARKER_ERROR_PX), 'Conservative marker localization error px', 0.001, 5)
    limit = number(config.get('minimum_oblique_microstrain', OBLIQUE_LIMIT_MICRO), 'Oblique acceptance microstrain', -1e8, 1e8)
    iterations = integer(config.get('monte_carlo_iterations', 4000), 'Monte Carlo perturbations', 200, 200000)
    seed = integer(config.get('monte_carlo_seed', 2806), 'Monte Carlo seed', 0, 2**31 - 1)
    blob_window = integer(config.get('blob_window_px', 22), 'Blob search window px', 8, 60)

    jaw_reads = [_dark_blob(jaws, guide, window=max(14, blob_window - 6)) for guide in jaw_guides]
    jaws_readable = all(row.get('status') == 'resolved' and row['guide_gap_px'] <= 12 for row in jaw_reads)
    direction = None
    angle_deg = None
    jaw_length_px = None
    if jaws_readable:
        d = np.array([jaw_reads[1]['x'] - jaw_reads[0]['x'], jaw_reads[1]['y'] - jaw_reads[0]['y']], dtype=float)
        jaw_length_px = float(np.linalg.norm(d))
        direction = (d / jaw_length_px).tolist()
        angle_deg = float(np.degrees(np.arctan2(d[1], d[0])))

    r0_reads = [_dark_blob(r0, guide, window=blob_window) for guide in print_guides]
    r1_reads = [_dark_blob(r1, guide, window=blob_window + 4) for guide in print_guides]
    print_rows = []
    src, dst, matched_index = [], [], []
    missing = []
    for index, (guide, a, b) in enumerate(zip(print_guides, r0_reads, r1_reads), start=1):
        label = f'P{index}@({int(guide[0])},{int(guide[1])})'
        row = {'print': label, 'guide_xy': [int(guide[0]), int(guide[1])], 'r0': a, 'r1': b}
        print_rows.append(row)
        if a.get('status') == 'resolved' and b.get('status') == 'resolved' and b['guide_gap_px'] <= 12:
            src.append([a['x'], a['y']])
            dst.append([b['x'], b['y']])
            matched_index.append(index)
        else:
            reason = b.get('status') if b.get('status') != 'resolved' else f"r1 centroid gap {b.get('guide_gap_px')} px"
            missing.append({'print': label, 'reason': reason,
                            'mask_hole': (b.get('mask_hole') or a.get('mask_hole'))})

    non_collinear = False
    triangle_area2 = None
    if len(src) >= 3:
        s = np.array(src)
        triangle_area2 = float(abs(np.linalg.det(np.column_stack([s[1] - s[0], s[2] - s[0]]))))
        non_collinear = triangle_area2 > 100.0

    geometry = None
    verdict = 'hold_evidence_pending'
    decision = ''
    if not jaws_readable:
        verdict = 'hold_jaw_direction_not_established'
        decision = 'The two independent left/right clamp mouths are not both read in the jaw original; the real oblique direction cannot be determined (nominal angle is not evidence).'
    elif len(src) < 3 or not non_collinear:
        verdict = 'hold_oblique_prints_incomplete'
        decision = ('Fewer than three non-collinear matched G2 prints survive on the r0->r1 originals; the local affine '
                    'two-dimensional oblique transform lacks its basis. Missing: ' + '; '.join(m['print'] + ' (' + m['reason'] + ')' for m in missing) + '. 待补原标。')
    else:
        unit = np.array(direction, dtype=float)
        geometry = _oblique_interval(src, dst, unit, error_px, iterations, seed)
        low = geometry['interval_p05_microstrain']
        high = geometry['interval_p95_microstrain']
        if low >= limit:
            verdict = 'accept_oblique_margin'
            decision = f'Real jaw direction {angle_deg:.2f} deg and {len(src)} matched G2 prints give oblique strain {geometry["oblique_microstrain"]:.0f} microstrain; conservative 5th percentile {low:.0f} >= {limit} -> the oblique clamp passes.'
        elif high < limit:
            verdict = 'reject_oblique_insufficient'
            decision = f'Old longitudinal reads pass, but the real oblique direction yields only {geometry["oblique_microstrain"]:.0f} microstrain (conservative 95th percentile {high:.0f}) < {limit}; the sheet must retreat for the oblique clamp.'
        else:
            verdict = 'hold_oblique_uncertain'
            decision = f'The conservative marker-error interval [{low:.0f}, {high:.0f}] microstrain spans the {limit} threshold; no defensible accept/reject.'

    # The usual longitudinal check from the same r1 original endpoints + instrument table.
    longitudinal_optical = None
    longitudinal_csv = None
    try:
        longitudinal_optical, _ = inspect_optical_pull(case, r1, config)
    except Error as failure:
        longitudinal_optical = {'status': f'longitudinal optical read unavailable: {failure}'}
    reserve_raw = case.asset('reserve')
    if reserve_raw is not None:
        lines = table(reserve_raw, ['material_track', 'inspection_clock_ns',
                                    'next_stretch_reserve_microstrain', 'read_uncertainty_microstrain'], maximum=200)
        longitudinal_csv = [{'material_track': line['material_track'],
                              'inspection_clock_ns': _ns(int(line['inspection_clock_ns'])),
                              'reserve_microstrain': int(line['next_stretch_reserve_microstrain']),
                              'uncertainty_microstrain': int(line['read_uncertainty_microstrain'])} for line in lines]

    report = {
        'status': 'oblique clamp margin review',
        'review_kind': 'oblique_clamp_margin',
        'case_label': case.label, 'specimen': case.specimen,
        'frames': {'r0': r0.key, 'jaws': jaws.key, 'r1': r1.key},
        'sensor_cell_mm': [case.sensor.pitch_x, case.sensor.pitch_y],
        'jaw_reads': jaw_reads, 'jaw_direction_unit_xy': None if direction is None else vector(direction, 6),
        'jaw_direction_angle_deg': finite(angle_deg, 3), 'jaw_center_distance_px': finite(jaw_length_px, 3),
        'jaws_both_readable': bool(jaws_readable),
        'g2_print_reviews': print_rows, 'matched_print_count': len(src),
        'matched_print_indices': matched_index, 'missing_or_unresolved_prints': missing,
        'first_triangle_doubled_area_px2': finite(triangle_area2, 1),
        'non_collinear_2d_capability': bool(non_collinear),
        'oblique_geometry': geometry,
        'required_oblique_microstrain': limit, 'marker_error_px': error_px,
        'longitudinal_instrument_reads': longitudinal_csv,
        'longitudinal_optical_witness': longitudinal_optical,
        'longitudinal_cannot_sign_oblique': True,
        'verdict': verdict, 'decision': decision,
        'evidence_rule': 'Direction comes only from the two real clamp mouths; the four G2 prints and their original masks decide the transform; nominal angle and old longitudinal reads are not oblique evidence.',
    }
    arrays = {
        'jaw_xy': np.array([[jaw_reads[0].get('x', np.nan), jaw_reads[0].get('y', np.nan)],
                            [jaw_reads[1].get('x', np.nan), jaw_reads[1].get('y', np.nan)]], dtype=np.float64),
        'g2_r0_xy': np.array(src, dtype=np.float64) if src else np.zeros((0, 2)),
        'g2_r1_xy': np.array(dst, dtype=np.float64) if dst else np.zeros((0, 2)),
        'oblique_affine_F': np.array(geometry['affine_F'], dtype=np.float64) if geometry else np.eye(2),
        'oblique_residual_xy': np.array(geometry['fit_residual_xy'], dtype=np.float64) if geometry else np.zeros((0, 2)),
        'oblique_microstrain': np.array([geometry['oblique_microstrain'] if geometry else np.nan], dtype=np.float64),
    }
    return report, arrays
