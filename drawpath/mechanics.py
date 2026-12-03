"""Relate directly measured deforming material to an independent biaxial load history."""

from dataclasses import dataclass

import numpy as np

from .contracts import Error, finite, list_, number, vector


@dataclass(frozen=True)
class LoadSegment:
    state: str
    first: int
    last: int
    samples: tuple

    @property
    def count(self):
        return self.last - self.first + 1


def _clock_support(times, loads, max_gap):
    measured = np.all(np.isfinite(loads), axis=1)
    active = np.r_[False, measured[1:] & measured[:-1] & (np.diff(times) > 0) & (np.diff(times) <= max_gap)]
    return measured, active


def _norm_change(times, measured, steps, force):
    slopes = np.full(len(times), np.nan)
    amplitude = np.linalg.norm(force, axis=1)
    indexes = np.flatnonzero(steps)
    slopes[indexes] = (amplitude[indexes] - amplitude[indexes - 1]) * 1000 / (times[indexes] - times[indexes - 1])
    amplitude[~measured] = np.nan
    return amplitude, slopes


def _positions(load, low):
    angle = np.degrees(np.arctan2(load[:,1], load[:,0]))
    angle[np.linalg.norm(load,axis=1) <= low] = np.nan
    return angle


def _classify_intervals(pos, rate, force_limit, rate_limit, angle_jump, axes):
    results = []
    for i, (magnitude, slope) in enumerate(zip(pos, rate, strict=True)):
        if not np.isfinite(magnitude):
            results.append('no native independent load')
        elif not np.isfinite(slope):
            results.append('first supported load observation')
        elif magnitude <= force_limit:
            results.append('near independent zero load')
        elif slope > rate_limit:
            results.append('loading')
        elif slope < -rate_limit:
            results.append('unloading')
        else:
            old, new = axes[i - 1:i + 1]
            if np.isfinite(old) and np.isfinite(new) and abs((new - old + 180) % 360 - 180) > angle_jump:
                results.append('load direction changes')
            else:
                results.append('load dwell')
    return results


def _groups(labels, support):
    started = 0
    spans = []
    for index in range(1, len(labels)):
        if labels[index] != labels[started] or not support[index]:
            spans.append(LoadSegment(labels[started], started, index - 1, tuple(range(started,index))))
            started = index
    spans.append(LoadSegment(labels[started], started, len(labels)-1, tuple(range(started,len(labels)))))
    return spans


def _work_terms(native_load, deformation, continuity, pairing, lengths):
    deformed_norm = np.linalg.norm(deformation, axis=1)
    deformation_supported = np.all(np.isfinite(deformed_norm), axis=1)
    displacement = (deformed_norm - 1) * lengths
    eligible = np.r_[False, deformation_supported[1:] & deformation_supported[:-1]] & continuity & pairing
    last = np.flatnonzero(eligible)
    signed_axis = np.full(displacement.shape, np.nan)
    signed = np.full(len(displacement), np.nan)
    travel = displacement[last] - displacement[last - 1]
    mean_force = (native_load[last] + native_load[last - 1]) / 2
    signed_axis[last] = (travel * mean_force) / 1e6
    signed[last] = np.sum(signed_axis[last], axis=1)
    return displacement, eligible, signed_axis, signed


def _motion_summary(segment, parts, delta, length, movement):
    index = np.array(segment.samples)
    qualified = index[parts[index]]
    if not len(qualified):
        return {'paired_work_intervals': 0, 'signed_work_j': None, 'axis_work_j': [None,None], 'travel_extent_mm': [None,None]}
    current = movement[index]
    usable = current[np.all(np.isfinite(current), axis=1)]
    length_extent = np.ptp(usable,axis=0) if len(usable) else [np.nan, np.nan]
    return {'paired_work_intervals': int(len(qualified)), 'signed_work_j': finite(delta[qualified].sum()),
            'axis_work_j': vector(length[qualified].sum(axis=0)), 'travel_extent_mm': vector(length_extent)}


def _return_states(load, times, active, amplitude, limit, angle):
    condition = np.isfinite(amplitude) & (amplitude <= limit)
    windows = []
    head = None
    for index, state in enumerate(condition):
        if head is not None and (not state or not active[index]):
            windows.append((head,index-1))
            head = None
        if state and head is None:
            head = index
    if head is not None:
        windows.append((head,len(load)-1))
    return [{'first_original_index': a, 'last_original_index': b, 'duration_ms': finite(times[b]-times[a]),
             'median_load_readout_mN': vector(np.median(load[a:b+1],axis=0)),
             'reported_angle_deg': finite(np.median(angle[a:b+1]))}
            for a,b in windows]


def make_cycle_report(sequence, histories, reading, config):
    if len(reading) != sequence.frame_count:
        raise Error('Independent force samples must align once to each actual camera record.')
    threshold = number(config.get('near_zero_load_mN', 20), 'Around-zero independent instrument reading', 0, 1e9)
    speed = number(config.get('force_rate_for_active_stage_mN_per_s', 100), 'Independent load stage rate', .00001, 1e9)
    angle_jump = number(config.get('direction_reorientation_deg', 18), 'Marked biaxial load direction change', .00001, 178)
    gap_max = number(config.get('maximum_load_history_step_ms', 47), 'Maximum joint force and camera interval in ms', .00001, 1e8)
    lengths = np.array([number(value, 'Material force span (mm)', .001, 1e4) for value in
                        list_(config.get('assumed_force_span_mm', [15,10]), 'Nominal measured load span per axis', 2)])
    observed, adjacent = _clock_support(sequence.native_ms,reading,gap_max)
    amplitude, slope = _norm_change(sequence.native_ms, observed, adjacent, reading)
    orientation = _positions(reading,threshold)
    modes = _classify_intervals(amplitude, slope, threshold, speed, angle_jump, orientation)
    stages = _groups(modes,adjacent)
    readings = []
    for index, frame in enumerate(sequence.frame_list):
        now = {'original_frame': frame.key, 'elapsed_ms': finite(sequence.native_ms[index]), 'recorded_load_mN': vector(reading[index]),
               'observed_load_norm_mN': finite(amplitude[index]), 'load_norm_rate_mN_per_s': finite(slope[index]),
               'measured_load_orientation_deg': finite(orientation[index]), 'load_state': modes[index],
               'preceding_measured_load_interval': bool(adjacent[index])}
        readings.append(now)
    work_data = {'joint_original_force_mN': reading, 'original_force_norm_mN': amplitude, 'force_change_mN_per_s': slope,
                 'force_angle_deg': orientation, 'force_observed_interval': adjacent}
    all_regions = []
    for index, history in enumerate(histories):
        travel, qualified, axes, total = _work_terms(reading, history.deformation, history.continuity, adjacent, lengths)
        work_data[f'region_{index}_joint_load_work_j'] = total
        work_data[f'region_{index}_material_travel_mm'] = travel
        measured = np.isfinite(total)
        segment_quantities = []
        for phase in stages:
            val = _motion_summary(phase, qualified, total, axes, travel)
            segment_quantities.append({'observed_force_state':phase.state,'first_native_index':phase.first,
                'last_native_index':phase.last, **val})
        all_regions.append({'material_track':history.region.key, 'joint_observed_intervals':int(np.count_nonzero(measured)),
                            'observed_incremental_work_j': None if not measured.any() else finite(np.nansum(total)),
                            'incremental_work_only_by_load_stage':segment_quantities})
    return {'physical_scale':'independent mN converted to N, tracked gauge span mm converted to m',
            'original_axis_spans_mm': lengths.tolist(), 'well_supported_load_intervals': int(np.count_nonzero(adjacent)),
            'stages': [{ 'state': stage.state, 'first_frame':sequence.frame_list[stage.first].key,
                        'last_frame':sequence.frame_list[stage.last].key, 'observed_frames':stage.count,
                        'duration_ms':finite(sequence.native_ms[stage.last]-sequence.native_ms[stage.first])} for stage in stages],
            'observed_zero_load_periods': _return_states(reading,sequence.native_ms,adjacent,amplitude,threshold,orientation),
            'independent_load_by_camera_frame':readings,'region_directional_work':all_regions}, work_data
