"""Recover actual material strain paths and bind independent load stages by clock."""

from dataclasses import dataclass

import numpy as np

from .contracts import Error, MaterialRegion, boolean, finite, integer, list_, matrix, number, unique, vector
from .instruments import channel_interpolation, optional_scalar, source_clock, table, trigger_conversion
from .strain import local_gradient, strain_state
from .trajectory import follow, sequence_arrays


LOAD_FIELDS = ('load_x_mN', 'load_y_mN')


@dataclass(frozen=True)
class RegionPoints:
    region: MaterialRegion
    identities: tuple


@dataclass
class RegionHistory:
    region: MaterialRegion
    physical: list
    deformation: np.ndarray
    increment: np.ndarray
    observed_quantity: np.ndarray
    valid: np.ndarray
    continuity: np.ndarray
    evidence: np.ndarray
    locations: list

    @property
    def peak(self):
        match = np.flatnonzero(np.isfinite(self.observed_quantity))
        return None if not len(match) else int(match[np.argmax(self.observed_quantity[match])])


def _points(region, grid):
    area = region.native
    x, y = (np.array([.18, .5, .82]) * (edge - 1) + begin for edge, begin in
            ((area.width, area.x0), (area.height, area.y0)))
    return [(float(a), float(b)) for b in y for a in x] if grid == 3 else [(float(a), float(b)) for b in y[[0, -1]] for a in x[[0, -1]]]


def _regions(case, config):
    items = config.get('regions')
    if items is None:
        if case.regions:
            return case.regions
        native = case.sensor.window(config.get('window'), 'Full material path window', 14)
        return [MaterialRegion('material', 'Selected material window', native, (1., 0.))]
    areas = [MaterialRegion.read(value, case.sensor) for value in list_(items, 'Material path regions', 1, 42)]
    unique([row.key for row in areas], 'Material path region identities')
    return areas


def _start_points(regions, grid):
    points = []
    identities = {}
    legs = []
    for region in regions:
        local_ids = []
        for candidate in _points(region, grid):
            if candidate not in identities:
                identities[candidate] = len(points)
                points.append(candidate)
            local_ids.append(identities[candidate])
        legs.append(RegionPoints(region, tuple(local_ids)))
    return points, legs


def _independent_load(case, sequence, config):
    blob = case.asset('load')
    if blob is None:
        return None
    parsed = table(blob, ['clock_ns', *LOAD_FIELDS], maximum=2300)
    clocks, source = [], []
    for row in parsed:
        tick = source_clock(row['clock_ns'], 'Independent load cell clock')
        samples = [optional_scalar(row[key], key, -10**12, 10**12) for key in LOAD_FIELDS]
        clocks.append(tick)
        source.append([np.nan if value is None else value for value in samples])
    unique(clocks, 'Independent load timestamps')
    order = np.argsort(clocks)
    clocks = np.array(clocks, dtype=np.int64)[order]
    data = np.array(source)[order]
    bound = number(config.get('maximum_load_bracket_ms', 32), 'Independent load cell bracket in ms', .000001, 1e8)
    use_sync=boolean(config.get('derive_clock_from_actual_common_pulses',False),'Calibrate the instrument clock from original shared pulses')
    if use_sync:
        from .clocks import corrected_observations
        aligned,sync_report,_=corrected_observations(case,config,sequence.native_ns)
        seeks=[row[0] for row in aligned]
        offset,rate=None,None
    else:
        seeks, offset, rate = trigger_conversion(sequence.native_ns, config)
        aligned=[(tick,None,'declared camera-to-instrument clock relation') for tick in seeks]
        sync_report=None
    rows = []
    observations = np.full((len(seeks), 2), np.nan)
    for i, seek in enumerate(seeks):
        if seek is None:
            value,match,reason=None,None,aligned[i][2]
        elif aligned[i][1] is not None and aligned[i][1]>bound*1e6/2:
            value,match,reason=None,None,'original clock uncertainty is larger than a useful bracket'
        else:
            value, match, reason = channel_interpolation(clocks, data, seek, bound * 1e6)
        if value is not None:
            observations[i] = value
        rows.append({'original_camera_frame': sequence.frame_list[i].key, 'independent_instrument_clock_ns': None if seek is None else str(seek),
                     'pulse_fit_uncertainty_ns': finite(aligned[i][1]), 'clock_evidence': aligned[i][2],
                     'supported_load_components_mN': vector(observations[i]) if value is not None else None,
                     'clock_bracket_ns': None if match is None else [str(tick) for tick in match], 'status': reason})
    return {'original_capture_sha256': case.version, 'instrument_role': 'load', 'clock_offset_ns': offset,
            'clock_rate_adjustment_ppm': rate, 'instrument_time_observations': rows, 'actual_common_pulse_calibration':sync_report}, observations


def _increment(current, previous):
    step = current @ np.linalg.inv(previous)
    state = strain_state(step, (1, 0))
    eigen = state['principal_log_strains']
    diagonal = np.array([eigen[0], eigen[1], -(eigen[0] + eigen[1])])
    return float(np.sqrt(2. / 3. * np.sum(diagonal ** 2))), state['rotation_deg']


def _native_neighborhood(sequence, interval, legs, required, maximum_error):
    selected = list(legs.identities)
    sample_ok = sequence.directly_observed[0, selected] & sequence.directly_observed[interval, selected]
    count = np.count_nonzero(sample_ok)
    valid_rows = np.array(selected)[sample_ok]
    if count < required:
        return None, None, 'insufficient direct original correspondences for this physical region', valid_rows
    home = sequence.world_places[0, valid_rows]
    other = sequence.world_places[interval, valid_rows]
    weights = np.maximum(.1, sequence.observed_scores[interval, valid_rows] ** 2)
    deformation, residual, reason = local_gradient(home, other, weights)
    if deformation is None:
        return None, None, reason, valid_rows
    if residual > maximum_error:
        return None, residual, 'material patch is not locally affine at the selected scale', valid_rows
    return deformation, residual, 'measured', valid_rows


def _trace_regions(sequence, leg, required, maximum_error):
    count = sequence.frame_count
    deform = np.full((count, 2, 2), np.nan)
    obtained = np.zeros(count, dtype=bool)
    bridges = np.zeros(count, dtype=bool)
    score = np.full(count, np.nan)
    change = np.full(count, np.nan)
    rotations = np.full(count, np.nan)
    rows = []
    coordinates = []
    previous = []
    for i, frame in enumerate(sequence.frame_list):
        candidate, residual, status, supported = _native_neighborhood(sequence, i, leg, required, maximum_error)
        current_ids = supported.tolist()
        state = None
        if candidate is not None:
            try:
                state = strain_state(candidate, leg.region.axis)
            except Error as failure:
                status = str(failure)
        if state is not None:
            deform[i] = candidate
            obtained[i] = True
            score[i] = state['axial_engineering_strain']
            common = sorted(set(previous) & set(current_ids))
            if i and obtained[i - 1] and len(common) >= required and np.all(sequence.continuity[i, common]):
                reference_points = sequence.world_places[0, common]
                weights = np.minimum(sequence.observed_scores[i - 1, common], sequence.observed_scores[i, common]) ** 2
                comparison = []
                for observation in (i - 1, i):
                    local, local_error, _ = local_gradient(reference_points,sequence.world_places[observation,common],weights)
                    if local is not None and local_error <= maximum_error:
                        comparison.append(local)
                if len(comparison) == 2:
                    try:
                        change[i], rotations[i] = _increment(comparison[1], comparison[0])
                    except (Error, np.linalg.LinAlgError):
                        pass
                    else:
                        bridges[i] = True
        record = {'frame': frame.key, 'clock_ns': str(sequence.native_ns[i]), 'elapsed_from_reference_ms': finite(sequence.native_ms[i]),
                  'status': status, 'direct_correspondences': len(supported), 'patch_fit_residual_mm': finite(residual),
                  'strain_increment_in_same_measured_span': finite(change[i]), 'incremental_rotation_deg': finite(rotations[i]),
                  'equivalent_axial_engineering_strain': finite(score[i]),
                  'qualified_interval': bool(bridges[i]), 'material_extremal_direction_deg': None if state is None else finite(state['major_principal_orientation_deg']),
                  'principal_logarithmic_strains': None if state is None else vector(state['principal_log_strains']),
                  'raw_green_lagrange_tensor': None if state is None else matrix(state['strain_tensor'])}
        rows.append(record)
        coordinates.append({'frame': frame.key, 'reference_material_markers': current_ids,
                            'native_current_xy': [vector(sequence.places[i, k]) for k in current_ids]})
        previous = current_ids
    return RegionHistory(leg.region, rows, deform, change, score, obtained, bridges, rotations, coordinates)


def measure_paths(case, config):
    areas = _regions(case, config)
    grid = integer(config.get('sample_grid_side', 3), 'Regional subset grid side', 2, 3)
    wanted = integer(config.get('minimum_region_subsets', 4), 'Minimum material correspondences per region', 3, grid ** 2)
    max_err = number(config.get('max_local_residual_mm', .10), 'Maximum local path residual in mm', .000001, 1000)
    points, legs = _start_points(areas, grid)
    sequence = follow(case, config, anchors=points)
    paths = [_trace_regions(sequence, leg, wanted, max_err) for leg in legs]
    return sequence, paths


def _path_extrema(history, sequence):
    ever = np.flatnonzero(np.isfinite(history.observed_quantity))
    if not len(ever):
        return None
    low = int(ever[np.argmin(history.observed_quantity[ever])])
    high = history.peak
    return {'greatest_observed_frame': sequence.frame_list[high].key,
            'greatest_observed_axial_strain': finite(history.observed_quantity[high]),
            'least_observed_frame': sequence.frame_list[low].key,
            'least_observed_axial_strain': finite(history.observed_quantity[low])}


def inspect_paths(case, config):
    seq, paths = measure_paths(case, config)
    response = []
    arrays = sequence_arrays(seq)
    for i, region in enumerate(paths):
        response.append({**region.region.public(), 'observed_region_state_sequence': region.physical,
                         'observed_extrema_only': _path_extrema(region, seq), 'coordinate_witnesses_in_originals': region.locations,
                         'qualified_adjacent_intervals': int(np.count_nonzero(region.continuity)),
                         'cumulative_equivalent_log_strain_in_observed_spans': finite(np.nansum(region.increment)),
                         'number_of_direct_region_readings': int(np.count_nonzero(region.valid))})
        arrays.update({f'region_{i}_deformation_gradient': region.deformation,
                       f'region_{i}_equivalent_log_increment': region.increment,
                       f'region_{i}_axial_extension': region.observed_quantity,
                       f'region_{i}_direct_measurement': region.valid,
                       f'region_{i}_adjacent_interval': region.continuity})
    observations = _independent_load(case, seq, config)
    if observations is None:
        measured = None
    else:
        measured, arrays['load_components_mN_in_original_brackets'] = observations
        from .mechanics import make_cycle_report
        measured['actual_material_load_cycles'], cycle_arrays = make_cycle_report(seq, paths, observations[1], config)
        arrays.update(cycle_arrays)
    return {'reference': seq.origin.ref(), 'count_separately_tracked_regions': len(response), 'native_material_regions': response,
            'independent_load_cell': measured, 'path_note': 'The recorded strain excursions refer to observed material and timestamps. A gap interrupts the cumulative increment.'}, arrays
