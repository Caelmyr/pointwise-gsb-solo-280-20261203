"""Keep independent next-pull observations linked to the original material tracks."""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from .contracts import Error, boolean, finite, ident, list_, number, object_, vector
from .instruments import optional_scalar, source_clock, table
from .paths import measure_paths


@dataclass(frozen=True)
class Reserve:
    track: str
    clock: int
    reading: float | None
    uncertainty: float

    def public(self):
        return {'material_track': self.track, 'original_pull_clock_ns': str(self.clock),
                'measured_draw_reserve_microstrain': finite(self.reading), 'readout_uncertainty_microstrain': self.uncertainty}


def read_witness(trial, requested):
    raw = trial.asset('reserve', required=True)
    expected = ['material_track', 'inspection_clock_ns', 'next_stretch_reserve_microstrain']
    rows = table(raw, expected, maximum=1020)
    known = set()
    scope = defaultdict(list)
    for row in rows:
        key = ident(row['material_track'], 'Independent physical track identifier')
        clock = source_clock(row['inspection_clock_ns'], 'Independent pull instrument clock')
        value = optional_scalar(row['next_stretch_reserve_microstrain'], 'Ductility reserve', -1e8, 1e8)
        error = optional_scalar(row.get('read_uncertainty_microstrain'), 'Independent reserve uncertainty', 0, 1e8)
        if error is None:
            error = requested
        if (key, clock) in known:
            raise Error('An independent pull record repeats the same material track and instrument moment.')
        known.add((key, clock))
        scope[key].append(Reserve(key, clock, value, error))
    return {key: sorted(found, key=lambda record: record.clock) for key, found in scope.items()}


def _possibly_observed_early(early, sequence, cutoff, config):
    qualified = early.valid.copy()
    fit_stop = config.get('prior_measurement_closed_at_ms')
    if fit_stop is not None:
        limit = number(fit_stop, 'Stop of original tracking interval in ms', -1e6, 1e7)
        qualified &= sequence.native_ms <= limit
    approved = qualified & (early.observed_quantity >= cutoff)
    extremal = np.flatnonzero(approved)
    summary = [None, None] if not qualified.any() else vector([early.observed_quantity[qualified].min(), early.observed_quantity[qualified].max()])
    observed = [{'native_camera_frame': sequence.frame_list[i].key, 'native_time_ns': str(sequence.native_ns[i]),
                 'signed_engineering_strain': finite(early.observed_quantity[i])} for i in extremal]
    return qualified, summary, observed


def _reject_or_accept(witnesses, reserve_limit, min_count):
    real = [entry for entry in witnesses if entry.reading is not None]
    if len(real) < min_count:
        return 'hold', 'insufficient independent next-pull measurements', [None, None]
    values = np.array([entry.reading for entry in real])
    errors = np.array([entry.uncertainty for entry in real])
    bounds = (float(np.min(values - errors)), float(np.min(values + errors)))
    if bounds[1] < reserve_limit:
        return 'reject', 'independent later pull contains a measured reserve below the configured requirement', vector(bounds)
    if bounds[0] >= reserve_limit:
        return 'accept', 'all collected next-pull readings at this material identity exceed the reserve threshold', vector(bounds)
    return 'hold', 'independent pull uncertainty overlaps the configured threshold', vector(bounds)


def _physical_mapping(case, review, config):
    if case.specimen != review.specimen:
        raise Error('The independent return describes a different material specimen.')
    override = config.get('independent_track_mapping', {})
    names = object_(override, 'Physical witness track aliases')
    if len(names) > 38:
        raise Error('At most 38 physical track identity mappings can be reviewed at once.')
    records = {ident(key, 'Original tracked material ID'): ident(value, 'Independent track ID') for key, value in names.items()}
    if len(set(records.values())) != len(records):
        raise Error('A later instrument track cannot certify two distinct original regions.')
    return records


def _read_period(config, seq):
    reference = config.get('claimed_optical_interval_ms')
    if reference is None:
        return float(seq.native_ms[0]), float(seq.native_ms[-1])
    start, end = list_(reference, 'Optical interval', 2)
    start = number(start, 'Claimed first original time', -1e8, 1e8)
    end = number(end, 'Claimed last original time', start, 1e8)
    return start, end


def _scope_is_continuous(seq, qualified, continuous, scope):
    have = np.flatnonzero(qualified)
    if len(have) < 2:
        return False, 'fewer than two native measurements support the requested material interval'
    before = have[seq.native_ms[have] <= scope[0]]
    after = have[seq.native_ms[have] >= scope[1]]
    if not len(before) or not len(after):
        return False, 'camera support does not reach the full requested material interval'
    front, back = before[-1], after[0]
    if front >= back:
        return False, 'requested material interval needs two distinct exposures'
    if not qualified[front:back + 1].all() or not continuous[front + 1:back + 1].all():
        return False, 'one or more original adjacent intervals lacks physical coverage'
    return True, 'original material observations cover all requested adjacent recorded intervals'


def _additional_pull_imaging(secondary, options, last_camera):
    active = boolean(options.get('require_independent_optical_pull_witness', False),
                     'Require photographed pull evidence beside the instrument record')
    if not active:
        return None
    raw_frame = options.get('independent_pull_camera_frame')
    if raw_frame is None:
        found = [view for view in secondary.timeline if view.capture.role == 'independent pull']
        frame = found[-1] if found else None
    else:
        frame = secondary.frame(raw_frame)
    if frame is None:
        return {'image': None, 'result': 'waiting for an original independent pull exposure', 'witnesses': {}}
    if frame.capture.role != 'independent pull' or frame.capture.clock_ns <= last_camera:
        return {'image': frame.ref(), 'result': 'optical image is not an independent later observed pull', 'witnesses': {}}
    from .pull_image import inspect_optical_pull
    observations, _ = inspect_optical_pull(secondary, frame, options)
    measurements = {reading['material_track']: reading for reading in observations['actual_material_span_witnesses']}
    image_time = frame.capture.clock_ns
    return {'image': frame.ref(), 'result': 'independent later optical pull studied',
            'typed_optical_exposure_ns': str(image_time), 'witnesses': measurements}


def _paired_physical_return(witness_set, key, readings, reserve, options):
    if witness_set is None:
        return None
    seen = witness_set['witnesses'].get(key)
    if seen is None:
        return {'status': 'hold', 'reason': witness_set['result'] if not witness_set['witnesses'] else
                'the original photograph did not independently identify the selected material track'}
    if seen['measured_reserve_microstrain'] is None:
        return {'status': 'hold', 'reason': seen['reason'], 'actual_optical_endpoint_readings': seen}
    original_clock = int(witness_set['typed_optical_exposure_ns'])
    spread = number(options.get('maximum_paired_return_clock_difference_ms', 150),
                    'Maximum between independent instruments in the same observed pull', .0001, 1e8)
    local = [record for record in readings if record.reading is not None and abs(record.clock - original_clock) <= spread * 1e6]
    if not local:
        return {'status': 'hold', 'reason': 'No actual pull instrument event matches the separately recorded optical time.',
                'actual_optical_endpoint_readings': seen}
    tolerance = number(options.get('maximum_pull_sensor_difference_microstrain', 850),
                       'Maximum disagreement between independent pull instruments', .001, 1e8)
    pair = min(local, key=lambda record: abs(record.clock - original_clock))
    range_of_paired = seen['possible_measured_interval_microstrain']
    residual = float(seen['measured_reserve_microstrain'] - pair.reading)
    agrees = abs(residual) <= tolerance
    if not agrees:
        decision = 'hold'
        why = 'The two independently observed material reserves disagree.'
    elif range_of_paired[1] < reserve and pair.reading + pair.uncertainty < reserve:
        decision = 'reject'
        why = 'Both independent original pull measurements are below the common material criterion.'
    elif range_of_paired[0] >= reserve and pair.reading - pair.uncertainty >= reserve:
        decision = 'accept'
        why = 'Both independent original pull measurements support the material criterion.'
    else:
        decision = 'hold'
        why = 'The contemporaneous original pull pair does not place the material entirely on one side of the criterion.'
    return {'status': decision, 'reason': why, 'original_paired_pull_instrument_record': pair.public(),
            'actual_optical_endpoint_readings': seen, 'signed_instrument_difference_microstrain': finite(residual),
            'measurement_identity_window_ms': spread, 'maximum_allowed_pair_mismatch_microstrain': tolerance}


def review_next_pull(case, options, independent=None):
    check = case if independent is None else independent
    aliases = _physical_mapping(case, check, options)
    cutoff = number(options.get('prior_axial_strain_limit', .103), 'Observed prior engineering strain limit', -.99, 100.)
    reserve_limit = number(options.get('minimum_next_pull_reserve_microstrain', 13350), 'Required later draw reserve', -1e8, 1e8)
    sigma = number(options.get('assumed_gauge_uncertainty_microstrain', 80), 'Conservative independent reading uncertainty', 0, 1e8)
    min_count = options.get('minimum_independent_readings', 1)
    from .contracts import integer
    min_count = integer(min_count, 'Required next-pull independent readings', 1, 50)
    raw = read_witness(check, sigma)
    sequence, histories = measure_paths(case, options)
    global_scope = _read_period(options, sequence)
    last_camera = sequence.native_ns[-1]
    witness_set = _additional_pull_imaging(check, options, last_camera)
    matching = set()
    summary = []
    outcome = np.full((len(histories), len(sequence.native_ns)), np.nan)
    for index, region in enumerate(histories):
        track_id = region.region.key
        witness_id = aliases.get(track_id, track_id)
        if witness_id in matching:
            raise Error('The later instrument would be reused as evidence for a different original material region.')
        matching.add(witness_id)
        usable = [row for row in raw.get(witness_id, ()) if row.clock > last_camera]
        original_readings = raw.get(witness_id, ())
        later, why, interval = _reject_or_accept(usable, reserve_limit, min_count)
        paired = _paired_physical_return(witness_set,witness_id,usable,reserve_limit,options)
        if paired is not None and (later != paired['status'] or later == 'hold'):
            later, why = 'hold', paired['reason'] if paired['status'] == 'hold' else 'Independent pull conclusions disagree or are incomplete.'
        measured, bounds, definitely = _possibly_observed_early(region, sequence, cutoff, options)
        continuous_evidence, actual_scope = _scope_is_continuous(sequence, measured, region.continuity, global_scope)
        if definitely:
            first_stage = 'observed exceedance'
        elif continuous_evidence:
            first_stage = 'no exceedance among continuously supported samples'
        else:
            first_stage = 'material history pending'
        outcome[index] = region.observed_quantity
        rejected_time = [row.public() for row in original_readings if row.clock <= last_camera]
        summary.append({**region.region.public(), 'prior_camera_status': first_stage, 'prior_camera_observed_strain_bounds': bounds,
                        'prior_optical_assessment': actual_scope, 'prior_camera_exceedance': definitely,
                        'later_independent_track': witness_id, 'later_pull_result': later, 'independent_next_pull_reason': why,
                        'matched_independent_optical_confirmation': paired,
                        'later_pull_reserve_interval_microstrain': interval, 'original_independent_readings': [row.public() for row in usable],
                        'independent_rows_before_completed_camera_period': rejected_time})
    distinct = {'operator_policy': 'Earlier optical history and later physical pull have separate results',
                'optical_origin_subject': case.specimen, 'optical_original_case': case.key, 'later_independent_case': check.key,
                'required_axial_history_ms': list(global_scope), 'prior_optical_limit_engineering_strain': cutoff,
                'independent_later_minimum_microstrain': reserve_limit, 'material_positions': summary,
                'required_photographed_pull_case': None if witness_set is None else witness_set['image'],
                'status': 'next pull rejected for some observed locations' if any(row['later_pull_result'] == 'reject' for row in summary) else
                'next pull still pending at some locations' if any(row['later_pull_result'] == 'hold' for row in summary) else 'next pull accepted at the inspected locations'}
    return distinct, {'observed_axial_strain_by_material': outcome, 'original_elapsed_ms': sequence.native_ms}
