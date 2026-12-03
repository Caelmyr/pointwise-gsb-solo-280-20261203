"""Measure the camera readout envelope and check observed exposure continuity."""

from dataclasses import dataclass
import numpy as np

from .contracts import Error, boolean, finite, integer, list_, matrix, number, unique, vector
from .instruments import source_clock, table, whole


@dataclass(frozen=True)
class ReadoutShot:
    number: int
    first_row: int
    row_count: int
    command: int
    exposure: int
    ready: int

    @property
    def dead_ms(self):
        return (self.ready - self.command) / 1e6

    @property
    def latency_ms(self):
        return (self.exposure - self.command) / 1e6

    def public(self):
        return {'trial': self.number, 'first_sensor_row': self.first_row, 'number_of_native_rows': self.row_count,
                'command_time_ns': str(self.command), 'exposure_time_ns': str(self.exposure), 'next_ready_ns': str(self.ready),
                'observed_busy_ms': finite(self.dead_ms), 'observed_trigger_to_exposure_ms': finite(self.latency_ms)}


def read_native(case):
    raw = case.asset('readout', required=True)
    required = ['trial', 'first_row', 'row_count', 'command_ns', 'exposure_ns', 'ready_again_ns']
    lines = table(raw, required, maximum=360)
    measured = []
    for line in lines:
        subject = whole(line['trial'], 'Readout trial', 0, 10**8)
        y = whole(line['first_row'], 'Observed first sensor row', 0, case.sensor.height - 1)
        coverage = whole(line['row_count'], 'Observed number of sensor rows', 1, case.sensor.height - y)
        command = source_clock(line['command_ns'], 'Camera command time')
        exposure = source_clock(line['exposure_ns'], 'Camera measured exposure time')
        ready = source_clock(line['ready_again_ns'], 'Camera ready for next recorded exposure')
        if not command <= exposure < ready:
            raise Error('Measured camera readout trial must have command, exposure and ready edges in order.')
        measured.append(ReadoutShot(subject, y, coverage, command, exposure, ready))
    unique([shot.number for shot in measured], 'Readout trial identities')
    return measured


@dataclass(frozen=True)
class CameraTiming:
    base_ms: float
    slope_ms: float
    fit_top_ms: float
    guard_ms: float
    measured_height_range: tuple
    trigger_latency_bounds: tuple
    manual_check: float
    in_fit: list
    held_out: list
    residuals: np.ndarray
    spread: np.ndarray

    def direct(self, height):
        return self.base_ms + self.slope_ms * height

    def guarded(self, height):
        return self.direct(height) + self.fit_top_ms + self.guard_ms

    def public(self):
        return {'clock_geometry': 'reported original camera rows measured from zero', 'fixed_time_ms': finite(self.base_ms),
                'additional_time_per_row_ms': finite(self.slope_ms), 'conservative_positive_fit_residual_ms': finite(self.fit_top_ms),
                'additional_operator_time_guard_ms': finite(self.guard_ms), 'fit_height_interval_rows': list(self.measured_height_range),
                'trigger_latency_bounds_ms': vector(self.trigger_latency_bounds), 'coefficient_covariance': matrix(self.spread)}


def fit_camera(case, config):
    records = read_native(case)
    max_fit_error = number(config.get('maximum_readout_holdout_residual_ms', .06), 'Allowed validation residual in milliseconds', .00001, 10000)
    extra = number(config.get('extra_readout_margin_ms', .03), 'Additional clock margin in milliseconds', 0, 10000)
    held = config.get('held_readout_trials')
    if held is None:
        held = [records[-1].number] if len(records) > 6 else []
    known = set(unique([integer(id_, 'Held-out acquisition trial', 0, 10**8) for id_ in list_(held, 'Held readout trials', 0, 70)], 'Held trial references'))
    if known - {record.number for record in records}:
        raise Error('A held-out readout trial is absent from the instrument originals.')
    primary = [row for row in records if row.number not in known]
    evaluation = [row for row in records if row.number in known]
    if len(primary) < 3 or len(set(rec.row_count for rec in primary)) < 3:
        raise Error('Readout calibration requires three measured, distinct sensor heights.')
    height = np.array([row.row_count for row in primary], dtype=float)
    delays = np.array([row.dead_ms for row in primary])
    design = np.column_stack((np.ones(len(primary)), height))
    coeff, _, rank, _ = np.linalg.lstsq(design, delays, rcond=None)
    if rank < 2 or coeff[0] < 0 or coeff[1] < 0:
        raise Error('Readout trials do not support a nonnegative delay with an increasing row count.')
    residuals = delays - design @ coeff
    covariance = np.linalg.inv(design.T @ design) * np.sum(residuals ** 2) / max(1, len(primary) - 2)
    top = max(0, float(np.max(residuals)))
    latency = (min(v.latency_ms for v in records), max(v.latency_ms for v in records))
    return CameraTiming(float(coeff[0]), float(coeff[1]), top, extra,
                        (int(height.min()), int(height.max())), latency,
                        max_fit_error, primary, evaluation, residuals, covariance)


def _covered_original_rows(frame):
    selected = np.any(frame.supported, axis=1)
    return int(np.count_nonzero(selected)), np.flatnonzero(selected) + frame.roi.y0


def _time_between_measured_frames(frame, following, fitted, requires_guards):
    close = frame.capture.exposure_ns
    if following is None:
        return {'status':'last frame','relative_exposure_ms':None,'supported_trigger_gap_ms':None,
                'original_exposure_end_ns':None if close is None else str(frame.capture.clock_ns+close),
                'verified_no_exposure_overlap':None}
    original = frame.capture.clock_ns
    peer = following.capture.clock_ns
    delta = (peer-original)/1e6
    spread = fitted.trigger_latency_bounds[1] - fitted.trigger_latency_bounds[0]
    bounds = (delta-spread,delta+spread)
    productive = fitted.guarded(frame.roi.height) if requires_guards else fitted.direct(frame.roi.height)
    accepted = fitted.measured_height_range[0]<=frame.roi.height<=fitted.measured_height_range[1]
    inclusive_stop = None if close is None else original+close
    if not accepted:
        status='unverified ROI height'
    elif inclusive_stop is not None and inclusive_stop>peer:
        status='native recorded integration overlaps the next exposure'
    elif productive>bounds[1]:
        status='observed time gap cannot support the fitted readout'
    elif productive>bounds[0]:
        status='trigger jitter does not allow a verified readout gap'
    else:
        status='camera interval consistent with verified readout'
    return {'status':status,'relative_exposure_ms':finite(delta),'supported_trigger_gap_ms':vector(bounds),
            'original_exposure_end_ns':None if inclusive_stop is None else str(inclusive_stop),
            'verified_no_exposure_overlap':None if inclusive_stop is None else inclusive_stop<=peer}


def _exposure_intersections(requested, controls):
    if not requested:
        return None
    target=controls.get('timing_target_interval_ms')
    if target is None:
        return None
    low,high=list_(target,'Recorded original camera overlap target interval',2)
    first=number(low,'Earliest material interval time from selected first image',-1e8,1e8)
    last=number(high,'Latest material interval time from selected first image',first,1e8)
    offset=requested[0].capture.clock_ns
    first,last=offset+int(round(first*1e6)),offset+int(round(last*1e6))
    actual=[]
    for frame in requested:
        end=frame.capture.exposure_ns
        origin=frame.capture.clock_ns
        if end is None:
            duration=None
            state='missing independent exposure duration'
        elif end+origin<=first or origin>=last:
            duration=0
            state='original camera integration does not cover the material interval'
        else:
            duration=max(0,min(last,end+origin)-max(first,origin))
            state='overlap of observed exposure with declared material interval'
        actual.append({'native_camera_frame':frame.key,'placed_start_on_camera_ns':str(origin),
                       'declared_exposure_ns':end,'intersected_observed_ns':duration,'status':state})
    return {'origin_camera_ns':str(offset),'proposed_native_interval_ns':[str(first),str(last)],
            'actual_original_exposure_intersections':actual}


def assess_readout(case, config):
    observations = fit_camera(case, config)
    first, last = observations.measured_height_range
    fit_rows, held_rows = [], []
    for is_held, source, target in ((False, observations.in_fit, fit_rows), (True, observations.held_out, held_rows)):
        for frame in source:
            estimate = observations.direct(frame.row_count)
            error = frame.dead_ms - estimate
            target.append({**frame.public(), 'prior_fit_ms': finite(estimate), 'residual_original_ms': finite(error),
                           'outside_measured_height_interval': not first <= frame.row_count <= last,
                           'holdout_pass': abs(error) <= observations.manual_check if is_held else None})
    classification = 'verified fits' if held_rows and all(row['holdout_pass'] for row in held_rows) else 'check holdout' if held_rows else 'fit only'
    requested = case.intervals(config.get('frames'))
    use_guard=boolean(config.get('readout_apply_conservative_guard',True),'Check measured camera timing with fit guard')
    index = []
    for i, frame in enumerate(requested):
        observed_count, rows = _covered_original_rows(frame)
        following = None if i+1==len(requested) else requested[i+1]
        status=_time_between_measured_frames(frame,following,observations,use_guard)
        qualified_height = first <= frame.roi.height <= last
        busy = observations.guarded(frame.roi.height)
        index.append({'original_frame': frame.key, 'original_time_ns': str(frame.capture.clock_ns),
                      'declared_camera_rows': frame.roi.height, 'rows_with_any_actual_supported_pixel': observed_count,
                      'first_observed_original_row': None if not observed_count else int(rows[0]),
                      'last_observed_original_row': None if not observed_count else int(rows[-1]),
                      'observed_gap_to_next_frame_ms': status['relative_exposure_ms'], 'estimated_readout_with_original_margin_ms': finite(busy),
                      'outside_calibrated_height_interval': not qualified_height,
                      'observed_readout_after_frame':status['status'], 'native_exposure_evidence_for_next_frame':status})
    report = {'timing_model': observations.public(), 'readout_fit_status': classification,
              'held_trial_limit_ms': observations.manual_check, 'fit_observations': fit_rows,
              'unused_independent_observations': held_rows, 'observed_camera_sequence': index,
              'ties_to_observed_exposure_intervals':_exposure_intersections(requested,config)}
    data = {'fit_residual_ms': observations.residuals, 'fit_covariance': observations.spread,
            'original_calibration_heights': np.array([shot.row_count for shot in observations.in_fit]),
            'measured_original_busy_ms': np.array([shot.dead_ms for shot in observations.in_fit])}
    return report, data


def _row_status(frame, region, margin):
    seen = frame.roi.intersect(region.native)
    if seen is None:
        return 0, 0, None, False
    _, _, supported = frame.cropped_view(seen)
    center_y = (region.native.y0 + region.native.y1 - 1) / 2
    rows = frame.roi.y0, frame.roi.y1
    remaining = min(center_y - rows[0], rows[1] - 1 - center_y)
    count = np.count_nonzero(supported)
    return seen.area, int(count), finite(remaining), remaining >= margin


def material_coverage(case, config):
    asked = config.get('regions')
    if asked is None:
        areas = case.regions
    else:
        from .contracts import MaterialRegion
        areas = [MaterialRegion.read(body, case.sensor) for body in list_(asked, 'Material windows', 1, 40)]
    if not areas:
        raise Error('Mark one or more material inspection locations in the original image.')
    unique([region.key for region in areas], 'Original inspection locations')
    frames = case.intervals(config.get('frames'))
    margin = integer(config.get('minimum_material_row_margin_px', 5), 'Safe image border around each material center', 0, 80)
    support_limit = number(config.get('minimum_material_native_fraction', .8), 'Required material native coverage', .001, 1.)
    max_gap = number(config.get('maximum_sampling_gap_ms', 9), 'Maximum claimed observed interval', .000001, 1e8)
    coverage = np.zeros((len(areas), len(frames)))
    matrix_ok = np.zeros_like(coverage, bool)
    result = []
    for i, area in enumerate(areas):
        last = None
        intervals = []
        origs = []
        previous_qualified = False
        for j, frame in enumerate(frames):
            overlap, actual, distance, margins = _row_status(frame, area, margin)
            fraction = actual / area.native.area
            covered = fraction >= support_limit and margins
            coverage[i, j], matrix_ok[i, j] = fraction, covered
            gap = None if last is None else (frame.capture.clock_ns - last) / 1e6
            if gap is not None and previous_qualified and covered and gap <= max_gap:
                intervals.append([frames[j - 1].key, frame.key])
            origs.append({'frame': frame.key, 'time_ns': str(frame.capture.clock_ns), 'possible_overlap_pixels': overlap,
                          'actually_supported_material_pixels': actual, 'observed_material_area_fraction': finite(fraction),
                          'distance_to_camera_row_boundary_px': distance, 'passes_native_coverage_and_margin': covered,
                          'interframe_ms': finite(gap)})
            last, previous_qualified = frame.capture.clock_ns, covered
        result.append({**area.public(), 'observed_material_intervals': intervals, 'native_reads': origs,
                       'full_footprint_qualified': int(matrix_ok[i].sum())})
    return {'region_footprint_reports': result, 'minimum_native_support_fraction': support_limit,
            'original_capture_minimum_row_margin': margin, 'maximum_accepted_adjacent_span_ms': max_gap}, {
                'actual_region_native_support_fraction': coverage, 'qualified_region_footprints': matrix_ok}
