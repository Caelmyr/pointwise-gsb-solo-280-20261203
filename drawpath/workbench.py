"""Connect normal measurement operations to the original workbench and saved receipts."""

from dataclasses import dataclass

from .contracts import Error, finite_json, ident, integer, object_
from .clocks import assess_sync
from .causal_sheet import audit_sheet, build_cuesheet, oblique_margin
from .drift import assess_fixture_drift
from .gauges import gauge_report
from .geometry import fixture_calibration
from .metrology import assess_displacement_witnesses
from .paths import inspect_paths
from .pull_image import inspect_optical_pull
from .quality import assess_texture, sample_segment
from .readout import assess_readout, material_coverage
from .rectification import assess_registration
from .repeatability import assess_repeatability
from .returns import review_next_pull
from .strain import inspect_displacements, inspect_strain
from .trajectory import trajectory_report


@dataclass(frozen=True)
class Operation:
    title: str
    decision: str
    description: str
    inputs: str
    independent: bool = False

    def public(self, key):
        return {'id': key, 'title': self.title, 'decision': self.decision, 'description': self.description,
                'input_kind': self.inputs, 'allows_separate_witness_case': self.independent}


CATALOG = {
    'original': Operation('Native detector read', 'Confirm what the camera actually recorded',
                         'Read a detector site or segment in its original coordinates and check the separate acquisition mask.', 'sample'),
    'fixture': Operation('Fixture scale', 'Check camera geometry against independent stable markers',
                        'Fit the surveyed fixture geometry from original markers and check any independent unused marker.', 'frame'),
    'texture': Operation('Speckle quality', 'Choose physical windows with measurable two-axis texture',
                         'Inspect contrast, local support, weak directions and connected texture islands on the original frame.', 'frame'),
    'motion': Operation('Paired displacement', 'Read material displacement between two observed visits',
                        'Look up supported correlations and inspect their original target coordinates and residual uncertainties.', 'pair'),
    'strain': Operation('Finite strain map', 'Identify extension, rotation and local area change',
                        'Measure finite strain from physical-coordinate derivatives within supported original neighborhoods.', 'pair'),
    'trajectory': Operation('Material trajectories', 'Keep material coordinates and determine where paths have evidence',
                             'Follow original points over time, and retain unavailable and restarted intervals explicitly.', 'timeline'),
    'gauges': Operation('Virtual extensometers', 'Inspect elongation or a missed read across a material line',
                        'Track both ends of each material reference span and compare measured extension and rate.', 'timeline'),
    'path': Operation('Strain and load path', 'Compare loading excursions before using a released part',
                      'Reconstruct local finite strain through measured time. Find the independent load readings bracketing any frame.', 'timeline'),
    'timing': Operation('Camera readout', 'Check the measured limits of recorded camera operation',
                        'Fit original ready edges versus sensor row count and audit actual frame intervals using a held trial.', 'case'),
    'cuesheet': Operation('Value-machine sheet (值机单)', 'Build and causally replay the one-camera junction run sheet',
                          'Calibrate the same camera from its held readout trials, take the real 19000-ADU junction edges and in-situ G1/G2/G3 rows, then replay early-issue versus camera-reserve programs in chronological order.', 'case'),
    'sheetaudit': Operation('Signed sheet return audit (值机复核)', 'Check actual return exposures against the signed commitment',
                            'Verify each return frame real clock, recorded command, cue edge, original rows and mask; measure the same in-situ axial stretch from the front reference; keep unphotographed spikes pending.', 'case'),
    'oblique': Operation('Oblique clamp margin (斜夹余量)', 'Read the real jaw direction and the G2 oblique print transform',
                          'Localize both actual clamp mouths and the four G2 prints on r0/r1, fit the local affine, convert the jaw unit vector to oblique microstrain with conservative error and judge the 13350 line.', 'case'),
    'footprints': Operation('Material view coverage', 'Find each material location with adequate native support',
                             'Compare camera row limits and actual support over time for each required original material location.', 'case'),
    'registration': Operation('Registered source view', 'Compare actual original source coverage after fixture calibration',
                              'Fit both native cameras from surveyed fixture marks and review the overlapping original detector coordinates.', 'pair'),
    'clocks': Operation('Independent clock alignment', 'Verify shared timing from held original synchronization pulses',
                        'Check a common camera and load instrument time base without fitting the held pulse.', 'case'),
    'pull-image': Operation('Photographed pull span', 'Check the independent physically imaged pull mark spacing',
                            'Read the original pull marks and mask from an actual later camera exposure.', 'frame'),
    'repeat': Operation('Repeatability of material strain', 'Compare same-material independent acquisitions',
                        'Pair independent strain readings by the original closely timed stages and retain mismatch or missing support.', 'timeline', independent=True),
    'metrology': Operation('Held displacement witnesses', 'Check held physical motions against independent image correlation',
                           'Compare tracked original marks with declared external positions and measurement uncertainty.', 'pair'),
    'drift': Operation('Fixture drift over time', 'Measure camera motion independently of the stretching material',
                       'Track independently surveyed stationary markers over the camera sequence.', 'timeline'),
    'return': Operation('Independent next pull', 'Review the measured reserve at each material location',
                        'Inspect earlier optical history and independent later material reserve at each matching material location.', 'timeline', independent=True),
}


def operation_schema():
    return [entry.public(key) for key, entry in CATALOG.items()]


def selected_operation(key):
    operation = CATALOG.get(ident(key, 'DrawPath measurement'))
    if operation is None:
        raise Error('Choose an available image measurement.', 404)
    return operation


def _original(case, frame, config):
    if 'column' not in config or 'row' not in config:
        column = frame.roi.x0 + frame.roi.width // 2
        row = frame.roi.y0 + frame.roi.height // 2
    else:
        column = integer(config['column'], 'Original detector column', 0, case.sensor.width - 1)
        row = integer(config['row'], 'Original detector row', 0, case.sensor.height - 1)
    value, state = frame.at(column, row)
    report = {'recorded_camera_observation': frame.info(), 'native_point_xy': [column, row],
              'native_point_mm': finite_json(case.sensor.mm([column, row])), 'original_grayscale_code': value,
              'coverage': state}
    arrays = {}
    settings = config.get('profile')
    if settings is not None:
        trace, arrays = sample_segment(frame, case.sensor, object_(settings, 'Optical line profile'))
        report['optical_original_profile'] = trace
    return report, arrays


def _fixture(case, frame, config):
    if 'held_markers' not in config and case.dictionary.get('independent_fixture_markers'):
        config = {**config, 'held_markers': case.dictionary['independent_fixture_markers']}
    model, report = fixture_calibration(case, frame, config)
    arrays = {'fixture_target_from_native': model.linear, 'fixture_offset': model.offset,
              'original_fixture_residuals_mm': model.residuals, 'kept_original_markers': model.keep}
    return report, arrays


def _pair(case, controls):
    reference = case.frame(controls.get('reference'))
    target = case.frame(controls.get('target', case.most_recent_tracking_observation.key))
    return reference, target


def _using_frame(case, controls):
    return case.frame(controls.get('frame'))


def calculate(method, case, raw=None, independent=None):
    operation = selected_operation(method)
    settings = {} if raw is None else object_(raw, 'DrawPath measurement settings')
    if independent is not None and not operation.independent:
        raise Error('Only independent next-pull review uses a separate original study.')
    if method == 'original':
        report, arrays = _original(case, _using_frame(case, settings), settings)
    elif method == 'fixture':
        report, arrays = _fixture(case, _using_frame(case, settings), settings)
    elif method == 'texture':
        report, arrays = assess_texture(_using_frame(case, settings), case.sensor, settings)
    elif method == 'motion':
        report, arrays = inspect_displacements(case.sensor, *_pair(case, settings), settings)
    elif method == 'strain':
        report, arrays = inspect_strain(case.sensor, *_pair(case, settings), settings)
    elif method == 'trajectory':
        report, arrays = trajectory_report(case, settings)
    elif method == 'gauges':
        report, arrays = gauge_report(case, settings)
    elif method == 'path':
        report, arrays = inspect_paths(case, settings)
    elif method == 'timing':
        report, arrays = assess_readout(case, settings)
    elif method == 'cuesheet':
        report, arrays = build_cuesheet(case, settings)
    elif method == 'sheetaudit':
        report, arrays = audit_sheet(case, settings)
    elif method == 'oblique':
        report, arrays = oblique_margin(case, settings)
    elif method == 'footprints':
        report, arrays = material_coverage(case, settings)
    elif method == 'registration':
        report, arrays = assess_registration(case, *_pair(case, settings), settings)
    elif method == 'clocks':
        _, report, residuals = assess_sync(case, settings)
        arrays = {'independent_sync_residual_ns': residuals}
    elif method == 'pull-image':
        frame = _using_frame(case, settings)
        if frame.capture.role != 'independent pull':
            raise Error('Choose an independently acquired pull-witness exposure from the camera frame selector.')
        report, arrays = inspect_optical_pull(case, frame, settings)
    elif method == 'repeat':
        report, arrays = assess_repeatability(case, independent, settings)
    elif method == 'metrology':
        report, arrays = assess_displacement_witnesses(case, *_pair(case, settings), settings)
    elif method == 'drift':
        report, arrays = assess_fixture_drift(case, settings)
    else:
        report, arrays = review_next_pull(case, settings, independent)
    source_ids = {'study': case.key, 'source_archive_sha256': case.version,
                  'independent_study': None if independent is None else independent.key,
                  'independent_archive_sha256': None if independent is None else independent.version,
                  'synthetic': case.simulated or (independent.simulated if independent is not None else False)}
    return {'measurement': operation.public(method), 'sources': source_ids, 'settings': settings,
            'observations': finite_json(report)}, arrays


def start_settings(case):
    origin = case.reference
    final = case.most_recent_tracking_observation
    normal_regions = [row.public() for row in case.regions]
    center_x = case.sensor.width // 2
    center_y = case.sensor.height // 2
    box = case.sensor.bounds
    inspection = [max(box.x0, 18), max(box.y0, 17), min(box.x1, box.width - 18), min(box.y1, box.height - 13)]
    if inspection[2] - inspection[0] < 15 or inspection[3] - inspection[1] < 15:
        inspection = box.public()
    track_points = [[box.x0 + case.sensor.width * .3, center_y], [box.x0 + case.sensor.width * .5, center_y],
                    [box.x0 + case.sensor.width * .7, center_y]]
    core = {'reference': origin.key, 'target': final.key, 'window': inspection,
            'search_radius_px': 13, 'subset_radius_px': 6, 'spacing_px': 20}
    time = {'reference': origin.key, 'continuity_gap_ms': 42.}
    pull = next((entry for entry in case.timeline if entry.capture.role == 'independent pull'), None)
    return {
        'original': {'frame': origin.key, 'column': center_x, 'row': center_y,
                     'profile': {'from': [8, center_y], 'to': [case.sensor.width - 9, center_y], 'samples': min(80, case.sensor.width)}},
        'fixture': {'frame': origin.key, 'fixture_form': 'affine', 'fixture_tolerance_mm': .13},
        'texture': {'frame': origin.key, 'window': inspection, 'radius_px': 5},
        'motion': core,
        'strain': {**core, 'neighbor_radius_mm': 3.65, 'minimum_neighbors': 4,
                   'material_lines': [{'id': 'Central-line', 'from': [inspection[0]+10,center_y], 'to': [inspection[2]-10,center_y]}] if inspection[2]-inspection[0]>22 else []},
        'trajectory': {**time, 'points': track_points},
        'gauges': time,
        'path': {**time, 'minimum_region_subsets': 4, 'sample_grid_side': 3,
                 'derive_clock_from_actual_common_pulses': case.asset('sync') is not None},
        'timing': {},
        'cuesheet': {'maximum_readout_holdout_residual_ms': .060,
                     'extra_readout_margin_ms': .03, 'cue_threshold_adu': 19000, 'sample_rows': 31,
                     'clock_verify_limit_ms': .15, 'selected_policy': 'recommended',
                     'reserve_capture_stations': ['G2', 'G3']},
        'sheetaudit': {'measurement_line_strain': .103, 'minimum_material_window_support': .90,
                       'dic_radius_px': 7, 'dic_search_radius_px': 26, 'dic_minimum_score': .60,
                       'dic_column_start': 56, 'dic_column_end': 206, 'dic_column_step': 10,
                       'dic_row_offsets': [-4, -2, 0, 2, 4]},
        'oblique': {'jaw_guides': [[81, 50], [198, 171]],
                    'g2_print_guides_r0': [[48, 53], [258, 53], [48, 194], [128, 214]],
                    'marker_error_px': .04, 'minimum_oblique_microstrain': 13350,
                    'monte_carlo_iterations': 4000, 'monte_carlo_seed': 2806},
        'footprints': {'regions': normal_regions, 'maximum_sampling_gap_ms': 42},
        'registration': {**core, 'readouts': [[center_x,center_y]]},
        'clocks': {},
        'pull-image': {'frame': origin.key if pull is None else pull.key},
        'repeat': {**time, 'maximum_matched_time_difference_ms': 3.7},
        'metrology': {**core, 'required_displacement_error_mm': .15},
        'drift': {**time, 'maximum_fixture_projection_change_mm': .15},
        'return': {**time, 'prior_axial_strain_limit': .052, 'minimum_next_pull_reserve_microstrain': 13350,
                   'require_independent_optical_pull_witness': pull is not None and bool(case.dictionary.get('optical_pull_spans'))},
    }
