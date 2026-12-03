"""Project an independently surveyed target observation back onto the original fixture grid."""

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from .contracts import Error, boolean, finite, integer, list_, matrix, number, object_, point, vector
from .geometry import fixture_calibration


@dataclass
class CalibrationPair:
    reference: object
    current: object
    initial_fit: object
    later_fit: object
    initial_report: dict
    later_report: dict

    @property
    def mapping(self):
        j1, j2 = self.initial_fit.linear, self.later_fit.linear
        matrix = np.linalg.solve(j2, j1)
        offset = np.linalg.solve(j2, self.initial_fit.offset - self.later_fit.offset)
        return matrix, offset

    def into_current(self, original):
        matrix, offset = self.mapping
        return np.asarray(original) @ matrix.T + offset

    def public(self):
        operator, translation = self.mapping
        return {'original_reference_calibration': self.initial_report,
                'target_native_calibration': self.later_report, 'target_from_reference_sensor_jacobian': matrix(operator),
                'target_from_reference_origin_pixels': vector(translation),
                'measured_fixture_displacement_mm': vector(self.later_fit.offset - self.initial_fit.offset)}


def _separate_input(case, frame, controls, side):
    specific = controls.get(f'{side}_fixture')
    if specific is not None:
        return object_(specific, f'{side} fixture observations')
    archived = object_(case.dictionary.get('fixture_positions_per_frame', {}), 'Archived independent fixture positions')
    if frame.key in archived:
        return object_(archived[frame.key], 'Original frame-specific fixture positions')
    basic = {k: v for k,v in controls.items() if k in ('markers','held_markers','fixture_form','fixture_tolerance_mm','marker_radius_px',
                                                        'marker_minimum_brightness_fraction','robust_fit','exclude_marker_residual_mm')}
    if 'held_markers' not in basic and case.dictionary.get('independent_fixture_markers'):
        basic['held_markers'] = case.dictionary['independent_fixture_markers']
    return basic


def fit_pair(case, reference, current, controls):
    if reference.key == current.key:
        raise Error('Select an independent target camera exposure for registration.')
    source_config = _separate_input(case, reference, controls, 'reference')
    target_config = _separate_input(case, current, controls, 'target')
    a, source_report = fixture_calibration(case, reference, source_config)
    b, target_report = fixture_calibration(case, current, target_config)
    declared = boolean(controls.get('application_requires_independent_check', True), 'Require original held markers')
    if declared and any(obs['status'] != 'calibrated' for obs in [source_report, target_report]):
        raise Error('Reference and target require accepted independent marker checks before projecting measurement samples.')
    if any(obs['status'] == 'reject' for obs in [source_report, target_report]):
        raise Error('An independent fixture marker invalidates the current physical projection.')
    return CalibrationPair(reference,current,a,b,source_report,target_report)


def _bilinear(values, valid, xy, margin):
    x, y = xy.T
    origin_x = np.floor(x).astype(int)
    origin_y = np.floor(y).astype(int)
    fx = x - origin_x
    fy = y - origin_y
    result = np.zeros(len(x), dtype=float)
    present = np.zeros(len(x), dtype=float)
    sample_points = np.full((len(x),4,2), -1, dtype=int)
    for i,(dk_x,dk_y,scale) in enumerate(((0,0,(1-fx)*(1-fy)), (1,0,fx*(1-fy)), (0,1,(1-fx)*fy), (1,1,fx*fy))):
        ax, ay = origin_x+dk_x, origin_y+dk_y
        selected = ((ax>=0)&(ay>=0)&(ax<values.shape[1])&(ay<values.shape[0])&(scale>margin))
        choice = np.flatnonzero(selected)
        peer = choice[valid[ay[choice],ax[choice]]]
        sample_points[peer,i] = np.column_stack((ax[peer],ay[peer]))
        result[peer] += values[ay[peer],ax[peer]]*scale[peer]
        present[peer] += scale[peer]
    return result, present, sample_points


def projected_roi(case, pair, window, options):
    yy, xx = np.mgrid[window.y0:window.y1, window.x0:window.x1]
    sites = np.column_stack((xx.ravel(), yy.ravel()))
    target_sites = pair.into_current(sites)
    other, support = pair.current.sensor_arrays(case.sensor)
    reference, source_support = pair.reference.sensor_arrays(case.sensor)
    regard = number(options.get('minimum_bilinear_support', .999), 'Required original interpolation weight', .65, 1.)
    sum_intensity, native_coverage, positions = _bilinear(other,support,target_sites,1e-9)
    available = native_coverage >= regard - 1e-9
    projected = np.full(len(sites),np.nan)
    projected[available] = sum_intensity[available]/native_coverage[available]
    reference_values = window.read_values(reference).astype(float)
    covered_source = window.read_values(source_support)
    comparison = available.reshape(window.shape) & covered_source
    difference = reference_values - projected.reshape(window.shape)
    difference[~comparison] = np.nan
    return {'fixture_original': reference_values, 'projected_target': projected.reshape(window.shape), 'shared_native_qualification': comparison,
            'projected_weight_observed': native_coverage.reshape(window.shape), 'target_source_sensor_xy': target_sites.reshape((*window.shape,2)),
            'source_reference_native_xy': sites.reshape((*window.shape,2)), 'target_original_support_neighbours': positions.reshape((*window.shape,4,2)),
            'reference_minus_target': difference}


def _difference_histogram(array):
    selected = array[np.isfinite(array)]
    if not len(selected):
        return [], [None,None,None]
    hist,bounds=np.histogram(selected,bins=18,range=(-1,1))
    return [{'from':finite(lo),'until':finite(hi),'native_values':int(n)} for lo,hi,n in zip(bounds[:-1],bounds[1:],hist)], vector(np.percentile(selected,[5,50,95]))


def _window_observations(raw, physical_grid, target_xy, selected):
    observations=[]
    for row in raw:
        original=point(row,'Reprojection native observation')
        if not physical_grid.contains(*original):
            observations.append({'original_xy':vector(original),'paired_source_xy':None,'status':'outside proposed projection window'})
            continue
        x,y=int(round(original[0]))-physical_grid.x0,int(round(original[1]))-physical_grid.y0
        if y>=physical_grid.height or x>=physical_grid.width:
            observations.append({'original_xy':vector(original),'paired_source_xy':None,'status':'outside proposed projection window'})
            continue
        if selected[y,x]:
            observations.append({'original_xy':vector(original),'paired_source_xy':vector(target_xy[y,x]),'status':'paired original evidence'})
        else:
            observations.append({'original_xy':vector(original),'paired_source_xy':vector(target_xy[y,x]),'status':'target interpolation or reference lacks native support'})
    return observations


def assess_registration(case, reference, current, controls):
    pair = fit_pair(case,reference,current,controls)
    window=case.sensor.window(controls.get('window'),'Fixture reprojection support window')
    data=projected_roi(case,pair,window,controls)
    good=data['shared_native_qualification']
    residual=data['reference_minus_target']
    histogram,levels=_difference_histogram(residual)
    native_rows=[]
    for index,line in enumerate(good):
        native_rows.append({'original_row':index+window.y0,'paired_x_count':int(np.count_nonzero(line)),
                           'middle_absolute_brightness_difference':None if not line.any() else finite(float(np.median(abs(residual[index,line]))) )})
    specimens=list_(controls.get('readouts',[]),'Reprojection witness locations',0,120)
    witnesses=_window_observations(specimens,window,data['target_source_sensor_xy'],good)
    panel={'source_camera_exposure':reference.ref(),'target_camera_exposure':current.ref(),'source_projection_window_xyxy':window.public(),
           'fixture':pair.public(),'paired_native_pixel_count':int(np.count_nonzero(good)),
           'paired_original_fraction':finite(np.mean(good)), 'native_difference_percentiles_5_50_95':levels,
           'normalized_brightness_residual_bins':histogram,'physical_sample_source_lookups':witnesses,
           'coverage_by_original_row':native_rows}
    return panel,data
