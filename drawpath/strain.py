"""Finite material strain and displacement from supported correlated native subsets."""

from collections import Counter
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from .contracts import Error, boolean, finite, integer, list_, matrix, number, object_, point, vector
from .correlation import Correlator, MatchOptions, measured_displacements, reference_points
from .geometry import declared_coordinate_transform


def _orientation(axis):
    axis = np.array(axis, dtype=float)
    norm = float(np.linalg.norm(axis))
    if norm <= 1e-8:
        raise Error('The material direction should have a nonzero vector.')
    axis /= norm
    return axis, np.array([-axis[1], axis[0]])


def _rotation(deformation):
    u, spectrum, v = np.linalg.svd(deformation)
    return u @ v, spectrum


def strain_state(deformation, axis):
    det = float(np.linalg.det(deformation))
    if det <= .03:
        raise Error('Measured affine material patch is singular or inverted.')
    second = deformation.T @ deformation
    greens = .5 * (second - np.eye(2))
    eig, direction = np.linalg.eigh(second)
    if eig[0] <= 0:
        raise Error('The measured local strain tensor is not positive definite.')
    lengths = np.sqrt(eig)
    nominal, perpendicular = _orientation(axis)
    angle = float(np.degrees(np.arctan2(direction[1, 1], direction[0, 1])) % 180)
    if np.ptp(lengths) < .0005:
        angle = np.nan
    rotation, _ = _rotation(deformation)
    signed_rotation = float(np.degrees(np.arctan2(rotation[1, 0], rotation[0, 0])))
    return {'strain_tensor': greens, 'deformation_gradient': deformation, 'principal_engineering_strains': lengths[::-1] - 1,
            'principal_log_strains': np.log(lengths[::-1]), 'major_principal_orientation_deg': angle,
            'area_factor': det, 'rotation_deg': signed_rotation,
            'axial_engineering_strain': np.linalg.norm(deformation @ nominal) - 1,
            'transverse_engineering_strain': np.linalg.norm(deformation @ perpendicular) - 1,
            'engineering_shear_from_green': 2 * float(nominal @ greens @ perpendicular)}


@dataclass
class PointFamily:
    anchors_px: np.ndarray
    targets_px: np.ndarray
    initial_mm: np.ndarray
    target_mm: np.ndarray
    weights: np.ndarray
    matched: np.ndarray
    correspondence: list
    initial_transform: tuple
    target_transform: tuple

    @property
    def displacement(self):
        return self.target_mm - self.initial_mm


def _target_map(sensor, config, source):
    target = config.get('target_native_to_material')
    if target is None:
        return source
    return declared_coordinate_transform(sensor, {'native_to_material': target})


def build_family(sensor, original, current, config, references=None, predictions=None):
    if original.key == current.key:
        raise Error('Select different original exposures for a displacement comparison.')
    params = MatchOptions.read(config)
    if references is None:
        references = reference_points(config, sensor, params.radius)
    if predictions is None and config.get('prediction_offset') is not None:
        prediction = point(config.get('prediction_offset'), 'Expected target offset in original pixels')
        predictions = [tuple(np.add(start, prediction)) for start in references]
    initial = declared_coordinate_transform(sensor, config)
    returned = _target_map(sensor, config, initial)
    correlator = Correlator(original, current, sensor, params)
    matches = measured_displacements(correlator, references, predictions)
    tracks = np.array([match.destination if match.valid else (np.nan, np.nan) for match in matches])
    positions = np.array(references)
    position_mm = positions @ initial[0].T + initial[1]
    checked_mm = tracks @ returned[0].T + returned[1]
    valid = np.array([candidate.valid for candidate in matches], dtype=bool)
    weights = np.array([0 if not match.valid else (max(.1, match.score) ** 3 * match.support) for match in matches])
    return PointFamily(positions, tracks, position_mm, checked_mm, weights, valid, matches, initial, returned), params


def inspect_displacements(sensor, original, current, config):
    points, parameters = build_family(sensor, original, current, config)
    counts = Counter(read.code for read in points.correspondence)
    raw = []
    for index, match in enumerate(points.correspondence):
        row = {**match.public(), 'point_number': index, 'reference_mm': vector(points.initial_mm[index]),
               'observed_target_mm': vector(points.target_mm[index]), 'material_displacement_mm': vector(points.displacement[index])}
        raw.append(row)
    valid = points.matched
    paired = points.displacement[valid]
    med = np.median(paired, axis=0) if len(paired) else np.full(2, np.nan)
    magnitude = np.linalg.norm(paired, axis=1)
    summary = {'original': original.ref(), 'target': current.ref(), 'quality_parameters': parameters.public(),
               'directly_observed_points': int(np.count_nonzero(valid)), 'intended_subsets': int(len(valid)),
               'reasons': dict(counts), 'median_material_displacement_mm': vector(med),
               'maximum_measured_displacement_mm': None if not len(magnitude) else finite(magnitude.max()),
               'correspondence': raw}
    arrays = {'reference_sensor_xy': points.anchors_px, 'target_sensor_xy': points.targets_px,
              'reference_material_xy_mm': points.initial_mm, 'target_material_xy_mm': points.target_mm,
              'material_displacement_mm': points.displacement, 'known_original_material_positions': valid,
              'correlation_confidence_weights': points.weights}
    return summary, arrays


def _path_visible(mask, start, end):
    samples = max(2, int(np.ceil(np.linalg.norm(end - start))) + 1)
    points = np.rint(np.linspace(start, end, samples)).astype(int)
    x, y = points.T
    return bool((np.all(x >= 0) and np.all(y >= 0) and np.all(x < mask.shape[1]) and
                 np.all(y < mask.shape[0]) and np.all(mask[y, x])))


def _component_owners(sensor, points, boundaries):
    if not boundaries:
        return np.zeros(len(points), dtype=int)
    area = [sensor.window(value, 'Separated material window', 4) for value in list_(boundaries, 'Separated material windows', 1, 28)]
    result = np.full(len(points), -1)
    for index, (x, y) in enumerate(points):
        winners = [group for group, box in enumerate(area) if box.contains(x, y)]
        if len(winners) > 1:
            raise Error('Separated material windows overlap at a tracked original location.')
        if winners:
            result[index] = winners[0]
    return result


def local_gradient(base_mm, current_mm, weights, robust=True):
    base_mm, current_mm = np.asarray(base_mm), np.asarray(current_mm)
    w = np.asarray(weights, dtype=float).copy()
    if len(base_mm) < 3 or any(not np.isfinite(array).all() for array in (base_mm, current_mm, w)) or not (w > 0).any():
        return None, None, 'insufficient measured material neighborhood'
    prior = w.copy()
    for _ in range(4 if robust else 1):
        p = np.average(base_mm, axis=0, weights=w)
        q = np.average(current_mm, axis=0, weights=w)
        delta_from = base_mm - p
        delta_to = current_mm - q
        sqrt_weights = np.sqrt(w[:, None])
        linear, _, rank, singular = np.linalg.lstsq(delta_from * sqrt_weights, delta_to * sqrt_weights, rcond=None)
        if rank < 2 or singular[-1] < 1e-7 or singular[0] / singular[-1] > 80:
            return None, None, 'material neighborhood is effectively one-dimensional'
        measured = delta_from @ linear - delta_to
        residual = np.linalg.norm(measured, axis=1)
        scale = max(1e-7, float(np.median(residual)))
        w = prior * np.minimum(1.0, 2.7 * scale / np.maximum(residual, 1e-8))
    rms = float(np.sqrt(np.average(residual ** 2, weights=w)))
    return linear.T, rms, 'estimated from directly correlated neighborhoods'


def _fit_neighborhoods(reference, target, sensor, family, settings):
    wanted = integer(settings.get('minimum_neighbors', 6), 'Minimum supported local points', 3, 33)
    cap_radius = number(settings.get('neighbor_radius_mm', 3.25), 'Physical derivative radius in mm', .001, 1000)
    limit_noise = number(settings.get('max_local_residual_mm', .09), 'Maximum local fit residual in mm', .000001, 1000)
    respect_cover = boolean(settings.get('no_mask_crossing', True), 'Do not form derivatives across a native mask gap')
    axis = point(settings.get('material_axis', [1, 0]), 'Physical material strain axis')
    robust = boolean(settings.get('robust_local_fit', True), 'Allow robust within-patch fitting')
    owner = _component_owners(sensor, family.anchors_px, settings.get('separated_regions'))
    tree = cKDTree(family.initial_mm)
    all_neighbors = tree.query_ball_point(family.initial_mm, cap_radius)
    _, original_support = reference.sensor_arrays(sensor)
    _, current_support = target.sensor_arrays(sensor)
    for i, neighbors in enumerate(all_neighbors):
        if not family.matched[i]:
            yield None, None, 'center motion lacks a supported original', []
            continue
        eligible = []
        for j in neighbors:
            if not family.matched[j] or owner[i] < 0 or owner[i] != owner[j]:
                continue
            if respect_cover and not (_path_visible(original_support, family.anchors_px[i], family.anchors_px[j]) and
                                      _path_visible(current_support, family.targets_px[i], family.targets_px[j])):
                continue
            eligible.append(j)
        if len(eligible) < wanted:
            yield None, None, 'not enough directly measured neighbors within the same supported patch', eligible
            continue
        separation = np.linalg.norm(family.initial_mm[eligible] - family.initial_mm[i], axis=1)
        weights = family.weights[eligible] * np.exp(-1.5 * (separation / cap_radius) ** 2)
        deform, error, status = local_gradient(family.initial_mm[eligible], family.target_mm[eligible], weights, robust)
        if deform is None:
            yield None, None, status, eligible
            continue
        if error > limit_noise:
            yield None, error, 'low consistency at the configured material scale', eligible
            continue
        try:
            chosen = strain_state(deform, axis)
        except Error as failure:
            yield None, error, str(failure), eligible
            continue
        yield chosen, error, status, eligible


def _strain_summaries(rows):
    if not rows:
        return {'measured_patch_count': 0, 'axial_strain_p10_median_p90': [None] * 3,
                'area_factor_p10_median_p90': [None] * 3, 'rotation_deg_p10_median_p90': [None] * 3}
    return {'measured_patch_count': len(rows),
            'axial_strain_p10_median_p90': vector(np.percentile([value['axial_engineering_strain'] for value in rows], [10, 50, 90])),
            'area_factor_p10_median_p90': vector(np.percentile([value['area_factor'] for value in rows], [10, 50, 90])),
            'rotation_deg_p10_median_p90': vector(np.percentile([value['rotation_deg'] for value in rows], [10, 50, 90]))}


def _strain_values(row):
    return {'green_lagrange': matrix(row['strain_tensor']), 'F': matrix(row['deformation_gradient']),
            'principal_engineering_strains': vector(row['principal_engineering_strains']),
            'principal_log_strains': vector(row['principal_log_strains']),
            **{key: finite(row[key]) for key in ('axial_engineering_strain', 'transverse_engineering_strain',
                                                 'engineering_shear_from_green', 'major_principal_orientation_deg',
                                                 'area_factor', 'rotation_deg')}}


def inspect_strain(sensor, original, target, options):
    family, controls = build_family(sensor, original, target, options)
    rows = list(_fit_neighborhoods(original, target, sensor, family, options))
    matched_rows = [entry[0] for entry in rows if entry[0] is not None]
    counts = Counter(row[2] for row in rows)
    report = []
    for idx, (cell, residual, status, neighbors) in enumerate(rows):
        report.append({'number': idx, 'reference_original_xy': vector(family.anchors_px[idx]),
                       'current_original_xy': vector(family.targets_px[idx]), 'reference_physical_xy_mm': vector(family.initial_mm[idx]),
                       'status': status, 'root_mean_squared_local_residual_mm': finite(residual),
                       'neighbor_original_numbers': neighbors, 'local_strain': None if cell is None else _strain_values(cell)})
    tensors = np.stack([entry[0]['strain_tensor'] if entry[0] is not None else np.full((2, 2), np.nan) for entry in rows])
    def_gradient = np.stack([entry[0]['deformation_gradient'] if entry[0] is not None else np.full((2, 2), np.nan) for entry in rows])
    measures = {key: np.array([cell[0][key] if cell[0] is not None else np.nan for cell in rows]) for key in
                ('axial_engineering_strain', 'area_factor', 'rotation_deg', 'major_principal_orientation_deg')}
    values = {'original': original.ref(), 'current': target.ref(), 'patches': report, 'reasons': dict(counts),
              'physical_statistics': _strain_summaries(matched_rows), 'correlation': controls.public(),
              'reference_calibration_linear': matrix(family.initial_transform[0]), 'reference_calibration_origin': vector(family.initial_transform[1]),
              'target_calibration_linear': matrix(family.target_transform[0]), 'target_calibration_origin': vector(family.target_transform[1])}
    arrays = {'green_lagrange_tensor': tensors, 'deformation_gradient': def_gradient,
              'material_sensor_xy': family.anchors_px, 'reobserved_sensor_xy': family.targets_px,
              'material_xy_mm': family.initial_mm, 'support': np.array([entry[0] is not None for entry in rows]), **measures}
    if boolean(options.get('inspect_material_faces', True), 'Inspect measured material faces'):
        from .mesh import measured_faces
        if len(family.anchors_px) >= 4:
            values['observed_surface'], surface_arrays = measured_faces(sensor, original, target, family, options)
            arrays.update(surface_arrays)
    return values, arrays
