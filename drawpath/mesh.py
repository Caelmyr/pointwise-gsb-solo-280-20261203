"""Build the physically observed material surface from supported strain triangles."""

from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np
from scipy.spatial import Delaunay, QhullError

from .contracts import Error, boolean, finite, integer, list_, number, point, vector
from .strain import _component_owners, _path_visible, strain_state


@dataclass
class Triangle:
    corners: tuple
    label: str
    reference_area: float | None
    deformed_area: float | None = None
    axial: float | None = None
    rotation: float | None = None
    aspect: float | None = None
    major: float | None = None

    @property
    def usable(self):
        return self.label == 'supported material face'

    def render(self, point_family):
        nodes = list(self.corners)
        return {'reference_vertices': nodes, 'native_reference_xy': [vector(point_family.anchors_px[i]) for i in nodes],
                'native_target_xy': [vector(point_family.targets_px[i]) for i in nodes],
                'status': self.label, 'reference_physical_area_mm2': finite(self.reference_area),
                'deformed_physical_area_mm2': finite(self.deformed_area), 'triangle_aspect': finite(self.aspect),
                'axial_engineering_strain': finite(self.axial), 'material_rotation_deg': finite(self.rotation),
                'primary_engineering_strain': finite(self.major), 'units': 'millimeters and dimensionless strain'}


def _source_rows(family, minimum):
    if len(family.initial_mm) < minimum:
        raise Error(f'Observed material mesh requires at least {minimum} independently placed original subsets.')
    try:
        return np.asarray(Delaunay(family.initial_mm).simplices, dtype=int)
    except QhullError as failure:
        raise Error('Original material points are collinear or numerically degenerate.') from failure


def _shape(points):
    steps = np.stack([points[1] - points[0], points[2] - points[0]], axis=1)
    signed = np.linalg.det(steps) / 2
    segments = np.linalg.norm(points - np.roll(points, 1, axis=0), axis=1)
    aspect = float(np.max(segments) ** 2 / max(1e-20, abs(2 * signed)))
    return steps, float(signed), aspect, segments


def _native_coverage(mask, xy):
    border = [_path_visible(mask, xy[i], xy[(i + 1) % 3]) for i in range(3)]
    if not all(border):
        return 0.
    mins = np.maximum(0, np.floor(np.min(xy, axis=0)).astype(int))
    maxs = np.minimum(np.array(mask.shape[::-1]) - 1, np.ceil(np.max(xy, axis=0)).astype(int))
    region = mask[mins[1]:maxs[1] + 1, mins[0]:maxs[0] + 1]
    if not region.size:
        return 0.
    yy, xx = np.indices(region.shape)
    sample = np.column_stack((xx.ravel() + mins[0], yy.ravel() + mins[1])).astype(float)
    base = np.column_stack((xy[1] - xy[0], xy[2] - xy[0]))
    if abs(np.linalg.det(base)) <= 1e-8:
        return 0.
    barycentric = np.linalg.solve(base, (sample-xy[0]).T).T
    inside = np.all(barycentric >= -1e-7, axis=1) & (np.sum(barycentric, axis=1) <= 1.0000001)
    if not inside.any():
        return 0.
    return float(np.mean(region.ravel()[inside]))


def _measure(face, family, limit, original, returned, axis, boundary):
    vertices = tuple(map(int, face))
    old = family.initial_mm[list(vertices)]
    change, signed, shape, lengths = _shape(old)
    available = abs(signed)
    if available < limit['minimum_area'] or shape > limit['maximum_aspect']:
        return Triangle(vertices, 'original triangle too small or narrow', available, aspect=shape)
    if np.max(lengths) > limit['largest_side_mm']:
        return Triangle(vertices, 'original side exceeds measured material neighborhood', available, aspect=shape)
    if not family.matched[list(vertices)].all():
        return Triangle(vertices, 'missing one or more original target vertices', available, aspect=shape)
    associated = boundary[list(vertices)]
    if associated[0] < 0 or not np.all(associated == associated[0]):
        return Triangle(vertices, 'triangle crosses a declared material separation', available, aspect=shape)
    new = family.target_mm[list(vertices)]
    moved, observed_area, _, _ = _shape(new)
    if signed * observed_area <= 0:
        return Triangle(vertices, 'material triangle inverts in the observed target', available, abs(observed_area), aspect=shape)
    measurement = moved @ np.linalg.inv(change)
    if limit['honor_mask']:
        source_fraction = _native_coverage(original, family.anchors_px[list(vertices)])
        current_fraction = _native_coverage(returned, family.targets_px[list(vertices)])
        if min(source_fraction, current_fraction) < limit['minimum_triangle_support']:
            return Triangle(vertices, 'original camera mask removes part of this material face', available, abs(observed_area), aspect=shape)
    try:
        physical = strain_state(measurement, axis)
    except Error as failure:
        return Triangle(vertices, str(failure), available, abs(observed_area), aspect=shape)
    return Triangle(vertices, 'supported material face', available, abs(observed_area), physical['axial_engineering_strain'],
                    physical['rotation_deg'], shape, float(physical['principal_engineering_strains'][0]))


def _boundary_components(measured):
    edges = Counter()
    for face in measured:
        nodes = face.corners
        for index in range(3):
            edges[tuple(sorted((nodes[index], nodes[(index + 1) % 3])))] += 1
    exclusive = [edge for edge, occurrence in edges.items() if occurrence == 1]
    adjacent = defaultdict(list)
    for low, high in exclusive:
        adjacent[low].append(high)
        adjacent[high].append(low)
    unseen = set(adjacent)
    parts = []
    while unseen:
        first = min(unseen)
        queue = [first]
        seen = set()
        while queue:
            current = queue.pop()
            if current not in unseen:
                continue
            seen.add(current)
            unseen.remove(current)
            queue.extend(other for other in adjacent[current] if other in unseen)
        spans = sorted(edge for edge in exclusive if edge[0] in seen)
        parts.append((seen, spans, all(len(adjacent[i]) == 2 for i in seen)))
    return parts


def _physical_perimeter(parts, family):
    result = []
    for identities, spans, closed in parts:
        old = np.array([np.linalg.norm(family.initial_mm[a] - family.initial_mm[b]) for a,b in spans])
        new = np.array([np.linalg.norm(family.target_mm[a] - family.target_mm[b]) for a,b in spans])
        index = sorted(identities)
        result.append({'qualifying_boundary_points': index, 'edges': [list(edge) for edge in spans],
                       'closed_observed_face_boundary': closed, 'reference_boundary_mm': finite(old.sum()),
                       'target_boundary_mm': finite(new.sum()), 'observed_boundary_extension': finite(new.sum()/old.sum()-1)})
    return sorted(result, key=lambda row: row['reference_boundary_mm'], reverse=True)


def _weighted_choice(values, weights, pct):
    if not len(values):
        return None
    order = np.argsort(values)
    values, weights = np.array(values)[order], np.array(weights)[order]
    cumulative = np.cumsum(weights)
    return finite(values[np.searchsorted(cumulative, cumulative[-1] * pct, side='left')])


def _zones(measured, limits):
    if not measured:
        return []
    split = sorted(set(limits))
    points = np.array([face.axial for face in measured])
    weights = np.array([face.reference_area for face in measured])
    bins = np.digitize(points, split)
    areas = np.bincount(bins, weights=weights, minlength=len(split) + 1)
    counts = np.bincount(bins, minlength=len(split) + 1)
    boundaries = [None, *split, None]
    return [{'strain_bin_range': [boundaries[i], boundaries[i+1]], 'supported_original_faces': int(counts[i]),
             'original_material_area_mm2': finite(areas[i]), 'fraction_of_supported_area': finite(areas[i]/areas.sum())}
            for i in range(len(areas))]


def measured_faces(sensor, frame, target, family, options):
    axis = point(options.get('material_axis', [1,0]), 'Strain map physical axis')
    limit = {'largest_side_mm': number(options.get('maximum_mesh_edge_mm', 5), 'Longest physical surface edge', .01, 1000),
             'maximum_aspect': number(options.get('maximum_face_aspect', 13), 'Maximum original face aspect', 1.153, 500),
             'minimum_area': number(options.get('minimum_face_area_mm2', .001), 'Minimum measurable physical face area', 1e-8, 10000),
             'minimum_triangle_support': number(options.get('minimum_face_coverage', .99), 'Observed original triangle supports', .55, 1.),
             'honor_mask': boolean(options.get('no_mask_crossing', True), 'Live support in each mesh face')}
    strain_bands = [number(v, 'Physical mesh strain boundary', -1, 100) for v in
                    list_(options.get('strain_area_bounds', [-.025, 0, .025, .07]), 'Physical mesh strain bands', 1, 35)]
    row_indices = _source_rows(family, 4)
    cap = integer(options.get('maximum_mesh_faces', 1600), 'Maximum explicit mesh faces', 1, 3300)
    if len(row_indices) > cap:
        raise Error('Decrease the material area or increase the sampling pitch to load the physical mesh.')
    ownership = _component_owners(sensor, family.anchors_px, options.get('separated_regions'))
    _, s1 = frame.sensor_arrays(sensor)
    _, s2 = target.sensor_arrays(sensor)
    shapes = [_measure(row, family, limit, s1, s2, axis, ownership) for row in row_indices]
    good = [face for face in shapes if face.usable]
    reasons = dict(Counter(face.label for face in shapes))
    if not good:
        boundary = []
        original = actual = 0
        axial_quantiles = [None] * 3
    else:
        boundary = _physical_perimeter(_boundary_components(good), family)
        original = float(sum(face.reference_area for face in good))
        actual = float(sum(face.deformed_area for face in good))
        axial = [face.axial for face in good]
        surface_areas = [face.reference_area for face in good]
        axial_quantiles = [_weighted_choice(axial, surface_areas, p) for p in (.1, .5, .9)]
    original_extent = sum(face.reference_area or 0 for face in shapes)
    report = {'status': 'measured material surface' if good else 'no supported material faces',
              'available_reference_sample_hull_mm2': finite(original_extent), 'supported_reference_surface_mm2': finite(original),
              'physically_tracked_target_area_mm2': finite(actual), 'fraction_of_original_hull_supported': None if not original_extent else finite(original/original_extent),
              'material_extension_area_change': None if not original else finite(actual/original-1),
              'area_weighted_axial_strain_p10_p50_p90': axial_quantiles,
              'measured_boundary_components': boundary, 'counts_by_face_status': reasons,
              'material_faces': [face.render(family) for face in shapes], 'strain_area_intervals': _zones(good, strain_bands)}
    arrays = {'supported_surface_vertex_ids': row_indices,
              'supported_surface_strain': np.array([np.nan if face.axial is None else face.axial for face in shapes]),
              'supported_surface_mask': np.array([face.usable for face in shapes]),
              'reference_face_mm2': np.array([np.nan if face.reference_area is None else face.reference_area for face in shapes]),
              'measured_face_mm2': np.array([np.nan if face.deformed_area is None else face.deformed_area for face in shapes])}
    from .material_routes import calculate_material_routes
    physical_transfers = calculate_material_routes(shapes,family,options)
    if physical_transfers is not None:
        report['regional_transfers'] = physical_transfers
    return report, arrays
