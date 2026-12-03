"""Measure texture, masking and directional detail before correlation."""

from collections import Counter

import numpy as np
from scipy import ndimage

from .contracts import Error, boolean, finite, integer, number, point, vector
from .originals import png


QUALITY_LABELS = {0: 'no paired source', 1: 'missing native subset pixels', 2: 'weak speckle contrast',
                  3: 'strong in one direction only', 4: 'two-axis texture present'}


def field_average(values, span):
    return ndimage.uniform_filter(values.astype(float), size=span, mode='constant', cval=0.)


def support_reason(q, total, floor, strength, grade, texture):
    if total == 0:
        return QUALITY_LABELS[0]
    if q < floor:
        return QUALITY_LABELS[1]
    if grade < texture:
        return QUALITY_LABELS[2]
    return QUALITY_LABELS[3] if strength <= 1e-5 else QUALITY_LABELS[4]


def _gradients(gray, support):
    fy, fx = np.gradient(gray)
    horizontal = np.zeros_like(support)
    horizontal[:, 1:-1] = support[:, :-2] & support[:, 1:-1] & support[:, 2:]
    vertical = np.zeros_like(support)
    vertical[1:-1, :] = support[:-2, :] & support[1:-1, :] & support[2:, :]
    paired = horizontal & vertical
    return np.where(paired, fx, 0), np.where(paired, fy, 0), paired


def texture_field(frame, sensor, config):
    radius = integer(config.get('radius_px', 5), 'Texture subset radius in original pixels', 1, 31)
    min_coverage = number(config.get('minimum_support', .86), 'Minimum local camera support', .3, 1)
    min_std = number(config.get('minimum_std', .014), 'Minimum normalized speckle deviation', .001, .6)
    min_ratio = number(config.get('minimum_two_axis_ratio', .14), 'Minimum minor/major image-gradient energy ratio', .0, 1.)
    count_clip = boolean(config.get('ignore_clipped', True), 'Clipped grayscale eligibility')
    span = radius * 2 + 1
    photo, covered = frame.sensor_arrays(sensor, ignored_saturation=count_clip)
    roi = sensor.window(config.get('window'), 'Texture assessment region')
    local_cover = field_average(covered, span)
    weighted = photo * covered
    total = field_average(weighted, span)
    total2 = field_average(photo * weighted, span)
    safe_cover = np.maximum(local_cover, 1e-10)
    means = np.where(local_cover > 1e-6, total / safe_cover, np.nan)
    variance = np.where(local_cover > 1e-6, np.maximum(0, total2 / safe_cover - means ** 2), np.nan)
    deviations = np.sqrt(variance)
    fx, fy, paired = _gradients(photo, covered)
    full = field_average(paired, span)
    valid_gradient_area = np.maximum(full, 1e-10)
    xx = field_average(fx * fx, span) / valid_gradient_area
    yy = field_average(fy * fy, span) / valid_gradient_area
    xy = field_average(fx * fy, span) / valid_gradient_area
    difference = np.sqrt((xx - yy) ** 2 + 4 * xy ** 2)
    high = (xx + yy + difference) / 2
    low = np.maximum((xx + yy - difference) / 2, 0)
    with np.errstate(divide='ignore', invalid='ignore'):
        ratio = np.where((full > 0) & (high > 1e-11), low / high, np.nan)
    angle = np.where((full > .2) & (difference >= 1e-8), np.degrees(.5 * np.arctan2(2 * xy, xx - yy)), np.nan)
    valid = np.maximum(local_cover, 0)
    classification = np.zeros(valid.shape, dtype=np.uint8)
    classification[valid > 0] = 1
    have_original = valid >= min_coverage - 1e-9
    classification[have_original] = 2
    textured = have_original & (deviations >= min_std)
    classification[textured] = 3
    classification[textured & (ratio >= min_ratio)] = 4
    return {'native_quality_code': roi.read_values(classification), 'original_subset_fraction': roi.read_values(valid),
            'radiometry_std_normalized': roi.read_values(deviations), 'radiometry_mean_normalized': roi.read_values(means),
            'weaker_direction_ratio': roi.read_values(ratio), 'primary_gradient_deg': roi.read_values(angle),
            'camera_gradient_pair_fraction': roi.read_values(full)}, roi, (span, min_coverage, min_std, min_ratio)


def _robust_summary(values, mask):
    good = values[mask & np.isfinite(values)]
    if not len(good):
        return {'measured_sites': 0, 'p10_median_p90': [None, None, None]}
    return {'measured_sites': int(len(good)), 'p10_median_p90': vector(np.percentile(good, [10, 50, 90]))}


def _principal_components(values):
    connected, n = ndimage.label(values)
    boxes = ndimage.find_objects(connected)
    area = np.bincount(connected.ravel())
    ranked = sorted(range(1, n + 1), key=lambda k: area[k], reverse=True)[:12]
    return [(int(area[index]), boxes[index - 1]) for index in ranked]


def _component_report(values, box):
    entries = []
    denominator = int(np.count_nonzero(values))
    for count, slices in _principal_components(values):
        ys, xs = slices
        entries.append({'native_bounds_xyxy': [box.x0 + xs.start, box.y0 + ys.start, box.x0 + xs.stop, box.y0 + ys.stop],
                        'native_sites': count, 'fraction_of_two_axis_sites': finite(count / denominator)})
    return entries


def _row_cover(matrix, box):
    result = []
    for index, (support, texture) in enumerate(zip(matrix['original_subset_fraction'], matrix['native_quality_code'], strict=True)):
        result.append({'native_row': index + box.y0, 'measured_window_centers': int(np.count_nonzero(support > 0)),
                       'two_axis_subset_centers': int(np.count_nonzero(texture == 4)),
                       'median_original_subset_fraction': finite(np.median(support))})
    return result


def assess_texture(frame, sensor, config):
    quantities, box, settings = texture_field(frame, sensor, config)
    codes = quantities['native_quality_code']
    good = codes == 4
    levels = np.bincount(codes.ravel(), minlength=5)
    names = [{'code': code, 'meaning': phrase, 'native_sites': int(levels[code])} for code, phrase in QUALITY_LABELS.items()]
    statuses = {key: _robust_summary(quantities[key], codes > 0) for key in
                ('radiometry_std_normalized', 'weaker_direction_ratio', 'primary_gradient_deg')}
    summary = {'native_frame': frame.ref(), 'window_xyxy': box.public(), 'subset_side_px': settings[0], 'minimum_support': settings[1],
               'minimum_usable_texture_std': settings[2], 'minimum_two_axis_ratio': settings[3], 'classes': names,
               'native_two_axis_fraction': finite(np.mean(good)), 'feature_statistics': statuses,
               'largest_supported_components': _component_report(good, box), 'row_support': _row_cover(quantities, box)}
    if boolean(config.get('measure_frequency', True), 'Measure native speckle repeat frequencies') and min(box.shape) >= 12:
        from .spectrum import frequency_metrics
        report, arrays = frequency_metrics(frame, sensor, config)
        summary['original_speckle_frequency'] = report
        quantities.update(arrays)
    return summary, quantities


def sample_segment(frame, sensor, config):
    front = point(config.get('from', [frame.roi.x0, frame.roi.y0]), 'Native segment start')
    rear = point(config.get('to', [frame.roi.x1 - 1, frame.roi.y1 - 1]), 'Native segment end')
    if not sensor.bounds.contains(*front) or not sensor.bounds.contains(*rear):
        raise Error('A native segment endpoint is outside the full sensor.')
    count = integer(config.get('samples', max(2, int(np.linalg.norm(np.subtract(rear, front))) + 1)), 'Original segment sample count', 2, 4000)
    native = np.linspace(front, rear, count)
    measured_mm = sensor.mm(native)
    length = np.linalg.norm(measured_mm[-1] - measured_mm[0])
    values = []
    markers = []
    for index, source in enumerate(np.rint(native).astype(int)):
        code, reason = frame.at(*source)
        values.append(np.nan if code is None else code)
        markers.append({'sample': index, 'original_xy': source.tolist(), 'physical_mm': vector(measured_mm[index]),
                        'distance_mm': finite(length * index / (count - 1)), 'code': code, 'support': reason})
    counts = Counter(item['support'] for item in markers)
    summary = {'native_frame': frame.ref(), 'front_xy': vector(front), 'rear_xy': vector(rear), 'length_mm': finite(length),
               'requested_samples': count, 'sensor_values': dict(counts), 'original_segment': markers}
    tables = {'segment_sensor_xy': np.rint(native).astype(int), 'physical_segment_mm': measured_mm,
              'original_grayscale_code': np.array(values), 'distance_mm': np.linspace(0, length, count)}
    return summary, tables


def _observed_letterbox(frame, sensor):
    shade, feasible = frame.sensor_arrays(sensor)
    result = np.zeros((*shade.shape, 4), dtype=np.uint8)
    grey = (shade * 255).astype(np.uint8)
    for column in range(3):
        result[:, :, column] = grey
    result[:, :, 3] = feasible.astype(np.uint8) * 255
    return result


def coverage_overlay(frame, sensor, config, arrays, summary):
    overlay = _observed_letterbox(frame, sensor)
    box = sensor.window(summary.get('window_xyxy'))
    parent = overlay[box.slices]
    codes = arrays['native_quality_code']
    colors = {1: (222, 120, 80), 2: (233, 182, 83), 3: (94, 141, 222), 4: (91, 197, 148)}
    for code, color in colors.items():
        selected = codes == code
        if np.any(selected):
            parent[selected, :3] = np.rint(.35 * parent[selected, :3] + .65 * np.array(color)).astype(np.uint8)
            parent[selected, 3] = np.maximum(parent[selected, 3], 180)
    return png(overlay)
