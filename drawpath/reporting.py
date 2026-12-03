"""Render native-coordinate measurements and export enough detail to inspect them."""

from csv import writer
from io import BytesIO, StringIO
from itertools import cycle
import math

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .contracts import canonical, finite
from .quality import coverage_overlay


PALETTE = ('#006b76', '#a44e21', '#6261a2', '#9b3256', '#496a32', '#355b86')
INK = '#24324a'
MUTED = '#5e6e7b'
CANVAS = '#fdfdfb'
GUIDE = '#d5e1e4'


def csv_report(value):
    output = StringIO(newline='')
    out = writer(output)
    out.writerow(['record_path', 'observation_type', 'original_value'])

    def write_tree(path, current):
        if isinstance(current, dict):
            if not current:
                out.writerow([path, 'object', '{}'])
            for key, child in current.items():
                key = str(key).replace('~', '~0').replace('/', '~1')
                write_tree(path + '/' + key, child)
        elif isinstance(current, list):
            if not current:
                out.writerow([path, 'array', '[]'])
            for index, child in enumerate(current):
                write_tree(path + '/' + str(index), child)
        else:
            kind = 'unavailable' if current is None else 'boolean' if isinstance(current, bool) else 'numeric' if isinstance(current, (int, float)) else 'text'
            encoded = '' if current is None else str(current).lower() if kind == 'boolean' else current
            if isinstance(encoded, str) and encoded[:1] in ('=', '+', '-', '@') and kind == 'text':
                encoded = "'" + encoded
            out.writerow([path, kind, encoded])
    write_tree('', value)
    return output.getvalue().encode('utf-8')


def _png(image):
    handle = BytesIO()
    image.save(handle, format='PNG')
    return handle.getvalue()


def full_image(frame, sensor):
    relevant = Image.open(BytesIO(frame.display())).convert('RGBA')
    canvas = Image.new('RGBA', (sensor.width, sensor.height), (237, 241, 240, 255))
    canvas.alpha_composite(relevant, (frame.roi.x0, frame.roi.y0))
    return canvas


def _font(size):
    return ImageFont.load_default(size=size)


def _colour(low, high, fraction):
    return tuple(int(l + fraction * (h - l)) for l, h in zip(low, high, strict=True))


def _arrow(draw, x, y, dx, dy, shade, width=2):
    radius = math.hypot(dx, dy)
    if radius < .25:
        draw.ellipse((x - 2, y - 2, x + 2, y + 2), outline=shade, width=width)
        return
    tx, ty = x + dx, y + dy
    step = min(7, radius * .4)
    slope = math.atan2(dy, dx)
    draw.line((x, y, tx, ty), fill=shade, width=width)
    draw.line((tx - step * math.cos(slope - .57), ty - step * math.sin(slope - .57), tx, ty,
               tx - step * math.cos(slope + .57), ty - step * math.sin(slope + .57)), fill=shade, width=width)


def _image_coordinates(case, frame):
    native = full_image(frame, case.sensor)
    factor = min(3, max(1, int(790 / max(native.width, native.height))))
    if factor > 1:
        native = native.resize((native.width * factor, native.height * factor), Image.Resampling.NEAREST)
    return native, factor


def _drawing(case, frame, title, subline):
    original, zoom = _image_coordinates(case, frame)
    canvas = Image.new('RGB', (max(630, original.width + 52), original.height + 102), CANVAS)
    canvas.paste(original, (25, 67), original)
    handle = ImageDraw.Draw(canvas)
    handle.text((25, 16), title, font=_font(19), fill=INK)
    handle.text((25, 43), subline, font=_font(12), fill=MUTED)
    return canvas, handle, zoom


def _native_plot(record, case):
    view = record['observations']
    frame = case.frame(view['recorded_camera_observation']['id'])
    canvas, draw, zoom = _drawing(case, frame, 'Native detector site', f'{frame.key}  /  {view["coverage"]}')
    x, y = view['native_point_xy']
    x, y = x * zoom + 25, y * zoom + 67
    draw.line((x - 7, y, x + 7, y), fill='#11bac3', width=2)
    draw.line((x, y - 7, x, y + 7), fill='#11bac3', width=2)
    draw.text((25, canvas.height - 28), f'Original value {view["original_grayscale_code"]} ADU', font=_font(13), fill=INK)
    return canvas


def _fixture_plot(record, case):
    report = record['observations']
    frame = case.frame(report['camera_exposure']['id'])
    canvas, draw, z = _drawing(case, frame, 'Independent fixture positions', f'{frame.key}  /  {report["status"]}')
    held = set(row['label'] for row in report['held_out_markers'])
    for marker in [*report['fixture_markers'], *report['held_out_markers']]:
        xy = marker['measured_native_center_xy'] or marker['operator_original_xy']
        x, y = xy[0] * z + 25, xy[1] * z + 67
        outline = '#51cb88' if marker['label'] in held else '#4fd5f0'
        if marker['measured_native_center_xy'] is None:
            outline = '#ee7141'
        draw.ellipse((x - 5, y - 5, x + 5, y + 5), outline=outline, width=2)
        draw.text((x + 6, y + 4), marker['label'], font=_font(11), fill=outline, stroke_width=1, stroke_fill='#0e2230')
    rms = report['fit']['weighted_rms']
    draw.text((25, canvas.height - 27), f'Weighted original fit residual {rms:.5f} mm', font=_font(13), fill=INK)
    return canvas


def _motion_plot(record, case):
    observed = record['observations']
    frame = case.frame(observed['original']['id'])
    canvas, draw, z = _drawing(case, frame, 'Measured material displacement',
                               f'{observed["original"]["id"]} -> {observed["target"]["id"]}  /  fixed original sensor coordinates')
    lengths = [np.linalg.norm(row['displacement_px']) for row in observed['correspondence'] if row['status'] == 'measured']
    amp = min(3.5, 14 / max(1, float(np.quantile(lengths, .90)))) if lengths else 1
    for row in observed['correspondence']:
        x, y = row['reference_xy']
        x, y = x * z + 25, y * z + 67
        if row['displacement_px'] is None or row['status'] != 'measured':
            draw.ellipse((x - 1, y - 1, x + 1, y + 1), fill='#e17547')
            continue
        dx, dy = row['displacement_px']
        _arrow(draw, x, y, dx * amp * z, dy * amp * z, '#38d9d1')
    draw.text((25, canvas.height - 27), f'{len(lengths)} supported observations / vector length display ×{amp:.1f}', font=_font(13), fill=INK)
    return canvas


def _strain_plot(record, case):
    info = record['observations']
    frame = case.frame(info['original']['id'])
    canvas, draw, z = _drawing(case, frame, 'Axial material strain', f'{info["original"]["id"]} -> {info["current"]["id"]}  /  supported finite estimates')
    good = [row['local_strain']['axial_engineering_strain'] for row in info['patches'] if row['local_strain']]
    scale = max(.004, float(np.quantile(abs(np.array(good)), .98))) if good else .02
    for row in info['patches']:
        x, y = row['reference_original_xy']
        x, y = x * z + 25, y * z + 67
        patch = row['local_strain']
        if patch is None:
            draw.ellipse((x - 2, y - 2, x + 2, y + 2), outline='#d2c7bd')
        else:
            value = patch['axial_engineering_strain']
            color = _colour((238, 244, 231), (218, 73, 41) if value >= 0 else (36, 132, 220), min(1, abs(value) / scale))
            draw.ellipse((x - 5, y - 5, x + 5, y + 5), fill=color, outline='#202627')
    draw.text((25, canvas.height - 27), f'{len(good)} supported patches  /  palette limit ±{100 * scale:.2f}%', font=_font(13), fill=INK)
    return canvas


def _range(values, zero=False):
    usable = [v for v in values if v is not None and np.isfinite(v)]
    if zero:
        usable.append(0.)
    if not usable:
        return 0., 1.
    x1, x2 = min(usable), max(usable)
    margin = max(1e-8, (x2 - x1) * .07, abs(x2) * .001)
    return x1 - margin, x2 + margin


def axis_chart(title, axis_x, axis_y, layers):
    out = Image.new('RGB', (840, 414), CANVAS)
    draw = ImageDraw.Draw(out)
    draw.text((32, 19), title, font=_font(21), fill=INK)
    points = [point for _, rows in layers for point in rows]
    lo_x, hi_x = _range([point[0] for point in points])
    lo_y, hi_y = _range([point[1] for point in points], zero=True)
    left, right, top, bottom = 75., 814., 69., 312.
    map_x = lambda a: left + (a - lo_x) * (right - left) / (hi_x - lo_x)
    map_y = lambda a: bottom - (a - lo_y) * (bottom - top) / (hi_y - lo_y)
    for index in range(6):
        x = left + index * (right-left)/5
        y = bottom - index * (bottom-top)/5
        draw.line((x, top, x, bottom), fill=GUIDE)
        draw.line((left, y, right, y), fill=GUIDE)
        draw.text((x, bottom + 7), f'{lo_x+index*(hi_x-lo_x)/5:.3g}', font=_font(11), fill=MUTED, anchor='mt')
        vertical = lo_y + index * (hi_y - lo_y) / 5
        vertical_label = f'{vertical:,.0f}' if 10 <= abs(vertical) < 1e7 else f'{vertical:.3g}'
        draw.text((left - 8, y), vertical_label, font=_font(11), fill=MUTED, anchor='rm')
    draw.text((left, top - 24), axis_y, font=_font(12), fill=MUTED)
    draw.text((right, bottom + 24), axis_x, font=_font(12), fill=MUTED, anchor='rt')
    legend_x, legend_y = left, bottom + 51
    for (name, rows), shade in zip(layers, cycle(PALETTE)):
        last = None
        for x, y, link in rows:
            if x is None or y is None or not np.isfinite(x) or not np.isfinite(y):
                last = None
                continue
            current = map_x(x), map_y(y)
            if last is not None and link:
                draw.line([last, current], fill=shade, width=2)
            cx, cy = current
            draw.ellipse((cx - 3, cy - 3, cx + 3, cy + 3), fill=shade)
            last = current
        name = str(name)[:33]
        length = draw.textlength(name, font=_font(12))
        if legend_x + length + 32 > right:
            legend_x, legend_y = left, legend_y + 19
        if legend_y <= out.height - 13:
            draw.line((legend_x, legend_y + 7, legend_x + 13, legend_y + 7), fill=shade, width=3)
            draw.text((legend_x + 17, legend_y), name, font=_font(12), fill=INK)
            legend_x += length + 35
    if not any(point[1] is not None for point in points):
        draw.text(((left+right)/2, (top+bottom)/2), 'No supported readings in this selection', font=_font(16), fill=MUTED, anchor='mm')
    return out


def _gauges(obs):
    return [(key['id'], [(row['camera_elapsed_ms'], row['engineering_strain'], row['same_observed_previous_interval'])
                         for row in key['observed_history']]) for key in obs['gauges'][:8]]


def _paths(obs):
    return [(row['id'], [(entry['elapsed_from_reference_ms'], entry['equivalent_axial_engineering_strain'], entry['qualified_interval'])
                         for entry in row['observed_region_state_sequence']]) for row in obs['native_material_regions'][:8]]


def _tracks(obs):
    identifiers = obs['material_point_paths'][:6]
    frames = list(obs['coordinate_witnesses_by_frame'].values())
    pts = []
    for pin in identifiers:
        index = pin['material_point']
        subset = [rows[index] for rows in frames]
        candidates = [(row.get('elapsed_camera_ms'), None if row.get('target_xy') is None else row['target_xy'][0] - pin['original_reference_xy'][0],
                       row.get('precise_previous_interval_supported', False)) for row in subset]
        pts.append((f'Material point {index + 1}', candidates))
    return pts


def _readout(obs):
    model = obs['timing_model']
    one = [(row['number_of_native_rows'], row['observed_busy_ms'], False) for row in obs['fit_observations']]
    two = [(row['number_of_native_rows'], row['observed_busy_ms'], False) for row in obs['unused_independent_observations']]
    best = sorted(row[0] for row in one)
    fit = [(v, v * model['additional_time_per_row_ms'] + model['fixed_time_ms'], True) for v in best]
    return [('Actual used readings', one), ('Independent held measurements', two), ('Camera-ready fit', fit)]


def _footprints(obs):
    regions = obs['region_footprint_reports'][:8]
    min_time = min((int(datum['time_ns']) for region in regions for datum in region['native_reads']), default=0)
    return [(region['id'], [((int(datum['time_ns']) - min_time) / 1e6, datum['observed_material_area_fraction'], False)
                            for datum in region['native_reads']]) for region in regions]


def _return(obs):
    regions = obs['material_positions'][:8]
    dates = [int(read['original_pull_clock_ns']) for region in regions for read in region['original_independent_readings']]
    anchor = min(dates) if dates else 0
    return [(row['id'], [((int(read['original_pull_clock_ns']) - anchor) / 1e6, read['measured_draw_reserve_microstrain'], True)
                        for read in row['original_independent_readings']]) for row in regions]


def _registration_plot(record, case, arrays):
    obs=record['observations']
    frame=case.frame(obs['source_camera_exposure']['id'])
    view,draw,zoom=_drawing(case,frame,'Fixture registered original views',
                           f'{frame.key} -> {obs["target_camera_exposure"]["id"]} / exact native camera support')
    good=arrays['shared_native_qualification']
    if good.any():
        combined=arrays['projected_target']
        difference=arrays['reference_minus_target']
        rendered=np.zeros((*good.shape,4),dtype=np.uint8)
        heat=np.clip(abs(np.nan_to_num(difference))*650,0,160)
        grey=np.clip(np.nan_to_num(combined)*255,0,255)
        rendered[...,0]=(grey*.72+heat*.34).clip(0,255).astype(np.uint8)
        rendered[...,1]=(grey*.94).clip(0,255).astype(np.uint8)
        rendered[...,2]=(grey*.85+heat*.78).clip(0,255).astype(np.uint8)
        rendered[...,3]=np.where(good,186,0)
        overlay=Image.fromarray(rendered)
        overlay=overlay.resize((overlay.width*zoom,overlay.height*zoom),Image.Resampling.NEAREST)
        destination=obs['source_projection_window_xyxy']
        view.paste(overlay,(25+destination[0]*zoom,67+destination[1]*zoom),overlay)
    for row in obs['physical_sample_source_lookups']:
        ref=row['original_xy']
        x,y=25+ref[0]*zoom,67+ref[1]*zoom
        color='#06acc5' if row['status']=='paired original evidence' else '#dc783d'
        draw.rectangle((x-4,y-4,x+4,y+4),width=2,outline=color)
    total=obs['paired_native_pixel_count']
    draw.text((25,view.height-26),f'{total} paired original sensor sites',font=_font(13),fill=INK)
    return view


def _marked_pull_plot(record,case):
    obs=record['observations']
    frame=case.frame(obs['independent_original_frame']['id'])
    view,draw,z=_drawing(case,frame,'Independent photographed pull marks',f'{frame.key} / separate material witness')
    for row in obs['actual_material_span_witnesses']:
        left,right=row['exact_pictured_endpoint1'],row['exact_pictured_endpoint2']
        xp=(left['original_endpoint_xy'] or left['declared_original_xy'])
        yp=(right['original_endpoint_xy'] or right['declared_original_xy'])
        pins=[(float(q[0])*z+25,float(q[1])*z+67) for q in (xp,yp)]
        color={'accept':'#68eeaa','hold':'#ffe070','reject':'#ff9c78'}[row['optical_result']]
        if left['original_endpoint_xy'] and right['original_endpoint_xy']:
            draw.line(pins,fill=color,width=2)
        for x,y in pins:
            draw.ellipse((x-4,y-4,x+4,y+4),outline=color,width=2)
        x,y=pins[0]
        draw.text((x+9,y+7),row['material_track'],font=_font(12),fill=color,stroke_width=1,stroke_fill='#17293d')
    return view


def _metrology_plot(record,case):
    obs=record['observations']
    frame=case.frame(obs['original_source_frame']['id'])
    view,draw,z=_drawing(case,frame,'Independent displacement witnesses',f'{frame.key} / {obs["status"]}')
    for row in obs['held_native_reference_measurements']:
        x,y=row['original_native_position']
        center=(x*z+25,y*z+67)
        color={'accept':'#51ddaa','hold':'#ffde70','reject':'#ff9b7e','fitted':'#6ee2ec'}[row['status']]
        draw.rectangle((center[0]-3,center[1]-3,center[0]+3,center[1]+3),fill=color)
        draw.text((center[0]+5,center[1]+6),row['id'],font=_font(11),fill=color,stroke_width=1,stroke_fill='#17293d')
    return view


def _clocks(obs):
    points=obs['independent_pulse_evidence']
    first=int(points[0]['camera_clock_ns'])
    one=[((int(row['camera_clock_ns'])-first)/1e6,row['time_residual_ns'],False) for row in points if not row['excluded_from_calibration']]
    two=[((int(row['camera_clock_ns'])-first)/1e6,row['time_residual_ns'],False) for row in points if row['excluded_from_calibration']]
    return [('Used original sync pulses',one),('Held independent sync pulses',two)]


def _drift(obs):
    rows=obs['camera_pose_review']
    if not rows:
        return []
    first=int(rows[0]['time_ns'])
    samples=[((int(row['time_ns'])-first)/1e6,row.get('maximum_camera_projection_difference_mm'),False) for row in rows]
    return [('Observed frame fixture drift',samples)]


def _repeat(obs):
    choices=[]
    for row in obs['site_repeat_results'][:8]:
        measured=row.get('table_of_repeat_reads',[])
        if not measured:
            continue
        anchor=int(measured[0]['first_camera_absolute_time_ns'])
        data=[((int(entry['first_camera_absolute_time_ns'])-anchor)/1e6,entry['signed_difference'],False) for entry in measured]
        choices.append((row['material_region'],data))
    return choices


def render(record, case, arrays):
    operation = record['measurement']['id']
    findings = record['observations']
    if operation == 'texture':
        frame = case.frame(findings['native_frame']['id'])
        return coverage_overlay(frame, case.sensor, record['settings'], arrays, findings)
    if operation == 'registration':
        return _png(_registration_plot(record,case,arrays))
    imaging = {'original': _native_plot, 'fixture': _fixture_plot, 'motion': _motion_plot, 'strain': _strain_plot,
               'pull-image': _marked_pull_plot,'metrology':_metrology_plot}
    if operation in imaging:
        return _png(imaging[operation](record, case))
    plots = {
        'trajectory': ('Material movement at observed times', 'Elapsed camera time (ms)', 'Displacement along sensor x (px)', _tracks),
        'gauges': ('Virtual extensometer readings', 'Elapsed camera time (ms)', 'Engineering strain', _gauges),
        'path': ('Observed material strain paths', 'Elapsed camera time (ms)', 'Local axial strain', _paths),
        'timing': ('Camera busy time by acquired sensor rows', 'Original sensor rows', 'Busy time (ms)', _readout),
        'footprints': ('Material region coverage', 'Elapsed optical time (ms)', 'Observed material area fraction', _footprints),
        'clocks': ('Independent instrument synchronization','Time from first pulse (ms)','Camera fit residual (ns)',_clocks),
        'drift': ('Fixture projection changes','Elapsed camera time (ms)','Maximum measured camera mismatch (mm)',_drift),
        'repeat': ('Independently repeated material strain','Time from first compared frame (ms)','Signed engineering strain difference',_repeat),
        'return': ('Independent next-pull observations', 'Time from first independent pull reading (ms)', 'Draw reserve (microstrain)', _return),
    }
    title, x, y, prepared = plots[operation]
    return _png(axis_chart(title, x, y, prepared(findings)))
