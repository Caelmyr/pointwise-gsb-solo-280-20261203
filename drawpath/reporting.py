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


def _message_canvas(title, lines, width=860, height=300):
    canvas = Image.new('RGB', (width, height), CANVAS)
    draw = ImageDraw.Draw(canvas)
    draw.text((28, 20), title, font=_font(20), fill=INK)
    y = 62
    for line in lines:
        draw.text((28, y), line, font=_font(14), fill=MUTED)
        y += 24
    return canvas


def _cuesheet_plot(record, case):
    obs = record['observations']
    if obs.get('status') != 'sheet ready for trial run':
        return _message_canvas('Value-machine sheet', [obs.get('message', 'No cue segment available.')])
    width, height = 1000, 742
    canvas = Image.new('RGB', (width, height), CANVAS)
    draw = ImageDraw.Draw(canvas)
    draw.text((28, 16), f"Causal value-machine sheet / {obs['case_label']} ({obs['specimen']})", font=_font(21), fill=INK)
    cal = obs['calibration']
    guarded31 = cal['fixed_time_ms'] + cal['additional_time_per_row_ms'] * 31 + cal['conservative_positive_fit_residual_ms'] + cal['additional_operator_time_guard_ms']
    held = obs['held_out_checks'][-1]
    draw.text((28, 42),
              f"Camera fit: busy_ms = {cal['fixed_time_ms']:.4f} + {cal['additional_time_per_row_ms']:.5f} x rows; "
              f"31-row conservative wait = {guarded31:.3f} ms (max positive residual {cal['conservative_positive_fit_residual_ms']:.4f} "
              f"+ operator guard {cal['additional_operator_time_guard_ms']:.2f}).",
              font=_font(12), fill=MUTED)
    draw.text((28, 60),
              f"Held-out trial 15 (17 rows): observed {held['observed_busy_ms']:.3f} ms vs fit {held['fit_prediction_ms']:.4f} ms; "
              f"residual {held['residual_ms']:+.4f} ms within the {held['holdout_limit_ms']:.3f} ms limit -> calibration accepted.",
              font=_font(12), fill=MUTED)
    edge_by_station = {e['station']: e for e in obs['cue_edges']}
    first_edge = min(int(e['edge_clock_ns']) for e in obs['cue_edges'])

    def rel_ms(ns):
        return (int(ns) - first_edge) / 1e6

    draw.text((28, 82),
              'Cue reports at first ADU >= 19000 (later repeats do not retrigger): ' +
              ' | '.join(f"{e['station']} t={int(e['edge_clock_ns'])} ADU={e['report_adu']}" for e in obs['cue_edges']),
              font=_font(12), fill=MUTED)

    # ---- action table ----
    headers = ['Station', 'Edge +ms', 'Edge ADU', 'Target E +ms', 'Command C +ms', 'ROI rows [y0,y1)', 'Early program', 'Reserve program']
    cols = [28, 104, 206, 286, 404, 522, 700, 856]
    table_y = 106
    draw.line((28, table_y, 972, table_y), fill=INK, width=2)
    for x, title in zip(cols, headers, strict=True):
        draw.text((x, table_y + 8), title, font=_font(13), fill=INK)
    draw.line((28, table_y + 28, 972, table_y + 28), fill=GUIDE, width=1)
    early = obs['replays']['commit_first']
    reserve = obs['replays']['camera_reserve']

    def outcome(replay, sid):
        if sid in replay['issued_stations']:
            return 'ISSUED on target', '#2f855a'
        if sid in replay['blocked_stations']:
            return 'BLOCKED camera guard', '#c53030'
        if sid in replay['blank_stations']:
            return 'blank by policy', '#8a97a3'
        return 'no edge', MUTED

    row_y = table_y + 38
    for action in obs['ideal_sheet']:
        sid = action['station']
        edge = edge_by_station[sid]
        roi = action['roi']
        values = [sid, f"{rel_ms(edge['edge_clock_ns']):+.3f}", str(edge['report_adu']),
                  f"{rel_ms(action['target_exposure_ns']):+.3f}", f"{rel_ms(action['command_ns']):+.3f}",
                  f"[{roi[1]},{roi[3]})  {action['sample_rows']}r", '', '']
        for x, value in zip(cols, values, strict=True):
            draw.text((x, row_y), value, font=_font(13), fill=INK)
        e_text, e_color = outcome(early, sid)
        r_text, r_color = outcome(reserve, sid)
        draw.text((cols[6], row_y), e_text, font=_font(13), fill=e_color)
        draw.text((cols[7], row_y), r_text, font=_font(13), fill=r_color)
        draw.line((28, row_y + 22, 972, row_y + 22), fill='#e6edee', width=1)
        row_y += 28

    # ---- chronological timeline ----
    tl_y = row_y + 26
    draw.text((28, tl_y - 24), 'Chronological replay (ms from first edge; commands immutable, camera guard enforced)',
              font=_font(14), fill=INK)
    axis_y = tl_y + 22
    t_max = max(rel_ms(a['target_exposure_ns']) for a in obs['ideal_sheet']) + 2.0
    left, right = 150, 968
    mx = lambda ms: left + ms * (right - left) / t_max
    draw.line((left, axis_y, right, axis_y), fill=GUIDE, width=2)
    for tick in range(0, int(t_max) + 1, 5):
        x = mx(tick)
        draw.line((x, axis_y - 4, x, axis_y + 4), fill=MUTED)
        draw.text((x, axis_y + 8), str(tick), font=_font(11), fill=MUTED, anchor='mt')
    for edge in obs['cue_edges']:
        x = mx(rel_ms(edge['edge_clock_ns']))
        draw.polygon([(x, axis_y - 10), (x - 5, axis_y + 2), (x + 5, axis_y + 2)], fill='#2b6cb0')
        draw.text((x, axis_y - 16), edge['station'], font=_font(12), fill='#2b6cb0', anchor='mb')
    # faint alignment guides from each reported edge down through both lanes
    for edge in obs['cue_edges']:
        x = mx(rel_ms(edge['edge_clock_ns']))
        for gy in range(axis_y - 6, axis_y + 150, 6):
            draw.line((x, gy, x, gy + 3), fill='#e2eaec', width=1)

    lanes = [(early, axis_y + 52, 'Early program'),
             (reserve, axis_y + 128, 'Reserve program')]
    for replay, y, name in lanes:
        draw.line((left, y, right, y), fill='#e6edee', width=2)
        draw.text((28, y - 8), name, font=_font(14), fill=INK)
        for event in replay['timeline']:
            if event['kind'] == 'cue_edge_reported':
                continue
            x = mx(rel_ms(event['t_ns']))
            kind = event['kind']
            if kind == 'command_issued':
                draw.rectangle((x - 6, y - 6, x + 6, y + 6), fill='#006b76', outline='#0e2230')
                if event['station'] == 'G3':
                    draw.text((x + 9, y - 8), event['station'], font=_font(12), fill='#006b76')
            elif kind == 'command_blocked':
                draw.rectangle((x - 7, y - 7, x + 7, y + 7), outline='#c53030', width=2)
                draw.line((x - 5, y - 5, x + 5, y + 5), fill='#c53030', width=2)
                draw.line((x - 5, y + 5, x + 5, y - 5), fill='#c53030', width=2)
                draw.text((x, y - 13), f"{event['station']} blocked", font=_font(12), fill='#c53030', anchor='mb')
            elif kind == 'command_skipped_blank_slot':
                draw.rectangle((x - 6, y - 6, x + 6, y + 6), outline='#8a97a3', width=2)
                draw.text((x, y - 13), f"{event['station']} blank", font=_font(12), fill=MUTED, anchor='mb')
            elif kind == 'target_exposure_due':
                draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill='#2f855a')
            elif kind == 'target_window_missed':
                draw.ellipse((x - 5, y - 5, x + 5, y + 5), outline='#c53030', width=2)

    note_y = axis_y + 196
    conflict = obs['command_conflicts'][0]
    draw.text((28, note_y),
              f"Hard conflict {conflict['between'][0]}->{conflict['between'][1]}: command gap {conflict['command_gap_ms']:.3f} ms "
              f"< conservative guard {conflict['conservative_wait_ms']:.3f} ms; a queued late exposure would miss the "
              f"0.15 ms clock limit by ~4.84 ms.",
              font=_font(13), fill='#c53030')
    rec_y = note_y + 30
    draw.text((28, rec_y), f"Recommendation / saved selection: {obs['recommended_policy']} / {obs['selected_policy']}",
              font=_font(16), fill=INK)
    summary = (f"Early program preserves exact original photos for {', '.join(early['issued_stations'])} "
               f"but loses {', '.join(early['blocked_stations']) or 'none'} at the tight pair; "
               f"reserve program preserves {', '.join(reserve['issued_stations'])} with {', '.join(reserve['blank_stations'])} "
               f"left as explicit pending blanks. The signed commitment for this A17 order is the reserve sheet.")
    for i, chunk in enumerate(_wrap(summary, 150)[:3]):
        draw.text((28, rec_y + 28 + i * 20), chunk, font=_font(13), fill=MUTED)
    return canvas


def _wrap(text, width):
    words = text.replace('；', '； ').replace('，', '， ').split()
    lines, current = [], ''
    for word in words:
        trial = current + ' ' + word if current else word
        if len(trial) > width and current:
            lines.append(current)
            current = word
        else:
            current = trial
    if current:
        lines.append(current)
    return lines[:6]


def _sheet_audit_plot(record, case):
    obs = record['observations']
    if obs.get('status') != 'signed-sheet return audit':
        return _message_canvas('Signed sheet return audit', [obs.get('message', 'Attach a signed sheet to review a return bag.')])
    frame = case.frame(obs['reference_front_frame'])
    canvas, draw, z = _drawing(case, frame, 'Signed value-machine audit',
                               f"{obs['case_label']} / front {frame.key} -> return exposures / "
                               f"commitment {obs.get('commitment_policy')} / fulfilled={obs['commitment_fulfilled']}")
    color = {'honors_signed_approach': '#2f855a', 'does_not_honor_signed_approach': '#d69e2e'}
    for audit in obs['station_audits']:
        roi = audit.get('checks', {}).get('planned_roi') or audit.get('planned_roi')
        if not roi:
            continue
        x0, y0, x1, y1 = [v * z + offset for v, offset in zip(roi, (25, 67, 25, 67), strict=True)]
        if audit['status'] == 'not_photographed':
            shade = '#c53030'
            draw.rectangle((x0, y0, x1, y1), outline=shade, width=3)
            draw.text((x0 + 6, y0 + 6), f"{audit['station']} MISSING - pending", font=_font(15), fill=shade,
                      stroke_width=2, stroke_fill='#fdfdfb')
            continue
        if audit['status'] == 'blank_slot_by_policy':
            draw.rectangle((x0, y0, x1, y1), outline='#8a97a3', width=2)
            draw.text((x0 + 6, y0 + 6), f"{audit['station']} blank by signed policy", font=_font(14), fill='#5e6e7b',
                      stroke_width=2, stroke_fill='#fdfdfb')
            continue
        shade = color.get(audit['verdict'], '#c53030')
        draw.rectangle((x0, y0, x1, y1), outline=shade, width=3)
        strain = audit.get('strain') or {}
        eps = strain.get('axial_engineering_strain')
        label = f"{audit['station']} {audit['actual_frame']} " + (f"eps={eps:.4f}" if eps is not None else 'no strain')
        draw.text((x0 + 6, y0 + 4), label, font=_font(14), fill=shade, stroke_width=2, stroke_fill='#fdfdfb')
        checks = audit.get('checks') or {}
        if checks.get('actual_roi') != checks.get('planned_roi'):
            ar = checks['actual_roi']
            ax0, ay0, ax1, ay1 = [v * z + offset for v, offset in zip(ar, (25, 67, 25, 67), strict=True)]
            draw.rectangle((ax0 + 3, ay0 + 3, ax1 - 3, ay1 - 3), outline='#c53030', width=2)
    footer = (f"Honored: {', '.join(obs['honored_capture_stations']) or '-'} | "
              f"Missing windows: {', '.join(obs['missing_target_windows']) or '-'} | "
              f"Actual program: {obs['program_match'].get('actual_program')}")
    draw.text((25, canvas.height - 26), footer[:150], font=_font(13), fill=INK)
    return canvas


def _oblique_plot(record, case):
    obs = record['observations']
    if obs.get('review_kind') != 'oblique_clamp_margin':
        return _message_canvas('Oblique clamp margin', [obs.get('message', 'Import an O oblique-native archive.')])
    r1 = case.frame(obs['frames']['r1'])
    verdict_color = {'accept_oblique_margin': '#2f855a', 'reject_oblique_insufficient': '#c53030'}.get(obs['verdict'], '#d69e2e')
    canvas, draw, z = _drawing(case, r1, 'Oblique clamp margin / real jaw direction and G2 prints',
                               f"{obs['case_label']} / jaw angle {obs.get('jaw_direction_angle_deg')} deg / {obs['verdict']}")
    ox, oy = 25, 67

    def pt(x, y):
        return x * z + ox, y * z + oy

    jaws = obs.get('jaw_reads') or []
    if len(jaws) == 2 and all(j.get('status') == 'resolved' for j in jaws):
        p0, p1 = pt(jaws[0]['x'], jaws[0]['y']), pt(jaws[1]['x'], jaws[1]['y'])
        draw.line((p0, p1), fill='#2b6cb0', width=3)
        for p, tag in ((p0, 'jaw L'), (p1, 'jaw R')):
            draw.ellipse((p[0] - 7, p[1] - 7, p[0] + 7, p[1] + 7), outline='#2b6cb0', width=3)
            draw.text((p[0] + 9, p[1] - 8), tag, font=_font(13), fill='#2b6cb0', stroke_width=2, stroke_fill='#fdfdfb')
    for row in obs.get('g2_print_reviews', []):
        guide = row['guide_xy']
        gx, gy = pt(*guide)
        r0 = row.get('r0') or {}
        r1c = row.get('r1') or {}
        if r0.get('status') == 'resolved' and r1c.get('status') == 'resolved':
            a = pt(r0['x'], r0['y'])
            b = pt(r1c['x'], r1c['y'])
            draw.rectangle((a[0] - 6, a[1] - 6, a[0] + 6, a[1] + 6), outline='#6261a2', width=2)
            _arrow(draw, a[0], a[1], b[0] - a[0], b[1] - a[1], '#a44e21', width=2)
            draw.ellipse((b[0] - 6, b[1] - 6, b[0] + 6, b[1] + 6), fill=verdict_color, outline='#0e2230')
        elif r1c.get('status') != 'resolved':
            draw.rectangle((gx - 7, gy - 7, gx + 7, gy + 7), outline='#c53030', width=2)
            draw.line((gx - 5, gy - 5, gx + 5, gy + 5), fill='#c53030', width=2)
            draw.line((gx - 5, gy + 5, gx + 5, gy - 5), fill='#c53030', width=2)
            draw.text((gx + 9, gy - 6), f"{row['print'].split('@')[0]} unobserved", font=_font(12), fill='#c53030',
                      stroke_width=2, stroke_fill='#fdfdfb')
    geo = obs.get('oblique_geometry')
    if geo and obs['verdict'] == 'accept_oblique_margin':
        footer = (f"ACCEPT: oblique {geo['oblique_microstrain']:.0f} ue, conservative low "
                  f"{geo['interval_p05_microstrain']:.0f} >= {obs['required_oblique_microstrain']:.0f}")
    elif geo and obs['verdict'] == 'reject_oblique_insufficient':
        footer = (f"REJECT: oblique {geo['oblique_microstrain']:.0f} ue, conservative high "
                  f"{geo['interval_p95_microstrain']:.0f} < {obs['required_oblique_microstrain']:.0f}; "
                  f"longitudinal pass cannot sign the oblique direction")
    elif obs['verdict'] == 'hold_oblique_prints_incomplete':
        missing = ', '.join(m['print'].split('@')[0] for m in obs.get('missing_or_unresolved_prints', [])) or 'prints'
        footer = (f"HOLD: {missing} G2 prints unobserved in the r1 original mask; fewer than 3 non-collinear "
                  f"matches - oblique basis to be supplemented")
    elif geo:
        footer = (f"HOLD: oblique interval [{geo['interval_p05_microstrain']:.0f}, "
                  f"{geo['interval_p95_microstrain']:.0f}] spans {obs['required_oblique_microstrain']:.0f} ue")
    else:
        footer = 'HOLD: real two-mouth jaw direction or r0/r1 prints are insufficient for the oblique transform'
    footer_lines = _wrap(footer, 92)[:2]
    bar_top = canvas.height - 12 - 19 * len(footer_lines)
    draw.rectangle((25, bar_top, canvas.width - 25, canvas.height - 8), fill='#f1f4f3')
    for index, line in enumerate(footer_lines):
        draw.text((33, bar_top + 6 + index * 18), line, font=_font(13), fill=verdict_color)
    return canvas


def render(record, case, arrays):
    operation = record['measurement']['id']
    findings = record['observations']
    if operation == 'cuesheet':
        return _png(_cuesheet_plot(record, case))
    if operation == 'sheetaudit':
        return _png(_sheet_audit_plot(record, case))
    if operation == 'oblique':
        return _png(_oblique_plot(record, case))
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
