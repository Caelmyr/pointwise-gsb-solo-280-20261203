"""Track the instrument fixture, independently of the moving material texture."""

import numpy as np

from .contracts import Error, boolean, finite, matrix, number, vector
from .geometry import fixture_calibration
from .rectification import _separate_input


def _compare_models(prior,current,probe):
    old=prior.forward(probe)
    new=current.forward(probe)
    delta=new-old
    linear=current.linear@np.linalg.inv(prior.linear)
    u,stretch,v=np.linalg.svd(linear)
    rotation=u@v
    alpha=np.degrees(np.arctan2(rotation[1,0],rotation[0,0]))
    bias=current.offset-prior.offset
    return {'translation_at_reference_marker_plane_mm':vector(bias),
            'maximum_camera_projection_difference_mm':finite(np.linalg.norm(delta,axis=1).max()),
            'physical_tangent_angle_change_deg':finite(alpha),'reference_scale_ratios':vector(stretch),
            'native_fixture_map_derivative':matrix(np.linalg.inv(current.linear)@prior.linear),
            'source_physical_probe_displacements_mm':matrix(delta)},delta


def _probe_places(sensor,controls):
    from .contracts import list_,point
    center=[(sensor.width-1)/2,(sensor.height-1)/2]
    raw=controls.get('drift_material_control_sites',[[sensor.width*.2,sensor.height*.2], [sensor.width*.8,sensor.height*.2],
                     center,[sensor.width*.2,sensor.height*.8],[sensor.width*.8,sensor.height*.8]])
    positions=np.asarray([point(item,'Projection drift witness position') for item in list_(raw,'Projection drift witness sites',1,60)])
    if any(not sensor.bounds.contains(*pos) for pos in positions):
        raise Error('A fixture projection witness needs a native sensor location.')
    return positions


def _late_region(rows,times,limits):
    fit=np.array([entry['threshold_state']=='exceeds physical pose tolerance' for entry in rows],bool)
    pending=np.array([entry['threshold_state']=='no independent fixture calibration' for entry in rows],bool)
    title=[]
    for status,sources in (('pose change exceeds declared limit',np.flatnonzero(fit)),('no independently calibrated pose',np.flatnonzero(pending))):
        for i in sources:
            title.append({'pose_issue':status,'original_frame':rows[i]['frame'], 'camera_time_ns':str(times[i]), 'frame_minimum_motion_scale_mm':limits})
    return title


def _temperature_projection(drift,scan_times,original_temp,threshold):
    if original_temp is None:
        return None
    from .instruments import channel_interpolation, table, source_clock, optional_scalar
    reads=table(original_temp, ['clock_ns','fixture_temperature_C'], maximum=1500)
    rows=[]
    indexes=[]
    for entry in reads:
        clock=source_clock(entry['clock_ns'],'Independent fixture thermometer time')
        code=optional_scalar(entry['fixture_temperature_C'],'Independent fixture temperature (C)',-273.15,1000)
        rows.append(np.nan if code is None else code)
        indexes.append(clock)
    order=np.argsort(indexes)
    clocks=np.array(indexes,dtype=np.int64)[order]
    if len(np.unique(clocks))!=len(clocks):
        raise Error('Independent fixture thermometer has repeat native clock labels.')
    readouts=np.full(len(scan_times),np.nan)
    actual=np.array(rows)[order]
    descriptors=[]
    for i,clock in enumerate(scan_times):
        seen,bracket,state=channel_interpolation(clocks,actual,clock,threshold)
        if seen is not None:
            readouts[i]=seen
        descriptors.append({'fixture_thermometer_C':finite(readouts[i]),
                            'original_temperature_clock_bracket_ns':None if bracket is None else list(map(str,bracket)),
                            'thermal_reading':'original sync bracket' if seen is not None else state})
    observed=np.isfinite(readouts)&np.isfinite(drift)
    if observed.sum()<3 or np.ptp(readouts[observed])<.05:
        statistic=None
    else:
        statistic=finite(np.corrcoef(readouts[observed],drift[observed])[0,1])
    summary={'paired_fixture_temperature_count':int(observed.sum()),'camera_movement_temperature_correlation':statistic,
             'original_thermal_readings_at_camera_visits':descriptors}
    return summary,readouts


def assess_fixture_drift(case,controls):
    source=case.frame(controls.get('reference'))
    maximum=number(controls.get('maximum_fixture_projection_change_mm',.15),'Maximum surveyed fixture change in mm',.0001,500.)
    require=boolean(controls.get('require_held_pose_witness',True),'Verify camera fixture with independent held markers')
    check_options=_separate_input(case,source,controls,'reference')
    calibrated,retained=fixture_calibration(case,source,check_options)
    if retained['status']=='reject' or require and retained['status']!='calibrated':
        raise Error('The baseline camera fixture needs a verified held survey marker before tracking camera drift.')
    probe=_probe_places(case.sensor,controls)
    frames=case.intervals(controls.get('frames'))
    if not frames:
        raise Error('Select at least one measured camera visit for fixture drift.')
    times=[frame.capture.clock_ns for frame in frames]
    rows=[];displacements=np.full((len(frames),len(probe),2),np.nan); values=np.full(len(frames),np.nan)
    for i,frame in enumerate(frames):
        active_controls=_separate_input(case,frame,controls,'target')
        try:
            comparison,native=fixture_calibration(case,frame,active_controls)
        except Error as failure:
            rows.append({'frame':frame.key,'time_ns':str(times[i]),'threshold_state':'no independent fixture calibration',
                         'required_physical_observation':str(failure),'native_frame_sha256':frame.image_sha})
            continue
        if native['status']=='reject' or require and native['status']!='calibrated':
            rows.append({'frame':frame.key,'time_ns':str(times[i]),'threshold_state':'no independent fixture calibration',
                         'verification':native})
            continue
        stats,displacements[i]=_compare_models(calibrated,comparison,probe)
        values[i]=np.linalg.norm(displacements[i],axis=1).max()
        rows.append({'frame':frame.key,'time_ns':str(times[i]),'threshold_state':'exceeds physical pose tolerance' if values[i]>maximum else 'camera pose supported',
                     **stats,'verification':native})
    temperature=case.asset('temperature')
    thermal=_temperature_projection(values,times,temperature,1e6*number(controls.get('maximum_thermometer_bracket_ms',60),'Original thermometry support window',.001,1e8))
    metrics={'verified_reference_pose':retained,'independent_native_projection_pts':matrix(probe),
             'camera_pose_review':rows,'original_projection_outliers_or_gaps':_late_region(rows,times,maximum),
             'maximum_projected_drift_over_measured_visits_mm':None if not np.isfinite(values).any() else finite(np.nanmax(values)),
             'fixture_thermal_context':None if thermal is None else thermal[0]}
    arrays={'independent_fixture_projection_movement_mm':displacements,'independent_fixture_projection_maximum_mm':values}
    if thermal is not None:
        arrays['original_fixture_thermometer_C']=thermal[1]
    return metrics,arrays
