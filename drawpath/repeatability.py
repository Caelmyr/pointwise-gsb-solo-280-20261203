"""Measure station-to-station repeatability with two independent original image sequences."""

from dataclasses import dataclass

import numpy as np

from .contracts import Error, boolean, finite, integer, number, object_, vector
from .paths import measure_paths


@dataclass(frozen=True)
class Matched:
    first: int
    repeat: int
    delta: float


def _score(mode, path):
    error = path['patch_fit_residual_mm']
    if error is None:
        return None
    if mode == 'major logarithmic strain':
        eig = path['principal_logarithmic_strains']
        return None if eig is None else float(eig[0])
    return path['equivalent_axial_engineering_strain']


def _flow_axis(region, controls):
    mode = controls.get('repeat_strain_property', 'axial engineering strain')
    if mode not in ('axial engineering strain', 'major logarithmic strain'):
        raise Error('Choose either axial engineering or major logarithmic strain for repeat measurement.')
    values=np.array([np.nan if _score(mode,row) is None else _score(mode,row) for row in region.physical])
    residuals=np.array([np.nan if row['patch_fit_residual_mm'] is None else row['patch_fit_residual_mm'] for row in region.physical])
    return values,residuals


def monotonic_match(first, returned, threshold, mask_a, mask_b):
    """Maximize measured pairs, then minimize actual aggregate matched clock skew."""
    n,m=len(first),len(returned)
    results=np.zeros((n+1,m+1,2),dtype=float)
    guide=np.zeros((n+1,m+1),dtype=np.int8)
    for i in range(1,n+1):
        for j in range(1,m+1):
            earlier=results[i-1,j]; later=results[i,j-1]
            winner=earlier; action=1
            if later[0]>earlier[0] or later[0]==earlier[0] and later[1]<earlier[1]-1e-8:
                winner=later;action=2
            delay=returned[j-1]-first[i-1]
            if abs(delay)<=threshold and mask_a[i-1] and mask_b[j-1]:
                mate=results[i-1,j-1]+[1,abs(delay)]
                if mate[0]>winner[0] or mate[0]==winner[0] and mate[1]<winner[1]-1e-8:
                    winner=mate;action=3
            results[i,j],guide[i,j]=winner,action
    paired=[]
    i,j=n,m
    while i and j:
        step=guide[i,j]
        if step==3:
            paired.append(Matched(i-1,j-1,float(returned[j-1]-first[i-1])))
            i-=1;j-=1
        elif step==2:
            j-=1
        else:
            i-=1
    return list(reversed(paired))


def _selected_material_output(regions):
    return {entry.region.key:entry for entry in regions}


def _anchored(ref, config, independent):
    first=number(config.get('repeat_clock_zero_a_ms',0),'First acquisition stage alignment in ms',-1e8,1e8)
    offset=number(config.get('repeat_clock_zero_b_ms',0),'Independent acquisition stage alignment in ms',-1e8,1e8)
    ppm=number(config.get('repeat_clock_relative_rate_ppm',0),'Relative independent camera clock drift',-15000,15000)
    return ref.native_ms-first, (independent.native_ms-offset)*(1+ppm/1e6), [first,offset,ppm]


def _same_subject(case,witness):
    if case.specimen!=witness.specimen:
        raise Error('An independent draw comparison must refer to the same declared material specimen.')
    if case.version==witness.version:
        raise Error('Select a genuinely separate recorded strain sequence as a repeat witness.')
    left={(row.image_sha,row.capture.clock_ns) for row in case.timeline}
    right={(row.image_sha,row.capture.clock_ns) for row in witness.timeline}
    if left&right:
        raise Error('An independent draw comparison repeats one or more original exposures from the first run.')


def _geometry_diff(first,second,case_a,case_b):
    box1=first.region.native; box2=second.region.native
    points_a=case_a.sensor.mm(np.array([[box1.x0,box1.y0],[box1.x1-1,box1.y1-1]]))
    points_b=case_b.sensor.mm(np.array([[box2.x0,box2.y0],[box2.x1-1,box2.y1-1]]))
    return float(np.linalg.norm(points_a-points_b,axis=1).max())


def _deviations(pairs, first_val, return_val, first_noise, return_noise, site_length):
    observed=[]
    for pair in pairs:
        a,b=pair.first,pair.repeat
        difference=return_val[b]-first_val[a]
        sigma=np.hypot(first_noise[a],return_noise[b])/max(site_length,1e-7)
        observed.append((difference,sigma))
    return np.asarray(observed,dtype=float).reshape((-1,2))


def _limits_read(values, noise, tolerance, count, conf):
    if len(values)<count:
        return 'hold','too few independently observed paired stations',None,None
    errors=abs(values)
    leeway=noise*conf
    least=max(0,float(np.max(errors-leeway)))
    greatest=float(np.max(errors+leeway))
    if least>tolerance:
        return 'reject','matched native orientations or material strain differ beyond the independent tolerance',least,greatest
    if greatest<=tolerance:
        return 'accept','all physically matched measurements meet the original repeatability tolerance',least,greatest
    return 'hold','measurement uncertainty overlaps the repeatability tolerance',least,greatest


def assess_repeatability(case, other, config):
    if other is None:
        raise Error('Choose a separate clocked material study for the repeat comparison.')
    _same_subject(case,other)
    original_settings=object_(config.get('first_tracking',config),'First original material tracking settings')
    repeat_settings=object_(config.get('repeat_tracking',config),'Second original material tracking settings')
    source, regions = measure_paths(case,original_settings)
    echo, compared = measure_paths(other,repeat_settings)
    first_time, second_time, timing = _anchored(source,config,echo)
    available=_selected_material_output(compared)
    skew=number(config.get('maximum_matched_time_difference_ms',3.7),'Permitted paired original clock skew in ms',.00001,1e8)
    needed=integer(config.get('required_repeated_samples',3),'Minimum compared native strain samples',1,80)
    threshold=number(config.get('maximum_path_strain_difference',.0075),'Ordinary repeated material strain tolerance',1e-6,1.)
    confidence=number(config.get('repeat_uncertainty_multiple',2),'Confidence multiplier applied to estimated material strain',0,12)
    check_native=boolean(config.get('verify_original_physical_location',True),'Check same physical material window')
    geometry_limit=number(config.get('max_original_material_window_disagreement_mm',.65),
                          'Maximum original physical window mismatch',1e-7,500)
    evidence=[]
    arrays={}
    for index, first in enumerate(regions):
        second=available.get(first.region.key)
        if second is None:
            evidence.append({'material_region':first.region.key,'result':'hold','reason':'Independent capture did not contain the named material location.'})
            continue
        geometry_gap=_geometry_diff(first,second,case,other)
        if check_native and geometry_gap>geometry_limit:
            evidence.append({'material_region':first.region.key,'result':'hold','reason':'Original physical region projection is too different for a direct comparison.',
                             'physical_window_disagreement_mm':finite(geometry_gap)})
            continue
        a,a_residual=_flow_axis(first,config)
        b,b_residual=_flow_axis(second,config)
        paired=monotonic_match(first_time,second_time,skew,np.isfinite(a),np.isfinite(b))
        pitch=case.sensor.pitch
        extents=(first.region.native.width*pitch[0],first.region.native.height*pitch[1])
        errors=_deviations(paired,a,b,a_residual,b_residual,max(extents))
        status,reason,low,high=_limits_read(errors[:,0],errors[:,1],threshold,needed,confidence)
        witnesses=[]
        for picked,error in zip(paired,errors,strict=True):
            f,r=picked.first,picked.repeat
            witnesses.append({'first_original_frame':source.frame_list[f].key,'later_original_frame':echo.frame_list[r].key,
                              'first_camera_absolute_time_ns':str(source.native_ns[f]),'later_camera_absolute_time_ns':str(echo.native_ns[r]),
                              'absolute_elapsed_skew_ms':finite(abs(picked.delta)), 'first_original_strain':finite(a[f]),
                              'independent_original_strain':finite(b[r]),'signed_difference':finite(error[0]),
                              'estimated_pair_uncertainty_strain':finite(error[1])})
        evidence.append({'material_region':first.region.key,'result':status,'reason':reason,'native_material_window_edge_delta_mm':finite(geometry_gap),
                         'table_of_repeat_reads':witnesses,'matched_original_count':len(witnesses),'unmatched_original_observations':int(np.count_nonzero(np.isfinite(a)))-len(witnesses),
                         'unmatched_independent_observations':int(np.count_nonzero(np.isfinite(b)))-len(witnesses),
                         'maximum_supported_absolute_repeat_difference_bounds':[finite(low),finite(high)]})
        arrays[f'material_{index}_paired_strain_delta_and_std']=errors
        arrays[f'material_{index}_selected_frames_ab']=np.array([[item.first,item.repeat] for item in paired],dtype=int).reshape((-1,2))
    summaries=[record['result'] for record in evidence]
    report={'material_subject':case.specimen,'source_case':case.key,'independent_case':other.key,
            'recorded_stage_alignment_controls':timing,'maximum_original_skew_ms':skew,'repeat_tolerance':threshold,
            'required_native_pairs':needed,'site_repeat_results':evidence,
            'final_repeat_status':'reject' if 'reject' in summaries else 'hold' if 'hold' in summaries else 'accept'}
    return report,arrays
