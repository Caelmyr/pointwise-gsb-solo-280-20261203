"""Measure speckle frequency and repeated-pattern ambiguity inside a native camera window."""

import numpy as np
from scipy import signal

from .contracts import Error, finite, integer, number, vector


def _prepare_sensor(frame,sensor,settings):
    window=sensor.window(settings.get('spectral_window',settings.get('window')),'Native speckle frequency inspection',12)
    recorded=frame.roi.intersect(window)
    if recorded is None:
        raise Error('The desired speckle spectrum falls outside the recorded camera frame.')
    source,support=frame.sensor_arrays(sensor,ignored_saturation=True)
    values=window.read_values(source).astype(float)
    valid=window.read_values(support)
    supported=int(np.count_nonzero(valid))
    fraction=number(settings.get('spectrum_minimum_observed_fraction',.40),'Minimum physically observed texture window area',.1,1.)
    if supported<window.area*fraction:
        return None,None,window
    return values,valid,window


def _fourier_components(source,in_use,pitch):
    w1=np.hanning(source.shape[1]);w2=np.hanning(source.shape[0])
    window=w2[:,None]*w1[None,:]
    window*=in_use
    weight=window.sum()
    level=np.sum(source*window)/max(1.e-20,weight)
    spectrum=np.abs(np.fft.fftshift(np.fft.fft2((source-level)*window)))**2
    fy=np.fft.fftshift(np.fft.fftfreq(source.shape[0],pitch[1]));fx=np.fft.fftshift(np.fft.fftfreq(source.shape[1],pitch[0]))
    dx,dy=np.meshgrid(fx,fy)
    radius=np.hypot(dx,dy)
    use=radius>max(abs(fx[1]-fx[0]),abs(fy[1]-fy[0]))*.75
    mass=float(np.sum(spectrum[use]))
    if mass<=1.e-18:
        return spectrum,fx,fy, radius,None
    power=spectrum[use]/mass
    preferred=np.stack((dx[use],dy[use]),axis=1)
    tensor=(preferred*power[:,None]).T@preferred
    variances,tips=np.linalg.eigh(tensor)
    selected=tips[:,1]
    direction=np.degrees(np.arctan2(selected[1],selected[0]))%180
    stats={'weighted_radial_frequency_cycles_per_mm':finite(float(np.sum(radius[use]*power))),
           'frequency_energy_tensor_eigenvalues':vector(variances),
           'preferred_spectral_frequency_angle_deg':finite(direction) if variances[1]>1.15*variances[0] else None,
           'spectral_major_minor_energy_ratio':finite(variances[1]/max(variances[0],1.e-12))}
    return spectrum,fx,fy,radius,stats


def _autocorrelation(frame,native,minimum):
    values=(frame-np.mean(frame[native]))*native
    moving=native.astype(float)
    weights=signal.correlate(moving,moving,mode='full',method='fft').clip(0)
    pair=signal.correlate(values,values,mode='full',method='fft')
    aa=signal.correlate(values**2,moving,mode='full',method='fft').clip(0)
    bb=signal.correlate(moving,values**2,mode='full',method='fft').clip(0)
    maximum=np.sqrt(aa*bb)
    actual=np.full_like(pair,np.nan)
    valid=(weights>=minimum)&(maximum>1.e-12)
    actual[valid]=np.clip(pair[valid]/maximum[valid],-1,1)
    return actual,weights


def _repeated_offsets(values,support,image,pitch,settings):
    max_candidates=integer(settings.get('reported_periodic_peaks',8),'Maximum repeated speckle peaks',1,30)
    min_jump=number(settings.get('minimum_repetition_separation_px',5),'Measured speckle repeat separation pixels',1,300)
    amplitude=number(settings.get('spectrum_repetition_similarity',.64),'Minimum repeated speckle similarity',0,.999999)
    peak=np.where(np.isfinite(values),values,-2.)
    from scipy.ndimage import maximum_filter
    common=maximum_filter(peak,size=5,mode='constant',cval=-2)
    yy,xx=np.indices(peak.shape)
    offset_x=xx-(image.width-1);offset_y=yy-(image.height-1)
    sides=(offset_y>0)|((offset_y==0)&(offset_x>0))
    keep=sides&(peak>=amplitude)&(peak==common)&(np.hypot(offset_x,offset_y)>=min_jump)
    pairs=np.argwhere(keep)
    weight=[(int(x),int(y),float(peak[y,x])) for y,x in pairs]
    chosen=sorted(weight,key=lambda a:(-a[2],np.hypot(offset_x[a[1],a[0]],offset_y[a[1],a[0]])))[:max_candidates]
    response=[]
    for x,y,pwr in chosen:
        displacement=np.array([offset_x[y,x],offset_y[y,x]])
        distance=displacement*pitch
        response.append({'original_repeat_lag_xy_pixels':displacement.tolist(),'physical_repeat_offset_mm':vector(distance),
                         'possible_period_length_mm':finite(np.linalg.norm(distance)),'normalized_speckle_repeat_score':finite(pwr),
                         'original_common_native_pair_count':int(round(support[y,x]))})
    return response


def _radial_profile(frequencies,power,settings):
    maximum=float(np.max(frequencies))
    bands=integer(settings.get('radial_spectrum_bands',15),'Number of radial frequency bands',5,50)
    width=maximum/bands
    edges=np.arange(bands+1)*width
    bins=np.minimum(np.floor(frequencies/width).astype(int),bands-1)
    total_by=np.bincount(bins.ravel(),weights=power.ravel(),minlength=bands)
    mass=float(total_by.sum())
    return [{'axis_lower_cycles_per_mm':finite(edges[i]),'axis_upper_cycles_per_mm':finite(edges[i+1]),
             'relative_psd_energy':None if not mass else finite(total_by[i]/mass)} for i in range(bands)]


def frequency_metrics(frame,sensor,settings):
    source,covered,window=_prepare_sensor(frame,sensor,settings)
    if source is None:
        return {'status':'speckle frequency requires wider native camera support','original_window_xyxy':window.public()},{}
    spectral,fx,fy,radius,summary=_fourier_components(source,covered,sensor.pitch)
    threshold=number(settings.get('spectrum_minimum_repeat_overlap_fraction',.45),'Original pair support for repeated speckle',.12,1.)
    required=int(np.ceil(np.sum(covered)*threshold))
    lags,weights=_autocorrelation(source,covered,required)
    repeated=_repeated_offsets(lags,weights,window,sensor.pitch,settings)
    report={'original_window_xyxy':window.public(),'camera_native_samples_in_spectrum':int(np.sum(covered)),
            'status':'observed periodic texture candidates' if repeated else 'no strong observed repeated texture lag',
            'observed_speckle_orientation':summary,'repeated_texture_lags':repeated,
            'radial_normalized_texture_power':_radial_profile(radius,spectral,settings),
            'minimum_paired_original_sites_in_autocorrelation':required}
    return report,{'power_spectrum':spectral,'frequency_x_per_mm':fx,'frequency_y_per_mm':fy,
                   'camera_speckle_autocorrelation':lags,'original_support_pair_counts':np.rint(weights).astype(int)}
