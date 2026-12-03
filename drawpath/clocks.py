"""Calibrate camera and independent load timestamps from actual common pulse receipts."""

from dataclasses import dataclass

import numpy as np

from .contracts import Error, boolean, finite, ident, list_, number, vector
from .instruments import optional_scalar, source_clock, table


@dataclass(frozen=True)
class Pulse:
    key: str
    camera: int
    source: int
    jitter: float

    def public(self):
        return {'original_sync_pulse': self.key, 'camera_clock_ns': str(self.camera),
                'independent_clock_ns': str(self.source), 'reported_uncertainty_ns': finite(self.jitter)}


def _parse_sync(case):
    raw = case.asset('sync',required=True)
    columns=['id','camera_time_ns','instrument_time_ns']
    output=[]
    for row in table(raw,columns,maximum=220):
        key=ident(row['id'],'External synchronization pulse')
        time=source_clock(row['camera_time_ns'],'Observed camera synchronization time')
        independent=source_clock(row['instrument_time_ns'],'Independent pulse clock observation')
        jitter=optional_scalar(row.get('pulse_jitter_ns'),'Measured pulse synchronization uncertainty',1,1e10)
        output.append(Pulse(key,time,independent,1 if jitter is None else jitter))
    unique_ids={p.key for p in output}
    if len(unique_ids)!=len(output):
        raise Error('A synchronization pulse identifier has multiple original records.')
    output.sort(key=lambda p:p.camera)
    if any(a.camera>=b.camera or a.source>=b.source for a,b in zip(output,output[1:])):
        raise Error('Observed common pulses cannot reorder on either independent clock.')
    return output


@dataclass(frozen=True)
class ClockMap:
    origin_camera: int
    origin_source: int
    intercept: float
    slope: float
    residual_sigma: float
    calibrated_span_camera: tuple
    variance: np.ndarray

    def transform(self, local):
        return self.origin_source + int(round(self.intercept+(int(local)-self.origin_camera)*self.slope))

    def predicted_uncertainty(self,local):
        design=np.array([1.,float(local-self.origin_camera)])
        return np.sqrt(max(0,design@self.variance@design)+self.residual_sigma**2)

    def public(self):
        return {'first_clock_is_camera':True,'reference_camera_origin_ns':str(self.origin_camera),
                'independent_clock_origin_ns':str(self.origin_source),'fitted_intercept_ns':finite(self.intercept,4),
                'fitted_rate_change_ppm':finite((self.slope-1)*1e6,6),'fitted_residual_sigma_ns':finite(self.residual_sigma,4),
                'verified_original_camera_interval_ns':[str(key) for key in self.calibrated_span_camera]}


def _fit_pulses(fitted, fit_drift, max_offset, max_rate):
    if len(fitted)<(3 if fit_drift else 2):
        raise Error('Select enough measured common pulses before calibrating the clocks.')
    camera0,source0=fitted[0].camera,fitted[0].source
    camera=np.array([p.camera-camera0 for p in fitted],dtype=float)
    independent=np.array([p.source-source0 for p in fitted],dtype=float)
    expected=independent-camera
    scale=max(float(np.ptp(camera)),1.)
    if fit_drift and scale<1e4:
        raise Error('Independent time pulses are too closely spaced for a rate calibration.')
    design=np.column_stack((np.ones_like(camera),camera/scale)) if fit_drift else np.ones((len(camera),1))
    confidence=1/np.array([row.jitter for row in fitted],float)**2
    coef=np.zeros(design.shape[1]); robust=confidence.copy()
    for _ in range(8):
        coeff_est,_,rank,_=np.linalg.lstsq(design*np.sqrt(robust[:,None]),expected*np.sqrt(robust),rcond=None)
        if rank<design.shape[1]:
            raise Error('Camera and reference pulse times do not constrain the requested clock fit.')
        coeff_delta=np.max(abs(coef-coeff_est))
        coef=coeff_est
        residual=expected-design@coef
        over=max(1.,float(np.median(abs(residual)))*1.4826)
        robust=confidence*np.minimum(1.,2.5*over/np.maximum(.001,abs(residual)))
        if coeff_delta<=.001:
            break
    fit_offset=float(coef[0]); rate=float(coef[1]/scale) if fit_drift else 0.
    if abs(fit_offset+source0-camera0)>max_offset or abs(rate)>max_rate/1e6:
        raise Error('Camera-to-instrument estimate exceeds the configured timing correction range.')
    variance=np.zeros((2,2),dtype=float)
    rss=float(np.sum(robust*residual**2))
    internal=np.linalg.pinv((design*robust[:,None]).T@design)*max(1,rss/max(1,len(camera)-len(coef)))
    if fit_drift:
        external=np.diag([1.,1./scale]);variance=external@internal@external.T
    else:
        variance[0,0]=internal[0,0]
    sigma=float(np.sqrt(np.average(residual**2,weights=robust)))
    return ClockMap(camera0,source0,fit_offset,1.+rate,sigma,(fitted[0].camera,fitted[-1].camera),variance)


def assess_sync(case,controls):
    originals=_parse_sync(case)
    chosen=controls.get('held_sync_pulses',[originals[-2].key] if len(originals)>=5 else [])
    held={ident(name,'Held common pulse identity') for name in list_(chosen,'Independent held pulse list',0,80)}
    if held-{item.key for item in originals}:
        raise Error('A held pulse is absent from the original camera-and-instrument observations.')
    fitted=[row for row in originals if row.key not in held]
    check=[row for row in originals if row.key in held]
    drift=boolean(controls.get('fit_independent_clock_drift',True),'Fit measured relative clock rate')
    max_offset=number(controls.get('maximum_absolute_clock_shift_ns',1e12),'Maximum physical timing correction',0,1e16)
    max_rate=number(controls.get('maximum_clock_rate_change_ppm',12000),'Maximum observed drift correction',0,50000)
    threshold=number(controls.get('held_sync_maximum_ns',20000),'Maximum independently confirmed timing residual',1,1e12)
    model=_fit_pulses(fitted,drift,max_offset,max_rate)
    evidence=[]
    all_errors=[]
    for row in originals:
        current=model.transform(row.camera)
        difference=current-row.source
        outside=not model.calibrated_span_camera[0]<=row.camera<=model.calibrated_span_camera[1]
        all_errors.append(difference)
        evidence.append({**row.public(),'predicted_independent_time_ns':str(current),'time_residual_ns':difference,
                         'excluded_from_calibration':row.key in held,'outside_fitted_support_interval':outside,
                         'predicted_uncertainty_ns':finite(model.predicted_uncertainty(row.camera)),
                         'held_pulse_status':('accept' if abs(difference)<=threshold else 'reject') if row.key in held else None})
    rejected=any(row['held_pulse_status']=='reject' for row in evidence)
    return model,{'clock_fit':model.public(),'independent_pulse_evidence':evidence,
                  'common_pulses_held':len(check),'cross_clock_acceptance_threshold_ns':threshold,
                  'status':'rejected clock witness' if rejected else 'verified' if check else 'fit only'},np.array(all_errors)


def corrected_observations(case,controls,raw_times):
    model,stat,residuals=assess_sync(case,controls)
    allow=boolean(controls.get('allow_uncalibrated_camera_edge',False),'Permit explicitly unverified clock extrapolation')
    values=[]
    for ticks in raw_times:
        known=model.calibrated_span_camera[0]<=ticks<=model.calibrated_span_camera[1]
        if stat['status']=='rejected clock witness' or (not known and not allow):
            values.append((None,None,'original common pulses did not verify this camera time'))
        else:
            values.append((model.transform(ticks),model.predicted_uncertainty(ticks),
                           'inside original common timing range' if known else 'operator enabled unverified extrapolation'))
    return values,stat,residuals
