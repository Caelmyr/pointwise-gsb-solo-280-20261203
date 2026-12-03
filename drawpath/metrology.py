"""Estimate repeat-image calibration uncertainty from directly observed original references."""

from dataclasses import dataclass

import numpy as np
from scipy.stats import chi2

from .contracts import Error, boolean, finite, integer, list_, matrix, number, object_, point, vector
from .strain import build_family


@dataclass
class Expected:
    name: str
    native: tuple
    truth_mm: np.ndarray
    native_u_px: float
    physical_u_mm: float

    def public(self):
        return {'id':self.name,'original_native_position':vector(self.native),
                'surveyed_displacement_mm':vector(self.truth_mm),'original_coordinate_sigma_px':self.native_u_px,
                'independent_expected_motion_sigma_mm':self.physical_u_mm}


def _default_witness(case,config):
    from .contracts import ident
    raw=config.get('independent_displacement_witnesses',case.dictionary.get('metrology_witnesses',[]))
    before=[]
    for i,item in enumerate(list_(raw,'Known original displacement reference targets',1,95)):
        data=object_(item,'Known original displacement reference')
        where=point(data.get('native_xy'),'Independently set original point')
        if not case.sensor.bounds.contains(*where):
            raise Error('An expected reference position is not on the original sensor.')
        deviation=np.array(point(data.get('known_delta_mm',[0.,0.]),'Externally surveyed displacement'))
        sigma=number(data.get('survey_sigma_mm',.004),'Surveyed movement standard uncertainty (mm)',.0000001,100.)
        position=number(data.get('native_seed_sigma_px',.03),'Original reference marker reading uncertainty',.000001,12.)
        key=ident(data.get('id',f'c{i+1}'),'Independent calibration marker')
        before.append(Expected(key,where,deviation,position,sigma))
    if len({item.name for item in before})!=len(before) or len({item.native for item in before})!=len(before):
        raise Error('The displacement calibration uses a repeated witness identity or duplicate original coordinate.')
    return before


def _weights(samples):
    return 1/np.maximum(1.e-10,np.array([item.physical_u_mm for item in samples])**2)


def _regularized_covariance(raw, baseline, isotropic_floor):
    cov=(raw+raw.T)/2+np.eye(2)*isotropic_floor**2
    if len(baseline):
        cov+=np.mean(np.array(baseline),axis=0)
    diagonal,rotation=np.linalg.eigh(cov)
    if diagonal[0]<isotropic_floor**2:
        cov=(rotation*np.maximum(diagonal,isotropic_floor**2))@rotation.T
    return cov


def _fit_population(samples,errors,estimates,floor):
    count=len(samples)
    if count<3:
        return None
    weight=_weights(samples)
    bias=np.average(errors,axis=0,weights=weight)
    for _ in range(7):
        centered=errors-bias
        spread=np.linalg.norm(centered,axis=1)
        valid_scale=max(floor,np.median(spread)*1.4826)
        adjusted=weight*np.minimum(1.,2.7*valid_scale/np.maximum(1.e-12,spread))
        other=np.average(errors,axis=0,weights=adjusted)
        if np.linalg.norm(other-bias)<1.e-8:
            bias=other
            break
        bias=other
    centered=errors-bias
    covariance=np.atleast_2d(np.cov(centered.T,aweights=adjusted))
    witness_cov=[c for c in estimates if c is not None]
    return bias,_regularized_covariance(covariance,witness_cov,floor)


def _pixel_correspondence_metrics(family,table):
    current=[]
    for idx,item in enumerate(table):
        match=family.correspondence[idx]
        if not match.valid:
            current.append((match,None,None,None)); continue
        candidate=family.displacement[idx]
        delta=candidate-item.truth_mm
        linear=family.target_transform[0]
        fit_cov=None if match.covariance is None else linear@match.covariance@linear.T
        reading_cov=family.initial_transform[0]@family.initial_transform[0].T*item.native_u_px**2
        combined=reading_cov+np.eye(2)*item.physical_u_mm**2
        if fit_cov is not None:
            combined+=fit_cov
        current.append((match,candidate,delta,combined))
    return current


def _ellipsoid(error, covariance,probability):
    score=float(error@np.linalg.solve(covariance,error))
    boundary=float(chi2.ppf(probability,df=2))
    return score<=boundary,score,boundary


def assess_displacement_witnesses(case, original, target, controls):
    declared=_default_witness(case,controls)
    fit_ids={key for key in list_(controls.get('used_displacement_reference_ids',[]),'Displacement fit reference identities',0,90)}
    names={entry.name for entry in declared}
    if fit_ids-names:
        raise Error('A selected displacement fit reference is absent from the original witness declarations.')
    require_stat=boolean(controls.get('compare_with_expected_uncertainty',True),'Include calibration uncertainty assessment')
    probability=number(controls.get('confidence_probability',.95),'Confidence probability',.5,.999)
    baseline=number(controls.get('calibration_error_floor_mm',.002),'Instrument uncertainty floor in mm',1e-7,100.)
    strict=number(controls.get('required_displacement_error_mm',.10),'Absolute original position acceptance in mm',.0000001,250.)
    points,settings=build_family(case.sensor,original,target,controls,references=[item.native for item in declared])
    now=_pixel_correspondence_metrics(points,declared)
    fit_used=[(item,row) for item,row in zip(declared,now,strict=True) if item.name in fit_ids and row[2] is not None]
    error_floor=np.eye(2)*baseline**2
    population=None if not fit_used else _fit_population([row[0] for row in fit_used],np.array([row[1][2] for row in fit_used]),
                                                  [row[1][3] for row in fit_used],baseline)
    evidence=[]; errors=np.full((len(now),2),np.nan); covariance=np.full((len(now),2,2),np.nan)
    bounds=np.full(len(now),np.nan)
    for index,(witness,(report,estimate,delta,base)) in enumerate(zip(declared,now,strict=True)):
        used=witness.name in fit_ids
        record={**witness.public(),'point_role':'fit' if used else 'held independent witness','native_correspondence':report.public()}
        if estimate is None:
            evidence.append({**record,'status':'hold','primary_reason':'The original material point could not be independently located on the target image.'})
            continue
        corrected=delta if population is None else delta-population[0]
        errors[index]=corrected
        total=base+error_floor if population is None else base+population[1]
        covariance[index]=total
        okay,squared,limit=_ellipsoid(corrected,total,probability)
        maximum=float(np.linalg.norm(corrected))
        bounds[index]=maximum
        if used:
            status='fitted'
            why='This witness contributed to the bias and spread estimate and is not an independent check.'
        elif maximum>strict:
            status='reject'
            why='Matched original material motion differs more than the absolute physical tolerance.'
        elif require_stat and not okay:
            status='hold'
            why='Matched original motion is within the physical tolerance but disagrees with the calibrated uncertainty model.'
        else:
            status='accept'
            why='Held original image position agrees with independently declared physical displacement.'
        evidence.append({**record,'observed_physical_move_mm':vector(estimate),'original_difference_mm':vector(delta),
                         'corrected_difference_mm':vector(corrected),'standard_error_covariance_mm2':matrix(total),
                         'joint_confidence_squared_distance':finite(squared),'joint_confidence_squared_limit':finite(limit),
                         'status':status,'primary_reason':why})
    witnesses=[entry['status'] for entry in evidence if entry['point_role']=='held independent witness']
    whole='reject' if 'reject' in witnesses else 'hold' if not witnesses or 'hold' in witnesses else 'verified'
    report={'original_source_frame':original.ref(),'independent_observed_frame':target.ref(),'status':whole,
            'physical_tolerance_for_each_verified_reference_mm':strict,'confidence_probability':probability,
            'estimated_systematic_bias_mm':None if population is None else vector(population[0]),
            'estimated_original_registration_repeat_covariance_mm2':None if population is None else matrix(population[1]),
            'used_verified_original_reference_count':len(fit_used),'held_native_reference_measurements':evidence,
            'ordinary_correlation_controls':settings.public()}
    return report,{'witness_displacement_errors_mm':errors,'witness_physical_covariance_mm2':covariance,
                   'observed_magnitude_native_witness_mm':bounds,'native_original_positions':points.anchors_px}
