"""Measure a separate trim and pull witness from photographed endpoint marks."""

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from .contracts import Error, boolean, finite, ident, integer, list_, number, object_, point, unique, vector
from .geometry import declared_coordinate_transform


@dataclass
class Endpoint:
    given: tuple
    measured: object
    rms: float | None
    confidence: float
    status: str
    patch_support: int

    @property
    def valid(self):
        return self.measured is not None

    def public(self):
        return {'declared_original_xy': vector(self.given),
                'original_endpoint_xy': None if self.measured is None else vector(self.measured),
                'weighted_width_pixels': finite(self.rms), 'contrast_fraction': finite(self.confidence),
                'observed_endpoint_patch_pixels': self.patch_support, 'status': self.status}


@dataclass
class Span:
    key: str
    baseline: float
    expected_axis: np.ndarray
    max_rotation: float
    min_reserve: float
    error_px: float
    left: Endpoint
    right: Endpoint

    def evaluate(self, linear):
        if not self.left.valid or not self.right.valid:
            return None, None, None, 'hold', 'One or both original physical endpoint prints are not resolved.'
        disparity = np.subtract(self.right.measured,self.left.measured)
        physical = linear @ disparity
        length = np.linalg.norm(physical)
        uncertainty_mm = np.linalg.norm(linear,2) * self.error_px * np.sqrt(2)
        reserve = (length/self.baseline-1) * 1e6
        span = np.array([reserve-uncertainty_mm/self.baseline*1e6, reserve+uncertainty_mm/self.baseline*1e6])
        angle = np.degrees(np.arctan2(np.linalg.det(np.stack((self.expected_axis,physical))), self.expected_axis @ physical))
        if abs(angle) > self.max_rotation:
            return length, span, angle, 'hold', 'Observed endpoint axis rotates outside the directly comparable physical pull direction.'
        if span[1] < self.min_reserve:
            return length, span, angle, 'reject', 'Original optical reserve is below the requested physical threshold.'
        if span[0] >= self.min_reserve:
            return length, span, angle, 'accept', 'Original photographed endpoint reserve exceeds the requested threshold.'
        return length, span, angle, 'hold', 'Original measurement uncertainty spans the required pull reserve.'

    def public(self, model):
        determined, confidence, angle, status, reason = self.evaluate(model)
        return {'material_track':self.key,'required_minimum_reserve_microstrain':self.min_reserve,
                'original_length_before_pull_mm':finite(self.baseline),'observed_span_after_pull_mm':finite(determined),
                'observed_pull_axis_angle_deg':finite(angle),'maximum_axis_rotation_deg':self.max_rotation,
                'exact_pictured_endpoint1':self.left.public(),'exact_pictured_endpoint2':self.right.public(),
                'measured_reserve_microstrain':None if confidence is None else finite(np.mean(confidence)),
                'possible_measured_interval_microstrain':None if confidence is None else vector(confidence),
                'optical_result':status,'reason':reason}


def _local(frame, x, y, radius):
    if not frame.roi.contains(x,y,radius):
        return None, None, None
    ox,oy=x-radius,y-radius
    ix,iy=ox-frame.roi.x0,oy-frame.roi.y0
    return frame.values[iy:iy+2*radius+1,ix:ix+2*radius+1], frame.supported[iy:iy+2*radius+1,ix:ix+2*radius+1], (ox,oy)


def _connected_blob(gray, covered, given, minimum, bright):
    background = float(np.quantile(gray[covered], .3 if bright else .7))
    direction = gray.astype(float)-background if bright else background-gray.astype(float)
    distance = np.hypot(*np.subtract(np.indices(gray.shape)[::-1],np.array(given)[:,None,None]))
    candidate = covered & (direction>minimum) & (distance <= max(gray.shape)*.49)
    numbered, total = ndimage.label(candidate)
    if total == 0:
        return None
    options = []
    for code, bounds in enumerate(ndimage.find_objects(numbered),1):
        image_slice=numbered[bounds]==code
        selected=np.nonzero(image_slice)
        if len(selected[0])<3:
            continue
        region=direction[bounds][image_slice]-minimum
        yy,xx=selected[0]+bounds[0].start,selected[1]+bounds[1].start
        position=np.column_stack((xx,yy))
        rows=np.average(position,axis=0,weights=region)
        rms=np.sqrt(np.average(np.linalg.norm(position-rows,axis=1)**2,weights=region))
        center_gap=float(np.linalg.norm(rows-given))
        contrast=minimum+float(np.max(region))
        unusable_edge=not covered[tuple(np.rint(rows[::-1]).astype(int))]
        if not unusable_edge:
            options.append((center_gap,rows,rms,contrast))
    if not options:
        return None
    options.sort(key=lambda pair:pair[0])
    if len(options)>1 and options[1][0]-options[0][0]<.55:
        return None
    return options[0]


def read_endpoint(frame, location, controls):
    label=point(location,'Material pull endpoint position')
    radius=integer(controls.get('pull_marker_radius_px',7),'Original pull mark radius',3,25)
    minimum=number(controls.get('pull_mark_minimum_contrast',.13),'Minimum sensor contrast at pull mark',.004,1.)
    minimum_support=number(controls.get('pull_marker_minimum_native_fraction',.84),'Minimum original endpoint neighborhood',.3,1.)
    bright=boolean(controls.get('bright_pull_marker',False),'Bright photographed pull marks')
    x,y=(int(round(v)) for v in label)
    values,supported,origin=_local(frame,x,y,radius)
    if values is None:
        return Endpoint(label,None,None,0,'marker window extends outside the original camera region',0)
    count=int(np.count_nonzero(supported))
    if count<values.size*minimum_support:
        return Endpoint(label,None,None,0,'marker window masked in original capture',count)
    seed=np.subtract(label,origin)
    if not supported[tuple(np.rint(seed[::-1]).astype(int))]:
        return Endpoint(label,None,None,0,'declared endpoint falls under the recorded mask',count)
    ranked=_connected_blob(values,supported,seed,minimum*frame.saturation,bright)
    if ranked is None:
        return Endpoint(label,None,None,0,'no unique contrast component at the actual marker',count)
    gap,measured,rms,contrast=ranked
    if gap>radius*.82:
        return Endpoint(label,None,None,finite(contrast/frame.saturation),'original endpoint differs too much from its marked position',count)
    return Endpoint(label,measured+origin,float(rms),float(contrast/frame.saturation),'resolved independently photographed pull mark',count)


def read_spans(case, frame, config, linear):
    assigned = config.get('pull_spans', case.dictionary.get('optical_pull_spans', []))
    span_records=[]
    for raw in list_(assigned,'Independent photographed pull spans',1,35):
        body=object_(raw,'Independent photographed pull span')
        key=ident(body.get('id'),'Pull material location')
        front=point(body.get('front_original_xy'),'First independent pull mark')
        back=point(body.get('back_original_xy'),'Second independent pull mark')
        vector_axis = linear @ np.subtract(back,front)
        ancestor=np.asarray(point(body.get('axis',vector_axis.tolist()),'Reference physical pull direction'))
        size=np.linalg.norm(ancestor)
        if size<=1e-6:
            raise Error('The independently photographed physical pull span needs a nonzero original direction.')
        original=number(body.get('before_span_mm'),'Physical reference span before the next pull',.001,1e6)
        criterion=number(body.get('minimum_reserve_microstrain',13350),'Minimum usable material extension',-1e8,1e8)
        tolerance=number(body.get('marker_error_px',.04),'Original endpoint localization tolerance',.0001,20)
        angle=number(body.get('maximum_axis_rotation_deg',8),'Maximum pull alignment change',.001,180)
        span_records.append(Span(key,original,ancestor/size,angle,criterion,tolerance,
                                 read_endpoint(frame,front,{**config,**body}), read_endpoint(frame,back,{**config,**body})))
    unique([entry.key for entry in span_records],'Independent photographed track identities')
    return span_records


def inspect_optical_pull(case, frame, config):
    linear, position = declared_coordinate_transform(case.sensor,config)
    pairs=read_spans(case,frame,config,linear)
    readings=[reading.public(linear) for reading in pairs]
    result={'independent_original_frame':frame.ref(),'instrument_capture_id':case.key,'physical_calibration_origin_mm':vector(position),
            'actual_material_span_witnesses':readings,
            'status':'ordinary independent witness' if readings else 'waiting for independently pictured pull marks'}
    locations=np.full((len(pairs),2,2),np.nan)
    physical=np.full_like(locations,np.nan)
    for idx,mark in enumerate(pairs):
        for end,endpoint in enumerate((mark.left,mark.right)):
            if endpoint.valid:
                locations[idx,end]=endpoint.measured
                physical[idx,end]=linear@endpoint.measured+position
    values={'recorded_pull_sensor_endpoints_xy':locations,'recorded_pull_physical_endpoints_mm':physical,
            'measured_pull_span_mm':np.array([np.nan if row['observed_span_after_pull_mm'] is None else row['observed_span_after_pull_mm'] for row in readings]),
            'reported_pull_microstrain':np.array([np.nan if row['measured_reserve_microstrain'] is None else row['measured_reserve_microstrain'] for row in readings])}
    return result,values
