"""Map trace lines and measured cut windows through the supported material mesh."""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from .contracts import Error, finite, ident, list_, matrix, number, object_, point, vector


EPSILON=1e-8


def cross(a,b):
    return float(a[0]*b[1]-a[1]*b[0])


def signed_area(points):
    swept=0.
    for a,b in zip(points,np.roll(points,-1,axis=0),strict=True):
        swept += cross(a,b)
    return swept/2


def _oriented_polygon(raw):
    nodes=np.array([point(anchor,'Native cut-window point') for anchor in list_(raw,'Native cut-window polygon',3,24)])
    if len({tuple(row) for row in nodes})!=len(nodes):
        raise Error('A material cut boundary must contain different measured positions.')
    surface=signed_area(nodes)
    if abs(surface)<EPSILON:
        raise Error('The proposed material boundary has no measurable original area.')
    if surface<0:
        nodes=nodes[::-1]
    for i,p in enumerate(nodes):
        tail=nodes[(i+1)%len(nodes)]
        if min(cross(tail-p,other-p) for other in nodes)<-EPSILON:
            raise Error('Use a non-crossing convex polygon for this physical material cut.')
    return nodes


def _cancelled_edges(poly):
    work=[]
    for cursor in poly:
        if not work or np.linalg.norm(cursor-work[-1])>EPSILON:
            work.append(cursor)
    if len(work)>1 and np.linalg.norm(work[-1]-work[0])<=EPSILON:
        work.pop()
    return np.asarray(work,dtype=float).reshape((-1,2))


def _overlap_clip(subject, cutter):
    end=np.asarray(subject,dtype=float)
    for i,edge in enumerate(cutter):
        forward=cutter[(i+1)%len(cutter)]-edge
        if len(end)<3:
            return np.empty((0,2))
        next_loop=[]
        for a,b in zip(end,np.roll(end,-1,axis=0),strict=True):
            q,r=cross(forward,a-edge),cross(forward,b-edge)
            keep_a,keep_b=q>=-EPSILON,r>=-EPSILON
            if keep_a:
                next_loop.append(a)
            if keep_a!=keep_b and abs(q-r)>EPSILON:
                next_loop.append(a+(b-a)*float(np.clip(q/(q-r),0,1)))
        end=_cancelled_edges(next_loop)
    return end


def _line_clip(a,b,poly):
    lo,hi=0.,1.
    change=b-a
    for i,here in enumerate(poly):
        slope=poly[(i+1)%len(poly)]-here
        left=cross(slope,a-here)
        powered=cross(slope,change)
        if abs(powered)<=EPSILON:
            if left<-EPSILON:
                return None
            continue
        allowed=-left/powered
        if powered>0:
            lo=max(lo,allowed)
        else:
            hi=min(hi,allowed)
        if lo>=hi-EPSILON:
            return None
    return lo,hi


@dataclass(frozen=True)
class Plane:
    index: int
    ids: tuple
    to_current: np.ndarray
    zero: np.ndarray
    points: np.ndarray
    physical_source: np.ndarray
    physical_target: np.ndarray

    def moved(self, native_points):
        return np.asarray(native_points)@self.to_current+self.zero


def _mesh_planes(faces,family):
    out=[]
    for i,face in enumerate(faces):
        if not face.usable:
            continue
        order=np.array(face.corners)
        native=family.anchors_px[order]
        if signed_area(native)<0:
            order=order[::-1]
            native=family.anchors_px[order]
        target=family.target_mm[order]
        in_a=family.initial_mm[order]
        mat=np.column_stack((native[1]-native[0],native[2]-native[0])).T
        mapped=np.column_stack((target[1]-target[0],target[2]-target[0])).T
        warp=np.linalg.solve(mat,mapped)
        offset=target[0]-native[0]@warp
        out.append(Plane(i,tuple(order.tolist()),warp,offset,native,in_a,target))
    return out


def _mapped_source(marks,family):
    calibration,origin=family.initial_transform
    return np.asarray(marks)@calibration.T+origin


def _duplicate_phases(steps):
    found=[]
    seen=[]
    for lo,hi,face in sorted(steps,key=lambda line:(line[0],line[1],line[2].index)):
        start=lo
        # A segment along a common triangle boundary is geometrically shared.
        for left,right in seen:
            if left<=start+EPSILON and right>start:
                start=min(hi,right)
        if hi-start>EPSILON:
            found.append((start,hi,face))
            seen.append((start,hi))
    return found


def trace_line(observation,planes,family):
    label=ident(observation.get('id'),'Material trace identity')
    a=np.array(point(observation.get('from'),'Original trace start'))
    b=np.array(point(observation.get('to'),'Original trace end'))
    if np.linalg.norm(a-b)<=EPSILON:
        raise Error('A physical trace requires two different original positions.')
    direction=b-a
    first, last=_mapped_source([a,b],family)
    nominal_length=float(np.linalg.norm(last-first))
    nearby=[]
    for face in planes:
        pick=_line_clip(a,b,face.points)
        if pick is not None:
            nearby.append((*pick,face))
    hits=_duplicate_phases(nearby)
    qualified=[]
    measured_mm=0.
    witnessed_mm=0.
    unavailable=[]
    previous=0.
    for low,high,plane in hits:
        if previous<low-EPSILON:
            unavailable.append([finite(previous),finite(low)])
        left,right=np.array([a+direction*low,a+direction*high])
        m,n=plane.moved([left,right])
        moved=float(np.linalg.norm(n-m))
        old=nominal_length*(high-low)
        measured_mm+=moved
        witnessed_mm+=old
        qualified.append({'original_fraction_span':vector([low,high]),'native_source_start':vector(left),'native_source_end':vector(right),
                          'observed_material_target_start_mm':vector(m),'observed_material_target_end_mm':vector(n),
                          'first_original_distance_mm':finite(low*nominal_length), 'later_trace_length_mm':finite(moved),
                          'comparative_engineering_extension':finite(moved/old-1),'material_triangle_id':plane.index})
        previous=max(previous,high)
    if previous<1-EPSILON:
        unavailable.append([finite(previous),1.])
    return {'id':label,'original_trace_sensor_xy':matrix([a,b]),'original_trace_full_length_mm':finite(nominal_length),
            'qualified_material_intervals':qualified,'unavailable_along_line':unavailable,
            'observed_original_trace_length_mm':finite(witnessed_mm),'traced_current_length_mm':finite(measured_mm),
            'supported_fraction_original_length':finite(witnessed_mm/nominal_length),
            'extension_integrated_over_observed_material':None if witnessed_mm<=EPSILON else finite(measured_mm/witnessed_mm-1)}


def trace_window(observation,planes,family):
    title=ident(observation.get('id'),'Material cut-window name')
    raw=_oriented_polygon(observation.get('vertices'))
    expected=abs(signed_area(_mapped_source(raw,family)))
    members=[]
    initial=0.
    target=0.
    for plane in planes:
        common=_overlap_clip(raw,plane.points)
        if len(common)<3:
            continue
        initial_vertices=_mapped_source(common,family)
        location=plane.moved(common)
        old=abs(signed_area(initial_vertices))
        next_=abs(signed_area(location))
        if min(old,next_)<EPSILON:
            continue
        initial+=old
        target+=next_
        members.append({'accepted_triangle_id':plane.index,'actual_physical_area_before_mm2':finite(old),'physical_area_after_mm2':finite(next_),
                        'physical_area_change':finite(next_/old-1),'original_overlap_polygon_xy':matrix(common),
                        'target_observed_polygon_mm':matrix(location)})
    if actual := bool(initial>EPSILON):
        increase=finite(target/initial-1)
    else:
        increase=None
    return {'id':title,'inspection_window_sensor_xy':matrix(raw),'full_original_polygon_area_mm2':finite(expected),
            'observed_area_in_original_mm2':finite(initial),'observed_area_in_current_mm2':finite(target),
            'observed_original_area_fraction':finite(initial/expected) if expected>EPSILON else None,
            'material_area_change_over_qualified_fragments':increase,'qualified_polygon_fragments':members,
            'original_material_observation_present':actual}


def calculate_material_routes(faces,family,settings):
    lines=[object_(raw,'Independent material trace') for raw in list_(settings.get('material_lines',[]),'Material trace windows',0,25)]
    windows=[object_(raw,'Material surface cut window') for raw in list_(settings.get('material_polygons',[]),'Material cut profiles',0,20)]
    if not lines and not windows:
        return None
    count=len(lines)+len(windows)
    if count*len(faces)>23000:
        raise Error('Reduce inspection traces or sampling mesh size to keep the measured set within the operation capacity.',413)
    planes=_mesh_planes(faces,family)
    rows=[trace_line(data,planes,family) for data in lines]
    polygons=[trace_window(data,planes,family) for data in windows]
    return {'physical_line_transfers':rows,'physical_cut_area_transfers':polygons,
            'source_coverage_scope':'Only original regions owned by directly supported correspondence triangles were transferred.'}
