"""Admit typed detector stacks without silently rescaling or inventing unsupported rows."""

from io import BytesIO
from zipfile import BadZipFile, ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np
from numpy.lib import format as numpy_format

from .contracts import (Error, MAX_BYTES, MAX_EXPANSION, MAX_FRAMES, MAX_PIXELS, MAX_PIXELS_TOTAL, Sensor, SCHEMA,
                        boolean, canonical, ident, list_, object_, text, timestamp, unique)
from .originals import archive_index, member, png, zip_reader


ARRAY_MEMBER_SETS = {
    'intensity': ('pixels','frames','images'),
    'support': ('support','mask','valid'),
    'time': ('clock_ns','camera_ns','time_ns'),
    'roi': ('sensor_roi','roi','roi_xyxy'),
    'exposure': ('exposure_ns',),
}


def _type_npy(raw, label, max_bytes):
    if len(raw)>max_bytes:
        raise Error(f'Native array {label} exceeds its byte allowance.',413)
    capture=BytesIO(raw)
    try:
        version=numpy_format.read_magic(capture)
        if version==(1,0):
            shape,order,types=numpy_format.read_array_header_1_0(capture)
        elif version==(2,0):
            shape,order,types=numpy_format.read_array_header_2_0(capture)
        else:
            raise Error('Supply an unstructured NumPy array stored in the version 1 or 2 NPY format.')
    except (ValueError,OSError,EOFError) as problem:
        if isinstance(problem,Error):
            raise
        raise Error(f'Native array {label} has an unreadable format header.') from problem
    cells=1
    if len(shape)>3 or len(shape)<1:
        raise Error(f'Native array {label} requires one to three finite detector dimensions.')
    for edge in shape:
        if not 1<=edge<=MAX_PIXELS:
            raise Error(f'Native array {label} exceeds the supported detector shape.')
        cells*=edge
        if cells>MAX_PIXELS_TOTAL:
            raise Error(f'Native array {label} exceeds the tiny laboratory sequence budget.',413)
    if types.kind not in 'uib' or not types.isnative:
        raise Error(f'Native array {label} must contain plain native-endian integer or Boolean data.')
    count_bytes=types.itemsize*cells
    if count_bytes!=len(raw)-capture.tell() or count_bytes>max_bytes:
        raise Error(f'Actual typed payload length for {label} does not match the target detector array.')
    return np.frombuffer(capture.getbuffer(),dtype=types,count=cells,offset=capture.tell()).reshape(shape,order='F' if order else 'C')


def _arrays(raw):
    data={}
    with zip_reader(raw,MAX_BYTES) as archive:
        entries=archive_index(archive,MAX_EXPANSION,MAX_BYTES,max_members=20)
        for label,aliases in ARRAY_MEMBER_SETS.items():
            matching=[entry+'.npy' for entry in aliases if entry+'.npy' in entries]
            if len(matching)>1:
                raise Error(f'Native stack declares redundant arrays for {label}.')
            if matching:
                supplied=member(archive,entries,matching[0],MAX_BYTES)
                data[label]=_type_npy(supplied,label,MAX_BYTES)
    missing={'intensity','time'}-set(data)
    if missing:
        raise Error('A typed detector stack requires intensity and nanosecond clock arrays.')
    return data


def _radiometry(stack):
    if stack.ndim!=3 or stack.dtype not in (np.uint8,np.uint16):
        raise Error('Native pixels must form an unsigned 8-bit or 16-bit [frame,row,column] detector stack.')
    visitors,h,w=stack.shape
    if not 1<=visitors<=MAX_FRAMES or w*h>MAX_PIXELS or visitors*w*h>MAX_PIXELS_TOTAL:
        raise Error('The typed detector exceeds the supported image and visit size.',413)
    return visitors,h,w


def _support(safe, plane):
    if safe is None:
        return None
    if safe.shape!=plane.shape:
        raise Error('Native original and support arrays must have the same [frame,row,column] dimensions.')
    if safe.dtype==np.bool_:
        return safe
    if safe.dtype!=np.uint8 or not np.all((safe==0)|(safe==255)):
        raise Error('A native typed validity array must use true/false or exact 0/255 codes.')
    return safe==255


def _time(stamps, length):
    if stamps.shape!=(length,) or stamps.dtype.kind not in 'ui':
        raise Error('The native typed detector stack requires one original integer time per frame.')
    clocks=[timestamp(int(value),'Native stack clock') for value in stamps]
    if any(q<=p for p,q in zip(clocks,clocks[1:])):
        raise Error('The typed detector stack chronological order is ambiguous or reversed.')
    return clocks


def _spans(data, length, sensor):
    windows=data.get('roi')
    if windows is None:
        return [sensor.bounds]*length
    if windows.shape!=(length,4) or windows.dtype.kind not in 'ui':
        raise Error('Typed sensor crops require one four-integer sensor window per exposure.')
    return [sensor.window([int(value) for value in item],'Typed camera window') for item in windows]


def _exposures(data,length):
    readings=data.get('exposure')
    if readings is None:
        return [None]*length
    if readings.shape!=(length,) or readings.dtype.kind not in 'ui':
        raise Error('Typed exposure durations require one original integer reading per native frame.')
    values=[int(n) for n in readings]
    if any(not 0<n<=10**12 for n in values):
        raise Error('A native camera exposure duration lies outside its supported nanosecond range.')
    return values


def _secondary_source_record(blob,name):
    info=ZipInfo(name,(2026,1,1,0,0,0))
    info.compress_type=ZIP_DEFLATED
    info.external_attr=0o100644<<16
    return info,blob


def typed_stack(raw,controls):
    options=object_(controls,'Typed detector stack import controls')
    data=_arrays(raw)
    images=data['intensity']
    length,height,width=_radiometry(images)
    cover=_support(data.get('support'),images)
    timestamps=_time(data['time'],length)
    fields=object_(options.get('sensor',{}),'Typed sensor physical dimensions')
    if 'width' in fields and fields['width']!=width or 'height' in fields and fields['height']!=height:
        raise Error('The typed camera dimensions cannot override the detector dimensions.')
    sensor=Sensor.read({**fields,'width':width,'height':height})
    names=options.get('frame_ids',[f'T{i:03d}' for i in range(length)])
    ids=unique([ident(item,'Original typed frame identity') for item in list_(names,'Original typed frame identities',length)],'Typed frame identities')
    segments=_spans(data,length,sensor)
    exposures=_exposures(data,length)
    experiment=ident(options.get('specimen'),'Typed archive physical specimen identity')
    note=text(options.get('title',experiment),'Typed archive title')
    is_program=boolean(options.get('synthetic',False),'Typed original synthetic status')
    fixed=ident(options.get('reference',ids[0]),'Independent reference frame identity')
    if fixed not in ids:
        raise Error('The named original reference frame is absent from this typed archive.')
    source_time=timestamp(options.get('start_clock_ns',timestamps[0]),'Typed camera bench timestamp')
    role_index=object_(options.get('frame_roles',{}),'Original typed camera frame roles')
    roles={ident(name,'Frame receiving a physical role'):kind for name,kind in role_index.items()}
    if set(roles)-set(ids):
        raise Error('One or more typed camera role assignments has no original frame.')
    directory=[]
    destination=BytesIO()
    with ZipFile(destination,'w',compression=ZIP_DEFLATED,compresslevel=4) as package:
        package.writestr(*_secondary_source_record(raw,'original-typed-source.npz'))
        for i,key in enumerate(ids):
            shot=segments[i]
            pixels=images[i][shot.slices]
            local=cover[i][shot.slices] if cover is not None else None
            detector=f'originals/{key}.png'
            package.writestr(*_secondary_source_record(png(pixels),detector))
            support=None
            if local is not None:
                support=f'covers/{key}.png'
                package.writestr(*_secondary_source_record(png(local.astype(np.uint8)*255),support))
            metadata={'id':key,'time_ns':str(timestamps[i]),'exposure_ns':exposures[i],'roi':shot.public(), 'image':detector,
                      'support':support,'reference_before_load':key==fixed,'role':roles.get(key,'trajectory')}
            directory.append(metadata)
        document={'schema':SCHEMA,'label':note,'specimen':experiment,'sensor':sensor.public(),'start_clock_ns':str(source_time),
                  'frames':directory,'synthetic':is_program,'regions':options.get('regions',[]),
                  'original_typed_member':'original-typed-source.npz'}
        package.writestr(*_secondary_source_record(canonical(document),'drawpath.json'))
    return destination.getvalue()
