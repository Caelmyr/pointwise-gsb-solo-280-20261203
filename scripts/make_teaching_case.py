"""Make the explicitly synthetic DrawPath bench reference, independently of capacity fixtures."""
from csv import writer
from io import BytesIO, StringIO
import json
from pathlib import Path
import zipfile

import numpy as np
from PIL import Image
from scipy import ndimage

BASE = Path(__file__).resolve().parents[1] / 'drawpath' / 'fixtures'
W, H = 240, 150
T0 = 17_328_436_224_010_000
PHASES = [(-30,0,0.,0.,0.),(0,1,.012,.001,.004),(31,2,.035,.021,.010),(62,3,.055,.049,.024),
          (95,4,.049,.077,.037),(129,5,.042,.057,.028),(168,6,.033,.032,.030),(205,7,.031,.028,.027)]
SCENE = [(20,14),(218,14),(20,133),(219,133),(118,14)]
Y, X = np.mgrid[:H,:W].astype(float)
TRACES = [('G1', 'North pull junction', 39, .045), ('G2', 'Middle draw section', 75, .073), ('G3', 'South pull junction', 113, .041)]


def png(values):
    buffer = BytesIO()
    Image.fromarray(values).save(buffer, format='PNG')
    return buffer.getvalue()


def csv(fields, rows):
    fp = StringIO(newline='')
    out = writer(fp)
    out.writerow(fields)
    out.writerows(rows)
    return fp.getvalue()


def raw_texture(rng):
    fine = ndimage.gaussian_filter((rng.normal(size=(H,W))>1).astype(float), .84)
    coarse = ndimage.gaussian_filter((rng.normal(size=(H,W))>.9).astype(float), 1.51)
    material = .85 - 1.0*coarse - .7*fine + .045 * np.sin((X+Y)/55)
    return material.clip(.04,.98)


def exposure(material, phase, rng):
    at, k, upper, center, lower = phase
    effects = np.array([upper, center, lower])[:,None,None]
    band_centers = np.array([row[2] for row in TRACES])
    shape = np.exp(-.5 * ((Y[None,...]-band_centers[:,None,None])/15)**6)
    local = np.sum(shape * effects,axis=0)
    shrink = .45 * local
    dye = ndimage.map_coordinates(material,[(Y-75)/(1-shrink)+75, (X-120-.38*k)/(1+local)+120],order=3,mode='nearest')
    dye *= 1 + .01 * k
    for marker_x, marker_y in SCENE:
        distance=np.hypot(X-marker_x,Y-marker_y)
        dye[distance<7]=.85
        dye[distance<2.9]=.13
    noise=rng.normal(0,.002,dye.shape)
    values=(65535*(dye+noise).clip(0,1)).astype(np.uint16)
    mask=np.ones(dye.shape,np.uint8)*255
    if k in (3,4):
        mask[97:117,153:169]=0
    if k in (6,):
        mask[:22,70:96]=0
    return values,mask


def camera_calibration(tzero):
    rows=[]
    for index,height in enumerate([27,43,52,68,85,96,112,125,137,145,150]):
        t=tzero-9800000000+5900000*index
        base=3_005_000 + height*117_480 + (index*371)%9716-5200
        rows.append([index,0,height,t,t+1120000+(index*131)%12231,t+base])
    return csv(['trial','first_row','row_count','command_ns','exposure_ns','ready_again_ns'],rows)


def markers():
    return [{'id':f'M{k+1}', 'native':[x,y], 'world_mm':[x*.084,y*.086], 'radius_px':6,'polarity':'dark'}
            for k,(x,y) in enumerate(SCENE)]


def capture_specs(tzero):
    observations=[]
    for elapsed,i,*_ in PHASES:
        observations.append({'id':f'T{i:02d}', 'time_ns':str(tzero+elapsed*1000000), 'reference_before_load':i==0, 'exposure_ns':1180000,
                             'note':'Unloaded material origin' if i==0 else 'Teaching draw in camera order',
                             'roi':[0,0,W,H], 'image':f'frames/image-{i:02d}.png','support':f'frames/support-{i:02d}.png'})
    return observations


def optical_pull(teaching_noise):
    native=np.full((H,W),56000,dtype=float)
    mask=np.ones((H,W),np.uint8)*255
    widths=(.01460,.01129,.01650)
    specs=[]
    for index,(name,_,y,_) in enumerate(TRACES):
        a=37.; b=a+157*(1+widths[index]); exact=[a,b]
        for x in exact:
            native-=39000*np.exp(-.5*(((X-x)/1.74)**2+((Y-y)/1.36)**2))
        if index==2:
            mask[y-6:y+7,int(b)-6:int(b)+7]=0
        specs.append({'id':name,'front_original_xy':[a,y],'back_original_xy':[b,y],
                      'before_span_mm':157*.084,'minimum_reserve_microstrain':13350,'marker_error_px':.021})
    output=(native+teaching_noise.normal(0,30,native.shape)).clip(0,65535).astype(np.uint16)
    return output,mask,specs


def make_visit(name,tzero,rngseed,title):
    noise=np.random.default_rng(rngseed)
    native=raw_texture(np.random.default_rng(719080))
    regions=[{'id':label,'name':name,'box':[34,y-10,204,y+10],'axis':[1,0]} for label,name,y,_ in TRACES]
    gauges=[{'id':mark,'from':[45,y],'to':[195,y],'maximum_strain':threshold,'axis':[1,0]} for mark,_,y,threshold in TRACES]
    witnesses=[{'id':f'Stationary-{k+1}','native_xy':[x,y], 'known_delta_mm':[0,0], 'survey_sigma_mm':.006} for k,(x,y) in enumerate(SCENE)]
    pull_image,pull_mask,spans=optical_pull(noise)
    pull_time=tzero+4376000000
    observed_frames=capture_specs(tzero)
    observed_frames.append({'id':'PULL-01','time_ns':str(pull_time),'roi':[0,0,W,H],'image':'instrument/pull-native.png',
                            'support':'instrument/pull-support.png','role':'independent pull','note':'Separately acquired photographed material return'})
    description={'schema':'drawpath-native/1','label':title,'specimen':'Lab-D17', 'synthetic':True,
      'sensor':{'width':W,'height':H,'pitch_mm':[.084,.086],'origin_mm':[0,0]},
      'start_clock_ns':str(tzero),'frames':observed_frames,'regions':regions,'gauges':gauges,
      'fixture_markers':markers()[:4],'independent_fixture_markers':markers()[4:],'optical_pull_spans':spans,
      'metrology_witnesses':witnesses,
      'instrument_files':{'readout':'instrument/row-calibration.csv','load':'instrument/load-cell.csv','reserve':'instrument/later-pull.csv',
                          'sync':'instrument/common-pulses.csv','temperature':'instrument/fixture-temperature.csv'}}
    axes=['clock_ns','load_x_mN','load_y_mN']
    independent_offset=18600
    load_rows=[[tzero-30000000+independent_offset,0,0]] + [[tzero+elapsed*1000000+independent_offset,round((e+mid)*18200,2),round(tail*15700,2)]
                                     for elapsed,i,e,mid,tail in PHASES if i]
    next_rows=[[key,pull_time+885000*i,val,err] for i,(key,val,err) in enumerate([('G1',14600,65),('G2',11290,85),('G3',None,75)])]
    next_rows=[['' if value is None else value for value in row] for row in next_rows]
    sync=[[f'Sync-{index+1}',tzero+when*1000000,tzero+when*1000000+independent_offset+noise.integers(-12,13),55]
          for index,when in enumerate([-37,-20,15,40,100,146,220])]
    temperatures=[[tzero+i*37000000,float(27+.3*i)+noise.uniform(-.04,.04)] for i in range(-1,7)]
    with zipfile.ZipFile(BASE/name,'w',zipfile.ZIP_DEFLATED) as archive:
        archive.writestr('drawpath.json',json.dumps(description,indent=2))
        archive.writestr('instrument/row-calibration.csv',camera_calibration(tzero))
        archive.writestr('instrument/load-cell.csv',csv(axes,load_rows))
        archive.writestr('instrument/later-pull.csv',csv(['material_track','inspection_clock_ns','next_stretch_reserve_microstrain','read_uncertainty_microstrain'],next_rows))
        archive.writestr('instrument/common-pulses.csv',csv(['id','camera_time_ns','instrument_time_ns','pulse_jitter_ns'],sync))
        archive.writestr('instrument/fixture-temperature.csv',csv(['clock_ns','fixture_temperature_C'],temperatures))
        archive.writestr('instrument/pull-native.png',png(pull_image))
        archive.writestr('instrument/pull-support.png',png(pull_mask))
        for state,entry in zip(PHASES,observed_frames):
            codes,support=exposure(native,state,noise)
            archive.writestr(entry['image'],png(codes))
            archive.writestr(entry['support'],png(support))
    print(BASE/name)


def main():
    BASE.mkdir(parents=True,exist_ok=True)
    make_visit('drawpath-teaching-d17.zip',T0,719080,'Biaxial bench / Sample D17')
    make_visit('drawpath-teaching-d17-repeat.zip',T0+80_217_600_000,317982,'Biaxial bench / D17 independent repeat')


if __name__=='__main__':
    main()
