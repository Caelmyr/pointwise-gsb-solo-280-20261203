"""Reopen the shipped originals and exercise each DrawPath normal operation offline."""
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import argparse
import hashlib
import importlib.metadata
import json
import platform
import time

import numpy as np

from drawpath.ingestion import typed_stack
from drawpath.originals import admit
from drawpath.reporting import render
from drawpath.strain import strain_state
from drawpath.web import create_app
from drawpath.workbench import CATALOG, calculate, start_settings


def read_json(client, path, method='get', **params):
    response=getattr(client,method)(path,**params)
    if response.status_code not in (200,201):
        raise AssertionError((path,response.status_code,response.get_json()))
    return response.get_json()


def demo_report(output):
    source=Path(__file__).resolve().parents[1]
    files=source/'drawpath'/'fixtures'
    case=admit((files/'drawpath-teaching-d17.zip').read_bytes())
    alternative=admit((files/'drawpath-teaching-d17-repeat.zip').read_bytes())
    defaults=start_settings(case)
    runs={}
    for kind in CATALOG:
        start=time.monotonic()
        report,quantities=calculate(kind,case,defaults[kind],alternative if kind=='repeat' else None)
        img=render(report,case,quantities)
        arr=report['observations']
        output.joinpath(f'normal-{kind}.png').write_bytes(img)
        output.joinpath(f'normal-{kind}.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
        runs[kind]={'preview_sha256':hashlib.sha256(img).hexdigest(),'report_bytes':len(json.dumps(report)),
                    'maximum_report_axes':list(quantities),'elapsed_seconds':round(time.monotonic()-start,5)}
        if kind=='return':
            actual={row['id']:row['later_pull_result'] for row in arr['material_positions']}
            assert actual=={'G1':'accept','G2':'reject','G3':'hold'},actual
        if kind=='strain':
            assert arr['physical_statistics']['measured_patch_count']>40
            assert arr['observed_surface']['supported_reference_surface_mm2']>0
        if kind=='metrology':
            assert arr['status']=='verified'
        if kind=='clocks':
            assert arr['status']=='verified'
        if kind=='repeat':
            assert arr['final_repeat_status']=='accept'
    return case, runs


def retained_archive(case):
    with TemporaryDirectory() as test, TemporaryDirectory() as blank:
        client=create_app(test).test_client()
        intake=read_json(client,'/api/cases/demo','post')
        assert intake['case']['source_sha256']==case.version
        opts=start_settings(case)['return']
        saved=read_json(client,f'/api/cases/{case.key}/save','post',json={'operation':'return','settings':opts})
        original=client.get(f'/api/cases/{case.key}/original.zip').data
        assert hashlib.sha256(original).hexdigest()==case.version
        evidence=client.get(f'/api/findings/{saved["id"]}/evidence.zip').data
        another=create_app(blank).test_client()
        used=read_json(another,'/api/exchange','post',data={'archive':(BytesIO(evidence),'drawpath-evidence.zip')})
        assert used['receipt_sha256']==saved['receipt_sha256']
        replay=read_json(another,f'/api/findings/{saved["id"]}/reproduce','post')
        assert replay['same_measurement_from_originals']
        raw=BytesIO()
        arr=np.stack([case.frame('T00').values,case.frame('T01').values])
        masks=np.stack([case.frame('T00').supported,case.frame('T01').supported])
        np.savez_compressed(raw,pixels=arr,support=masks,clock_ns=np.array([10000,750010000],dtype=np.int64))
        native=typed_stack(raw.getvalue(),{'specimen':'D17-typed-check','synthetic':True,'sensor':{'pitch_mm':[.084,.086]}})
        capture=admit(native)
        assert capture.asset('typed_source')==raw.getvalue() and np.array_equal(capture.timeline[1].values,arr[1])
        assert np.array_equal(capture.timeline[1].supported,masks[1])
    return {'case_id':case.key,'original_archive_sha256':case.version,'finding_id':saved['id'],
            'receipt_sha256':saved['receipt_sha256'],'evidence_sha256':hashlib.sha256(evidence).hexdigest(),
            'exact_foreign_volume_reopen':True,'typed_orig_bytes_exact':True}


def capacity_evidence(path):
    results={}
    points=[29,83,139]
    cfg={'regions':[{'id':f'G{j+1}','box':[45,y-8,216,y+9],'axis':[1,0]} for j,y in enumerate(points)],
         'subset_radius_px':5,'search_radius_px':18,'minimum_overlap':.88,'minimum_region_subsets':4,
         'reverse_check_px':1.2,'continuity_gap_ms':10,'sample_grid_side':3}
    for stem in ('ordinary-wide','first-cue-priority','second-cue-priority'):
        case=admit(path.joinpath(stem+'-camera-native.zip').read_bytes())
        measurement,_=calculate('path',case,cfg)
        reread={item['id']:item['observed_extrema_only']['greatest_observed_axial_strain'] for item in measurement['observations']['native_material_regions']}
        actual={name:value for name,value in reread.items() if value>=.103}
        results[stem]={'source_sha256':case.version,'strongest_normal_base_observed_axial_peaks':reread,'actually_observed_exceedances':actual}
    assert list(results['ordinary-wide']['actually_observed_exceedances'])==['G1'],results
    assert list(results['first-cue-priority']['actually_observed_exceedances'])==['G1'],results
    assert list(results['second-cue-priority']['actually_observed_exceedances'])==['G2'],results
    return results


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('output',type=Path)
    parser.add_argument('--capacity',type=Path)
    inputs=parser.parse_args()
    inputs.output.mkdir(parents=True,exist_ok=True)
    case, results=demo_report(inputs.output)
    result={'python':platform.python_version(),'libraries':{name:importlib.metadata.version(name) for name in ('numpy','scipy','Pillow','Flask')},
            'camera_confirmed_normal_operations':results,'retained':retained_archive(case),
            'runtime_affine_rigid_rotation_has_zero_axial_strain':bool(abs(strain_state(np.array([[0.,-1.],[1.,0.]]),(1.,0.))['axial_engineering_strain'])<1e-12)}
    if inputs.capacity is not None:
        result['bound_original_capacity_checks']=capacity_evidence(inputs.capacity)
    inputs.output.joinpath('normal-offline-result.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({**result,'camera_confirmed_normal_operations':list(results)},indent=2))


if __name__=='__main__':
    main()
