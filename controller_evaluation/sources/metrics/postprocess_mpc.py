"""Common raw/weighted and contact-window metrics from completed MPC traces."""
from pathlib import Path
import sys,os,json,csv,hashlib,argparse
os.environ['OMP_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1';sys.dont_write_bytecode=True
import numpy as np
from comfort_metrics import dense_metrics,resample_and_weight,scalar_metrics
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'evaluation'))
from event_windows import analyze

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def command_metrics(rows,duration,period=.05):
    t=np.array([float(r['t_before']) for r in rows]);u=np.array([float(r['a_cmd']) for r in rows]);tv=float(np.sum(np.abs(np.diff(np.r_[0.,u]))))
    grid=np.arange(int(np.floor(duration/period))+1)*period;indices=np.searchsorted(t,grid,side='right')-1;applied=u[np.clip(indices,0,len(u)-1)]
    rates=np.diff(applied)/period
    return {'applied_command_total_variation_m_s2':tv,'applied_command_variation_per_time_m_s3':tv/duration,
            'rms_discrete_command_rate_m_s3':float(np.sqrt(np.mean(rates*rates))) if len(rates) else 0.,'discrete_rate_duration_s':float(grid[-1]),'discrete_rate_period_s':period,
            'interpretation':'TV includes transition from initial held0 command. Discrete rate uses consecutive right-continuous applied commands on the common20Hz grid and excludes the incomplete last interval. It is command smoothness, not measured longitudinal body jerk.'}

def interval_metrics(t,a,start,end):
    mask=(t>start)&(t<end);tt=np.r_[start,t[mask],end];aa=np.r_[np.interp(start,t,a),a[mask],np.interp(end,t,a)]
    return scalar_metrics(tt,aa)

def one(folder):
    cfg=json.loads((folder/'config.json').read_text());m=json.loads((folder/'metrics.json').read_text())
    expected=sha(ROOT/'environment/common_env.py')
    if cfg['environment_source_sha256']!=expected:raise ValueError('Superseded physical environment: '+str(folder))
    road=Path(cfg['road']);metadata=json.loads(road.with_suffix('.json').read_text())
    with np.load(folder/'plant_trace.npz',allow_pickle=False) as tr:
        t=tr['t'];s=tr['s'];a=tr['a_seat'];comfort=dense_metrics(t,a);local=analyze(t,s,a,metadata)
        wt,_,wa=resample_and_weight(t,a)
        for event in local['bump_events']:
            if event['window_duration_s']>0:event['wk_weighted']=interval_metrics(wt,wa,event['window_start_time_s'],event['window_end_time_s'])
    recorded=m.get('seat_rms_m_s2',m.get('rms_m_s2'))
    if recorded is None:raise ValueError('Missing dense reference RMS')
    if abs(comfort['raw_dense']['rms_m_s2']-recorded)>1e-9:raise AssertionError('Dense RMS disagrees with episode metrics')
    with (folder/'physical_intervals.csv').open() as f:commands=command_metrics(list(csv.DictReader(f)),comfort['duration_s'])
    result={'experiment':folder.name,'condition':metadata['condition'],'layout_id':metadata['layout']['layout_id'],'split':metadata['layout']['split'],'comfort':comfort,'events':local,'command_smoothness':commands,
            'input_sha256':{p.name:sha(p) for p in [folder/'config.json',folder/'metrics.json',folder/'plant_trace.npz',folder/'physical_intervals.csv']},
            'source_sha256':{'metrics/comfort_metrics.py':sha(ROOT/'metrics/comfort_metrics.py'),'metrics/postprocess_mpc.py':sha(__file__),'evaluation/event_windows.py':sha(ROOT/'evaluation/event_windows.py')}}
    raw=comfort['raw_dense'];weighted=comfort['wk_weighted']
    summary={'experiment':folder.name,'condition':result['condition'],'layout_id':result['layout_id'],'split':result['split'],'duration_s':comfort['duration_s'],'raw_rms_m_s2':raw['rms_m_s2'],'wk_rms_m_s2':weighted['rms_m_s2'],'raw_peak_m_s2':raw['peak_abs_m_s2'],'wk_peak_m_s2':weighted['peak_abs_m_s2'],'wk_crest_factor':weighted['crest_factor'],'wk_vdv_m_s1p75':weighted['vdv_m_s1p75'],'events':len(local['bump_events']),'any_truncated_event':any(e['truncated_start'] or e['truncated_end'] for e in local['bump_events']),'command_TV_per_s_m_s3':commands['applied_command_variation_per_time_m_s3'],'rms_command_rate_m_s3':commands['rms_discrete_command_rate_m_s3']}
    return result,summary

def main():
    p=argparse.ArgumentParser();p.add_argument('--phase',required=True,choices=['tune_pareto','tune_constant','native','constant','measured_latency','fixed_latency','cross','cross_constant']);args=p.parse_args()
    filter_check=json.loads((ROOT/'metrics/validation/filter_validation.json').read_text());assert filter_check['validation_passed'] and filter_check['source_sha256']==sha(ROOT/'metrics/comfort_metrics.py')
    assert json.loads((ROOT/'metrics/validation/training_trajectories/validation.json').read_text())['validation_passed']
    folder=ROOT/'mpc/corrected_plant/full_routes';manifest=json.loads((folder/(args.phase+'_manifest.json')).read_text())
    out=ROOT/'metrics/results'/('mpc_'+args.phase);out.mkdir(parents=True,exist_ok=True);rows=[]
    for job in manifest['jobs']:
        case=folder/job['name']
        if not(case/'metrics.json').exists():continue
        result,summary=one(case);(out/(case.name+'.json')).write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8');rows.append(summary)
    if rows:
        with (out/'summary.csv').open('w',newline='',encoding='utf-8') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    status={'completed_episodes':len(rows),'expected_episodes':len(manifest['jobs']),'complete':len(rows)==len(manifest['jobs']),'phase':args.phase,'manifest_sha256':sha(folder/(args.phase+'_manifest.json')),'filter_source_sha256':sha(ROOT/'metrics/comfort_metrics.py')}
    (out/'status.json').write_text(json.dumps(status,indent=2),encoding='utf-8');print(json.dumps(status))
if __name__=='__main__':main()
