"""Full four-wheel bump-passage windows plus a prespecified3s decay tail.

The symmetric longitudinal model has coincident left/right tracks. First front
contact occurs at CG position c-width/2-L1; final rear exit at c+width/2+L2.
Raw seat metrics only: frequency weighting is handled by the separate metrics
module, using the same dense raw trace and declared event times.
"""
from __future__ import annotations
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import json,argparse,hashlib,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'environment'))
from common_env import L1,L2,make_model
PRIMARY_TAIL_S=3.

def modal_tail_evidence():
    A=make_model().A_ss;poles,vectors=np.linalg.eig(A);seat=A[13];modes=[]
    for i,p in enumerate(poles):
        gain=float(abs(seat@vectors[:,i]))
        if p.imag>=0 and gain>1e-8:modes.append({'real_per_s':float(p.real),'imag_rad_s':float(p.imag),'seat_output_projection':gain})
    slowest=max(m['real_per_s'] for m in modes)
    if slowest>=0:raise ValueError('Model has a nondecaying observed mode; fixed decay tail must be reconsidered')
    return {'primary_tail_s':PRIMARY_TAIL_S,'selection':'Fixed before controller outcomes from the archived linear model poles; inspect1s/5s alternatives only on TRAIN, no outcome-based tuning.','slowest_observed_mode_real_per_s':slowest,'single_mode_amplitude_fraction_after_3s':float(np.exp(slowest*PRIMARY_TAIL_S)),'single_mode_energy_envelope_fraction_after_3s':float(np.exp(2*slowest*PRIMARY_TAIL_S)),'modes':modes,'limitation':'Modal decay is evidence for a practical window tail, not a worst-case bound on the complete coupled response. Continuous background forcing persists; window RMS is not isolated bump-only response.'}

def analyze(t,s,a,metadata,tail_s=PRIMARY_TAIL_S):
    t=np.asarray(t,dtype=float);s=np.asarray(s,dtype=float);a=np.asarray(a,dtype=float)
    if t.ndim!=1 or len(t)<2 or s.shape!=t.shape or a.shape!=t.shape:raise ValueError('Matching1D dense t/s/acceleration arrays required')
    if not all(np.isfinite(x).all() for x in (t,s,a)):raise ValueError('Nonfinite raw trace')
    if np.any(np.diff(t)<=0) or np.any(np.diff(s)<=0):raise ValueError('Trace time and travelled position must increase strictly')
    if tail_s<0 or not np.isfinite(tail_s):raise ValueError('Finite nonnegative tail required')
    layout=metadata['layout'] if 'layout' in metadata else metadata
    centers=layout['bump_centers_m'];widths=layout['bump_widths_m'];heights=layout.get('bump_heights_m',[None]*len(centers))
    if not(len(centers)==len(widths)==len(heights)==int(layout['bump_count'])):raise ValueError('Bump metadata lengths inconsistent')
    energy=np.r_[0.,np.cumsum(np.diff(t)*(a[:-1]**2+a[1:]**2)/2)]
    events=[]
    for index,(center,width,height) in enumerate(zip(centers,widths,heights)):
        center=float(center);width=float(width)
        if width<=0:raise ValueError('Bump support width must be positive')
        front=float(center-width/2-L1);rear=float(center+width/2+L2)
        first=float(np.interp(front,s,t)) if s[0]<=front<=s[-1] else None
        last=float(np.interp(rear,s,t)) if s[0]<=rear<=s[-1] else None
        not_reached=front>s[-1];passed_before=rear<s[0]
        start=max(float(t[0]),first) if first is not None else float(t[0])
        desired_end=last+tail_s if last is not None else None
        end=min(float(t[-1]),desired_end) if desired_end is not None else float(t[-1])
        if not_reached or passed_before:start=end=float(t[-1] if not_reached else t[0])
        duration=max(0.,end-start);requested_duration=desired_end-first if first is not None and desired_end is not None else None
        e=float(np.interp(end,t,energy)-np.interp(start,t,energy)) if duration>0 else 0.
        if duration>0:
            inside=a[(t>start)&(t<end)];boundaries=np.interp([start,end],t,a);peak=float(np.max(np.abs(np.r_[inside,boundaries])))
        else:peak=None
        events.append({'bump_index':index,'center_m':center,'support_width_m':width,'height_m':height,'first_front_contact_cg_s_m':front,'last_rear_exit_cg_s_m':rear,'first_front_contact_time_s':first,'last_rear_exit_time_s':last,'tail_s':float(tail_s),'requested_end_time_s':desired_end,'window_start_time_s':start,'window_end_time_s':end,'window_duration_s':duration,'requested_duration_s':requested_duration,'window_time_coverage_fraction':duration/requested_duration if requested_duration and requested_duration>0 else None,'all_four_wheels_support_passage_recorded':bool(first is not None and last is not None),'truncated_start':bool(front<s[0]),'truncated_end':bool(rear>s[-1] or desired_end is not None and desired_end>t[-1]),'not_reached':bool(not_reached),'passed_before_trace':bool(passed_before),'seat_energy_m2_s3':e,'seat_rms_m_s2':float(np.sqrt(e/duration)) if duration>0 else None,'peak_abs_seat_m_s2':peak,'overlaps_other_bump_indices':[]})
    for i,left in enumerate(events):
        for j,right in enumerate(events[i+1:],i+1):
            if min(left['window_end_time_s'],right['window_end_time_s'])>max(left['window_start_time_s'],right['window_start_time_s']):
                left['overlaps_other_bump_indices'].append(j);right['overlaps_other_bump_indices'].append(i)
    for row in events:row['overlap_flag']=bool(row['overlaps_other_bump_indices'])
    return {'layout_id':layout['layout_id'],'split':layout['split'],'condition':metadata.get('condition'),'tail_s':float(tail_s),'raw_trace_samples':len(t),'whole_route_seat_rms_from_dense_m_s2':float(np.sqrt(energy[-1]/(t[-1]-t[0]))),'whole_route_peak_m_s2':float(np.max(abs(a))),'bump_events':events,'window_definition':'First front contact of support through final rear exit plus fixed tail; CG offsets+L1front/-L2rear. Time boundaries interpolate monotone dense position; energy uses cumulative fine trapezoidal a² quadrature.','metrics_are_raw_unweighted':True,'overlap_policy':'Retain every declared bump and flag intersecting windows; do not add event energies as disjoint independent contributions.'}

def from_files(trace_path,metadata_path,tail_s=PRIMARY_TAIL_S):
    trace_path=Path(trace_path);metadata_path=Path(metadata_path)
    metadata=json.loads(metadata_path.read_text(encoding='utf-8-sig'))
    with np.load(trace_path,allow_pickle=False) as tr:
        if not {'t','s','v','a_seat'}.issubset(tr.files):raise ValueError('Dense raw trace must contain t,s,v,a_seat; sparse control-step files are insufficient')
        result=analyze(tr['t'],tr['s'],tr['a_seat'],metadata,tail_s)
    result.update(trace=str(trace_path.resolve()),trace_sha256=hashlib.sha256(trace_path.read_bytes()).hexdigest(),road_metadata=str(metadata_path.resolve()),road_metadata_sha256=hashlib.sha256(metadata_path.read_bytes()).hexdigest(),modal_tail_evidence=modal_tail_evidence())
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--trace',required=True);p.add_argument('--road-metadata',required=True);p.add_argument('--tail-s',type=float,default=PRIMARY_TAIL_S);p.add_argument('--output',required=True);args=p.parse_args()
    out=Path(args.output)
    if out.exists():raise ValueError('Preserve existing window result; use a new output path')
    result=from_files(args.trace,args.road_metadata,args.tail_s)
    if result['split']!='train' and args.tail_s!=PRIMARY_TAIL_S:raise ValueError('Alternative tail sensitivity is prespecified forTRAIN only')
    out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');print(json.dumps({'layout':result['layout_id'],'events':len(result['bump_events']),'tail_s':args.tail_s}))

if __name__=='__main__':main()
