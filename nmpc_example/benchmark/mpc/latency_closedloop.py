"""Physical vehicle and timestamped single-flight controller scheduler.

The solve observes release-time state only. During latency the actual vehicle
continues under the previous applied command; completion never alters the past.
Controlled latency is distinct from solver wall time, which is logged separately.
"""
from pathlib import Path
import sys,time,json,hashlib
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent;BENCH=HERE.parent
sys.path.insert(0,str(BENCH/'environment'))
from common_env import VehicleEnv
from move_blocked_mpc import MoveBlockedMPC,MPCConfig
from experiment_paths import RUN_ROOT
ENVIRONMENT_SHA_AT_IMPORT=hashlib.sha256((BENCH/'environment'/'common_env.py').read_bytes()).hexdigest()
CONTROLLER_SHA_AT_IMPORT=hashlib.sha256((HERE/'move_blocked_mpc.py').read_bytes()).hexdigest()
SCHEDULER_SHA_AT_IMPORT=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

def run_episode(road,controller,out=None,latency_s=0.,policy='async',max_age_s=.25,period_s=.05,max_time_s=None,env_config=None,initial_s=None,initial_v=None):
    cfg=dict(preview_ds=.05,record_trace=True)
    if env_config:cfg.update(env_config)
    env=VehicleEnv([road],cfg)
    if initial_s is not None:
        env.s=env.start_s=float(initial_s);env.trace={'t':[0.],'s':[env.s],'v':[env.v],'a_seat':[0.]}
    if initial_v is not None:
        env.v=float(initial_v);env.trace['v'][0]=env.v
    started=time.perf_counter();active=0.;flight=None;release_index=0;job_id=0
    events=[];intervals=[];decisions=[]
    horizon=float('inf') if max_time_s is None else float(max_time_s)
    # This loop advances physical state between discrete command events.
    while not (env.terminated or env.truncated) and env.t<horizon-1e-12:
        release=release_index*period_s
        completion=float('inf') if flight is None else flight['solve_finish_time_s']
        event_time=min(release,completion,horizon)
        if event_time>env.t+1e-12:
            intervals.append(env.advance(active,event_time-env.t))
            if env.terminated or env.truncated or env.t>=horizon-1e-12:break
        now=env.t
        # Completion-before-release convention, including exact deadline ties.
        if flight is not None and completion<=now+1e-12:
            age=now-flight['state_sample_time_s'];reason=None
            if not flight['solver_success']:reason='solver_failure'
            elif policy=='strict_deadline' and now>flight['deadline_s']+1e-12:reason='deadline_missed'
            elif age>max_age_s+1e-12:reason='command_age_exceeded'
            if reason is None:active=flight['command']
            events.append(dict(event='completion_applied' if reason is None else 'completion_discarded',t=now,command_age_s=age,apply_time_s=now if reason is None else None,discard_reason=reason,held_command=active,**flight))
            flight=None
        if release<=now+1e-12:
            if flight is not None:
                events.append(dict(event='busy_release_skipped',t=now,held_command=active,request_in_flight=flight['request_id']))
            else:
                _,height,_=env.preview()
                sampled_state=env.state.copy();sampled_v=float(env.v);sampled_s=float(env.s)
                command,diag=controller.solve(sampled_state,sampled_v,height)
                latency=float(diag['wall_time_s']) if latency_s=='measured' else float(latency_s)
                if latency<0 or not np.isfinite(latency):raise ValueError('Nonnegative finite latency required')
                flight=dict(request_id=job_id,release_time_s=now,state_sample_time_s=now,state_sample_s=sampled_s,state_sample_speed_mps=sampled_v,solve_start_time_s=now,solve_finish_time_s=now+latency,deadline_s=now+period_s,solver_success=bool(diag['solver_success']),command=float(command),wall_time_s=float(diag['wall_time_s']),solver_status=diag['solver_status'])
                decisions.append(dict(job=job_id,t=now,s=sampled_s,v=sampled_v,**diag));events.append(dict(event='request_started',t=now,held_command=active,**flight));job_id+=1
            release_index+=1
        # A zero-latency completion is processed in the next loop at unchanged
        # physical time, before any vehicle integration or next release.
    if flight is not None:
        events.append(dict(event='simulation_ended_with_pending_request',t=env.t,held_command=active,**flight))
    result=env.metrics()
    applied=[r for r in events if r['event']=='completion_applied']
    times=np.array([r['wall_time_s'] for r in decisions]);ages=np.array([r['command_age_s'] for r in applied])
    result.update(dict(control_steps=release_index,latency_s=latency_s,policy=policy,max_age_s=max_age_s,period_s=period_s,scope='Fresh closed-loop with timestamped command application and physical evolution during compute. Controlled latency unless explicitly measured; no live hardware deadline guarantee. control_steps counts scheduled releases, including busy skips; advances counts physical event intervals.',max_time_s=max_time_s,completed_route=bool(env.terminated),decision_requests=len(decisions),applied_commands=len(applied),discarded_commands=sum(r['event']=='completion_discarded' for r in events),busy_releases=sum(r['event']=='busy_release_skipped' for r in events),solver_failure_fraction=float(np.mean([not r['solver_success'] for r in decisions])) if decisions else 0.,mean_solver_wall_time_s=float(times.mean()) if len(times) else None,p95_solver_wall_time_s=float(np.percentile(times,95)) if len(times) else None,max_solver_wall_time_s=float(times.max()) if len(times) else None,wall_deadline_fraction=float(np.mean(times<=period_s)) if len(times) else None,mean_applied_command_age_s=float(ages.mean()) if len(ages) else None,max_applied_command_age_s=float(ages.max()) if len(ages) else None,total_execution_wall_s=time.perf_counter()-started))
    result['pending_commands_at_route_end']=int(flight is not None)
    assert result['decision_requests']==result['applied_commands']+result['discarded_commands']+result['pending_commands_at_route_end']
    if out is not None:
        out=Path(out);out.mkdir(parents=True,exist_ok=True)
        env.save_trace(out/'plant_trace.npz');pd.DataFrame(intervals).to_csv(out/'physical_intervals.csv',index=False);pd.DataFrame(decisions).to_csv(out/'decisions.csv',index=False)
        (out/'events.json').write_text(json.dumps(events,indent=2),encoding='utf-8');(out/'metrics.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
        config=controller.config() if hasattr(controller,'config') else {'type':type(controller).__name__}
        controller_module=sys.modules[type(controller).__module__]
        optimizer_path=Path(controller_module.__file__)
        (out/'config.json').write_text(json.dumps({'controller':config,'environment':env.config,'road':str(Path(road).resolve()),'road_sha256':hashlib.sha256(Path(road).read_bytes()).hexdigest(),'controller_source_sha256':CONTROLLER_SHA_AT_IMPORT,'optimizer_source':str(optimizer_path),'optimizer_source_sha256':getattr(controller_module,'SOURCE_SHA_AT_IMPORT',hashlib.sha256(optimizer_path.read_bytes()).hexdigest()),'environment_source_sha256':ENVIRONMENT_SHA_AT_IMPORT,'latency_source_sha256':SCHEDULER_SHA_AT_IMPORT,'initial_s_override':initial_s,'initial_v_override':initial_v},indent=2),encoding='utf-8')
    return result,env,events,decisions

class DeterministicCheckController:
    def __init__(self,fail=False):self.fail=fail;self.k=0
    def solve(self,state,v,height):
        action=float(np.clip((10-v)*.3,-3.7,2.5));self.k+=1
        return action,dict(solver_success=not self.fail,solver_status='check_only',wall_time_s=0.,action=action)

def scheduler_checks():
    folder=RUN_ROOT/'latency_validation';folder.mkdir(exist_ok=True)
    road=folder/'flat.csv';np.savetxt(road,np.c_[np.arange(0,201,.05),np.zeros(4020)],delimiter=',',header='y,z',comments='')
    direct=VehicleEnv([road],dict(preview_ds=.05,record_trace=True));controller=DeterministicCheckController()
    for _ in range(20):
        action,_=controller.solve(direct.state,direct.v,direct.preview()[1]);direct.step(action)
    zero,z,ev,dc=run_episode(road,DeterministicCheckController(),latency_s=0,max_time_s=1.)
    checks={'zero_delay_s':abs(z.s-direct.s),'zero_delay_v':abs(z.v-direct.v),'zero_delay_state':float(np.max(np.abs(z.state-direct.state))),'zero_delay_cost':abs(z.total_cost-direct.total_cost)}
    assert max(checks.values())<1e-8
    late,e,events,_=run_episode(road,DeterministicCheckController(),latency_s=.1,policy='strict_deadline',max_time_s=.3)
    assert late['applied_commands']==0 and late['discarded_commands']>0
    assert abs(e.v-50/3.6)<1e-10 # initial zero command held during all discarded jobs
    held,e,events,_=run_episode(road,DeterministicCheckController(),latency_s=.025,max_time_s=.3)
    first=next(r for r in events if r['event']=='completion_applied');assert abs(first['t']-.025)<1e-12
    busy,e,events,_=run_episode(road,DeterministicCheckController(),latency_s=.25,max_time_s=.6)
    assert busy['busy_releases']>0 and all(r['state_sample_time_s']==r['solve_start_time_s'] for r in events if 'state_sample_time_s' in r)
    fail,e,events,_=run_episode(road,DeterministicCheckController(True),latency_s=.025,max_time_s=.3)
    assert fail['applied_commands']==0 and abs(e.v-50/3.6)<1e-10
    checks.update(dict(physical_vehicle_coupled=True,zero_delay_identity_passed=True,late_discard_holds_previous=True,half_period_application=True,busy_singleflight=True,failure_holds_previous=True))
    (folder/'checks.json').write_text(json.dumps(checks,indent=2),encoding='utf-8');print(json.dumps(checks,indent=2))

if __name__=='__main__':scheduler_checks()
