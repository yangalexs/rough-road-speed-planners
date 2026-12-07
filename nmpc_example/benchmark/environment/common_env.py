"""Common longitudinal symmetric vehicle/seat environment, benchmark v1.

All controllers act every 0.05 s. Left/right wheels use the same longitudinal
profile: no roll or lateral-coherence claim. Heights are piecewise linear and
vertical road velocities use the derivative of that SAME interpolant.
"""
from __future__ import annotations
from pathlib import Path
from types import SimpleNamespace
from functools import lru_cache
import hashlib
import json
import math
import numpy as np
from scipy.linalg import lu_factor, lu_solve

L1=1.784
L2=1.633
MODEL_PARAMETERS=dict(mc=1354.,J=1406.9,muf=59.,mur=59.,ms=80.,kt_f=190e3,kt_r=190e3,ct_f=50.,ct_r=50.,ksf_f=15e3,ksf_r=15e3,csf_f=900.,csf_r=900.,ks=10.5e3,cs=1000.,l1=L1,l2=L2,lsx=.20)
DEFAULT_CONFIG=dict(control_dt=.05,max_dt=.00125,max_ds=.0125,v_ref_kmh=50.,v_min_kmh=5.,v_max_kmh=55.,a_min=-3.7,a_max=2.5,preview_m=100.,preview_ds=.05,Q_seat=300.,Q_a=1.,Q_v=1.25,Q_slope_v=15.,reward_scale=1.,record_trace=False,initial_speed_kmh=50.,max_episode_seconds=1500.)

def make_model():
    p=MODEL_PARAMETERS;n=7
    M=np.diag([p['mc'],p['J'],p['muf'],p['muf'],p['mur'],p['mur'],p['ms']])
    K=np.zeros((n,n));C=np.zeros((n,n));KQ=np.zeros((n,4));CQ=np.zeros((n,4));e=np.eye(n)
    front=e[0]+L1*e[1];rear=e[0]-L2*e[1];seat=e[0]+p['lsx']*e[1]
    for body,wheel,k,c in [(front,2,p['ksf_f'],p['csf_f']),(front,3,p['ksf_f'],p['csf_f']),(rear,4,p['ksf_r'],p['csf_r']),(rear,5,p['ksf_r'],p['csf_r']),(seat,6,p['ks'],p['cs'])]:
        d=body-e[wheel];K+=k*np.outer(d,d);C+=c*np.outer(d,d)
    for j,wheel in enumerate([2,3,4,5]):
        k=p['kt_f'] if j<2 else p['kt_r'];c=p['ct_f'] if j<2 else p['ct_r']
        K[wheel,wheel]+=k;C[wheel,wheel]+=c;KQ[wheel,j]=k;CQ[wheel,j]=c
    Mi=np.linalg.inv(M);MiK=Mi@K;MiC=Mi@C;MiKQ=Mi@KQ;MiCQ=Mi@CQ
    A=np.block([[np.zeros((n,n)),np.eye(n)],[-MiK,-MiC]])
    B=np.vstack([np.zeros((n,8)),np.hstack([MiKQ,MiCQ])])
    return SimpleNamespace(n=n,seat_idx=6,M=M,K=K,C=C,KQ=KQ,CQ=CQ,M_inv=Mi,MinvK=MiK,MinvC=MiC,MinvKQ=MiKQ,MinvCQ=MiCQ,A_ss=A,B_ss=B)

class Road:
    def __init__(self,path):
        self.path=Path(path).resolve()
        if not self.path.is_file():raise FileNotFoundError(self.path)
        arr=np.loadtxt(self.path,delimiter=',',skiprows=1)
        if arr.ndim!=2 or arr.shape[1]<2 or len(arr)<3:raise ValueError('Expected finite y,z road CSV with at least 3 rows')
        self.y=np.ascontiguousarray(arr[:,0],dtype=float);self.z=np.ascontiguousarray(arr[:,1],dtype=float)
        if not np.isfinite(arr[:,:2]).all() or not np.all(np.diff(self.y)>0):raise ValueError('Road coordinates must be finite, strictly increasing, unique')
        self.segment_slopes=np.diff(self.z)/np.diff(self.y)
        self.y_min=float(self.y[0]);self.y_max=float(self.y[-1]);self.sha256=hashlib.sha256(self.path.read_bytes()).hexdigest()
        self.profile_mode='symmetric_same_track_piecewise_linear';self.right_profile_shift_m=0.
    def height(self,s):
        return np.interp(s,self.y,self.z,left=self.z[0],right=self.z[-1])
    def slope(self,s):
        x=np.asarray(s,dtype=float);indices=np.searchsorted(self.y,x,side='right')-1
        val=self.segment_slopes[np.clip(indices,0,len(self.segment_slopes)-1)]
        val=np.where((x<self.y[0])|(x>=self.y[-1]),0.,val)
        return float(val) if x.ndim==0 else val
    def inputs(self,s,v):
        qf=self.height(np.asarray(s)+L1);qr=self.height(np.asarray(s)-L2)
        df=self.slope(np.asarray(s)+L1)*v;dr=self.slope(np.asarray(s)-L2)*v
        return np.asarray([qf,qf,qr,qr]),np.asarray([df,df,dr,dr])
    def preview(self,s,length=100.,ds=.4):
        positions=float(s)+np.arange(int(round(length/ds))+1)*ds
        return self.height(positions),self.slope(positions)

@lru_cache(maxsize=4096)
def _step_matrices(h):
    model=make_model();A=model.A_ss;B=model.B_ss;I=np.eye(14)
    lu=lu_factor(I-.5*h*A)
    return lu_solve(lu,I+.5*h*A),lu_solve(lu,.5*h*B)

@lru_cache(maxsize=128)
def _rollout_operators(h,n):
    """Exact algebraic batching of n trapezoidal substeps, not a coarser step.

    Computes all substep seat accelerations and the final full state using the
    same recurrence as a Python loop. Caching makes per-transition simulation
    inexpensive enough for training while retaining internal energy samples.
    """
    F,G=_step_matrices(h);C=make_model().A_ss[13]
    powers=[np.eye(14)]
    for _ in range(n):powers.append(powers[-1]@F)
    Cstate=np.array([C@powers[k+1] for k in range(n)])
    kernels=np.array([C@powers[k]@G for k in range(n)])
    K=np.zeros((n,n*8));Pend=np.empty((14,n*8))
    for k in range(n):
        K[k,:8*(k+1)]=kernels[k::-1].reshape(-1)
        Pend[:,8*k:8*(k+1)]=powers[n-1-k]@G
    return powers[n],Pend,Cstate,K

def kinematic_values(v0,a,t,vmin,vmax):
    """Exact position increments and speeds, acceleration then bound holding."""
    t=np.asarray(t,dtype=float)
    if abs(a)<1e-15:return v0*t,np.full_like(t,v0)
    bound=vmax if a>0 else vmin
    hit=max(0.,(bound-v0)/a)
    active=np.minimum(t,hit)
    v=np.clip(v0+a*active,vmin,vmax)
    distance=v0*active+.5*a*active**2+bound*np.maximum(t-hit,0.)
    return distance,v

def time_to_distance(v0,a,distance,vmin,vmax):
    """Exact positive travel time for a constant requested acceleration."""
    if distance<=0:return 0.
    if abs(a)<1e-15:return distance/v0
    bound=vmax if a>0 else vmin
    hit=max(0.,(bound-v0)/a)
    dhit=v0*hit+.5*a*hit**2
    if distance>=dhit:return hit+(distance-dhit)/bound
    # Rationalized root avoids cancellation near zero acceleration.
    return 2*distance/(v0+math.sqrt(max(0.,v0*v0+2*a*distance)))

class VehicleEnv:
    def __init__(self,road_paths,config=None):
        self.config=dict(DEFAULT_CONFIG)
        if config:
            unknown=set(config)-set(DEFAULT_CONFIG)
            if unknown:raise ValueError(f'Unknown configuration fields: {sorted(unknown)}')
            self.config.update(config)
        c=self.config
        for k in ['control_dt','max_dt','max_ds','preview_ds','preview_m']:
            if c[k]<=0:raise ValueError(f'Positive {k} required')
        if abs(c['preview_m']/c['preview_ds']-round(c['preview_m']/c['preview_ds']))>1e-9:raise ValueError('Preview length must divide exactly by spacing')
        self.roads=[r if isinstance(r,Road) else Road(r) for r in road_paths]
        if not self.roads:raise ValueError('Empty road list')
        self.model=make_model();self.action_low=np.array([c['a_min']],np.float32);self.action_high=np.array([c['a_max']],np.float32)
        self.act_dim=1;self.observation_dim=16+2*(int(round(c['preview_m']/c['preview_ds']))+1);self.obs_dim=self.observation_dim
        self.v_min=c['v_min_kmh']/3.6;self.v_max=c['v_max_kmh']/3.6;self.v_ref=c['v_ref_kmh']/3.6
        self.state_scale=np.array([.1,.05,.1,.1,.1,.1,.1,1.,.5,1.,1.,1.,1.,1.])
        self._outA=self.model.A_ss[13];self._outB=self.model.B_ss[13]
        self.rng=np.random.default_rng(0);self.road=self.roads[0];self.reset()
    def reset(self,seed=None,road_path=None):
        if seed is not None:self.rng=np.random.default_rng(seed)
        if road_path is None:self.road=self.roads[int(self.rng.integers(len(self.roads)))]
        elif isinstance(road_path,Road):self.road=road_path
        else:
            p=Path(road_path).resolve();matches=[r for r in self.roads if r.path==p]
            self.road=matches[0] if matches else Road(p)
        self.start_s=self.road.y_min+L2+1.;self.end_s=self.road.y_max-L1-1.
        if self.end_s<=self.start_s:raise ValueError('Road is too short for wheel support and margins')
        self.s=self.start_s;self.v=float(np.clip(self.config['initial_speed_kmh']/3.6,self.v_min,self.v_max));self.t=0.;self.state=np.zeros(14);self.last_action=0.
        self.seat_energy=0.;self.total_cost=0.;self.peak_acc=0.;self.steps=0;self.advances=0;self.terminated=False;self.truncated=False
        self.trace={'t':[0.],'s':[self.s],'v':[self.v],'a_seat':[0.]} if self.config['record_trace'] else None
        return self.observation()
    def observation(self,dtype=np.float32):
        _,h,g=self.preview()
        # Fixed engineering units/scales; no dataset fitting or evaluation leakage.
        obs=np.r_[self.v/self.v_ref,self.last_action/3.7,self.state/self.state_scale,h/.1,g/.1].astype(dtype)
        if not np.isfinite(obs).all():raise FloatingPointError('Nonfinite observation')
        return obs
    def preview_positions(self):
        return self.s-L2+np.arange(int(round(self.config['preview_m']/self.config['preview_ds']))+1)*self.config['preview_ds']
    def preview(self):
        positions=self.preview_positions()
        heights=self.road.height(positions)
        # This is a continuous finite-difference observation feature, NOT the
        # discontinuous exact segment derivative used by the physical plant.
        # Using exact segment slopes here made an arbitrarily small position
        # perturbation switch all aligned preview samples at once.
        grades=np.gradient(heights,self.config['preview_ds'],edge_order=2)
        return positions,heights,grades
    def snapshot(self):
        return dict(s=self.s,v=self.v,t=self.t,state=self.state.copy(),last_action=self.last_action,seat_energy=self.seat_energy,total_cost=self.total_cost,peak_acc=self.peak_acc,steps=self.steps,advances=self.advances,terminated=self.terminated,truncated=self.truncated,_trace_length=None if self.trace is None else len(self.trace['t']))
    def restore(self,snapshot):
        for k,v in snapshot.items():
            if k=='_trace_length':
                if self.trace is not None and v is not None:
                    for arr in self.trace.values():del arr[v:]
            else:setattr(self,k,np.array(v,copy=True) if k=='state' else v)
    def advance(self,action,duration):
        """Advance real physical time while holding one requested command.

        This does not release another controller request. Latency schedulers may
        split any control period at completion events and call advance again.
        """
        if self.terminated or self.truncated:raise RuntimeError('Episode already finished; reset before advancing')
        requested=float(np.asarray(action).reshape(-1)[0])
        if not np.isfinite(requested) or not np.isfinite(duration) or duration<=0:raise ValueError('Finite command and positive duration required')
        a=float(np.clip(requested,self.config['a_min'],self.config['a_max']))
        dt=min(float(duration),time_to_distance(self.v,a,self.end_s-self.s,self.v_min,self.v_max),self.config['max_episode_seconds']-self.t)
        if dt<=1e-14:
            self.terminated=self.s>=self.end_s-1e-9;self.truncated=not self.terminated
            return dict(dt=0.,s=self.s,t=self.t,v_kmh=self.v*3.6,reward=0.,a_seat=float(self._outA@self.state),terminated=self.terminated,truncated=self.truncated)
        distance,vend=kinematic_values(self.v,a,dt,self.v_min,self.v_max)
        # Event scheduling can produce .05 +/- roundoff; do not insert a whole
        # extra substep solely because a quotient is an integer + 1e-14.
        # A speed-independent subdivision makes the fixed control-period map
        # continuous when speed crosses an integer spatial-substep threshold.
        n=max(1,int(math.ceil(dt/self.config['max_dt']-1e-12)),int(math.ceil(self.v_max*dt/self.config['max_ds']-1e-12)))
        h=dt/n;tt=np.linspace(0.,dt,n+1);dd,vv=kinematic_values(self.v,a,tt,self.v_min,self.v_max);positions=self.s+dd
        Q,Qd=self.road.inputs(positions,vv);U=np.vstack([Q,Qd]);Fn,Pend,Cstate,K=_rollout_operators(float(h),n)
        aa=np.empty(n+1);aa[0]=self._outA@self.state+self._outB@U[:,0]
        # Integrate the tire-damping Qdot input exactly over each substep:
        # integral(Qdot dt)=Q_end-Q_start. Endpoint slopes can jump at road
        # knots; trapezoidal Qdot sampling would give a finite spurious pulse
        # for an arbitrarily small position perturbation across such a knot.
        # This is exactly trapezoidal integration of y=x-B_qdot*Q, whose
        # forcing (A*B_qdot+B_Q)*Q is continuous. The physical ODE is unchanged.
        forcing_sums=np.vstack([Q[:,:-1]+Q[:,1:],2*(Q[:,1:]-Q[:,:-1])/h])
        usum=forcing_sums.T.reshape(-1)
        aa[1:]=Cstate@self.state+K@usum+self._outB@U[:,1:]
        state=Fn@self.state+Pend@usum
        if not np.isfinite(state).all() or not np.isfinite(aa).all():raise FloatingPointError('Nonfinite vehicle state')
        seat_energy=float(np.trapezoid(aa*aa,dx=h))
        speed_energy=float(np.trapezoid((vv-self.v_ref)**2,dx=h))
        gf=self.road.slope(positions+L1);gr=self.road.slope(positions-L2)
        grade_energy=float(np.trapezoid(vv*vv*(gf*gf+gr*gr)*.5,dx=h))
        command_energy=a*a*dt;c=self.config
        cost=c['Q_seat']*seat_energy+c['Q_a']*command_energy+c['Q_v']*speed_energy+c['Q_slope_v']*grade_energy
        t0=self.t;s0=self.s;v0=self.v
        self.state=state;self.s=float(positions[-1]);self.v=float(vv[-1]);self.t+=dt;self.last_action=a;self.seat_energy+=seat_energy;self.total_cost+=cost;self.peak_acc=max(self.peak_acc,float(np.max(np.abs(aa))));self.advances+=1
        self.terminated=self.s>=self.end_s-1e-8;self.truncated=self.t>=self.config['max_episode_seconds']-1e-10 and not self.terminated
        if self.trace is not None:
            self.trace['t'].extend((t0+tt[1:]).tolist());self.trace['s'].extend(positions[1:].tolist());self.trace['v'].extend(vv[1:].tolist());self.trace['a_seat'].extend(aa[1:].tolist())
        return dict(s=self.s,t=self.t,v_kmh=self.v*3.6,dt=dt,a_cmd=a,a_seat=float(aa[-1]),seat_energy=seat_energy,speed_energy=speed_energy,grade_energy=grade_energy,command_energy=command_energy,cost=cost,reward=-c['reward_scale']*cost,interval_peak=float(np.max(np.abs(aa))),plant_substeps=n,terminated=self.terminated,truncated=self.truncated,s_before=s0,v_before=v0,t_before=t0,actual_average_acc=(self.v-v0)/dt)
    def step(self,action):
        info=self.advance(action,self.config['control_dt'])
        self.steps+=1
        return self.observation(),info['reward'],bool(self.terminated or self.truncated),info
    def metrics(self):
        return dict(travel_time_s=self.t,distance_m=self.s-self.start_s,seat_rms_m_s2=float(np.sqrt(self.seat_energy/self.t)) if self.t else 0.,peak_abs_seat_m_s2=self.peak_acc,total_cost=self.total_cost,terminated=self.terminated,truncated=self.truncated,control_steps=self.steps,advances=self.advances,road=str(self.road.path),road_sha256=self.road.sha256)
    def save_trace(self,path):
        if self.trace is None:raise RuntimeError('record_trace was not enabled')
        np.savez_compressed(path,**{k:np.asarray(v) for k,v in self.trace.items()})

def protocol():
    return {'model':'symmetric longitudinal 7DOF vehicle-seat; identical left/right profile; no roll/lateral claims','parameters':MODEL_PARAMETERS,'defaults':DEFAULT_CONFIG,'observation':'[v/vref,last_command/3.7,state14/fixed_physical_scales,2001 heights/0.1m,2001 continuous finite-difference grade features/0.1], 4018 dimensions: training/reset/step defaultfloat32; observation(dtype=np.float64) exposes identical unrounded features for declared formalCPUfloat64 inference','preview':'2001 common heights sampled every0.05m from current rear contact s-L2 through s-L2+100m. Grade FEATURE=np.gradient(sampled_heights,0.05,edge_order=2): centered difference inside, second-order one-sided edges; continuous in vehicle position and explicitly filtered, not the exact physical segment derivative. All methods receive identical samples; MPC may only use these heights/features, no extra physical-road samples. Covers96.583m ahead of front contact and98.367m ahead of CG. Preview/export-grid Nyquist10cycles/m; only background construction limited2.5cycles/m, measured bumps retain finer structure.','road_input':'piecewise linear height and its exact right-hand segment derivative times vehicle speed; unchanged by preview-feature filtering; same left/right; outside-road height held and physical slope zero','control':'fixed time0.05s; exact held-command longitudinal motion with speed bounds; last interval ends exactly at wheel-supported route end','reward':'negative integral over actual dt of Qseat*a_seat^2 + Qa*a_command^2 + Qv*(v-vref)^2 + Qslope*v^2*(physical_grade_front^2+physical_grade_rear^2)/2; SI units; no discount inside environment; reward uses physical road slopes, not filtered observation features','numerics':'Trapezoidal vertical integration with exact tire-damping input integral Q_end-Q_start, equivalent to trapezoidal y=x-B_qdot*Q continuous-forcing transformation; same physical PL-road ODE. Substep count uses vmax (not current speed) and enforces max_dt/max_ds; fine control step has62 substeps. Seat energy uses every internal substep; integer quotient tolerance1e-12. Physical grade-squared reward still uses fine trapezoidal quadrature.','initialization':'zero vertical state at s=y_min+L2+1m and50km/h; common endpoint y_max-L1-1m','limitations':'zero vertical initialization and finite preview are common assumptions; braking-induced pitch/load transfer, roll and lateral dynamics are absent; numerical convergence is tested, physical validation is separate'}

if __name__=='__main__':print(json.dumps(protocol(),indent=2))
