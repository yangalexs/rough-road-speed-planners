"""Revised time-domain, move-blocked NMPC for the shared symmetric benchmark.

Only the shared 2001 height-preview samples and current physical state enter the
predictor. The physical road object is never queried by this controller.
The reduced 5-DOF model is an exact symmetric-subspace reduction of the 7-DOF
plant, not a fitted ride-comfort surrogate. Prediction uses trapezoidal dynamics
and C2 natural-cubic interpolation of the shared samples, with its consistent derivative.
The physical plant keeps piecewise-linear interpolation; the approximation is
explicit and checked separately. The initial nonsmooth linear-IPOPT prototype
is retained as a failed diagnostic, not treated as a functioning controller.
"""
from __future__ import annotations
import os,sys,math,time,importlib.util
from pathlib import Path
from dataclasses import dataclass,asdict
for _k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ.setdefault(_k,'1')
sys.dont_write_bytecode=True
import numpy as np
import scipy.linalg
from scipy.interpolate import PchipInterpolator,CubicSpline
import casadi as ca

ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('mpc_v1_original_matrices',ROOT/'source'/'NMPC_WGAN.py')
core=importlib.util.module_from_spec(spec);sys.modules[spec.name]=core;spec.loader.exec_module(core)

@dataclass
class MPCConfig:
    horizon_s:float=2.0
    blocks:int=4
    prediction_dt_s:float=.005
    control_dt_s:float=.05
    preview_spacing_m:float=.05
    preview_points:int=2001
    preview_interpolation:str='cubic'
    Q_seat:float=300.
    Q_a:float=1.
    Q_v:float=1.25
    Q_slope_v:float=15.
    v_ref_mps:float=50/3.6
    v_min_mps:float=5/3.6
    v_max_mps:float=55/3.6
    a_min:float=-3.7
    a_max:float=2.5
    max_iter:int=40
    tol:float=1e-5

def symmetric_model():
    full=core.FullCarSeat7DOF(core.ICORD_2009)
    T=np.zeros((7,5));T[0,0]=T[1,1]=T[2,2]=T[3,2]=T[4,3]=T[5,3]=T[6,4]=1
    S=np.array([[1,0],[1,0],[0,1],[0,1]],float)
    M=T.T@full.M@T;C=T.T@full.C@T;K=T.T@full.K@T
    KQ=T.T@full.KQ@S;CQ=T.T@full.CQ@S
    A=np.block([[np.zeros((5,5)),np.eye(5)],[-np.linalg.solve(M,K),-np.linalg.solve(M,C)]])
    B=np.vstack([np.zeros((5,4)),np.hstack([np.linalg.solve(M,KQ),np.linalg.solve(M,CQ)])])
    return full,A,B,T,S

def reduce_state(state):
    z=np.asarray(state,float).reshape(14)
    return np.array([z[0],z[1],.5*(z[2]+z[3]),.5*(z[4]+z[5]),z[6],z[7],z[8],.5*(z[9]+z[10]),.5*(z[11]+z[12]),z[13]])

class MoveBlockedMPC:
    def __init__(self,config:MPCConfig|dict|None=None):
        self.cfg=config if isinstance(config,MPCConfig) else MPCConfig(**(config or {}))
        c=self.cfg
        self.full,self.A,self.B,self.T,self.S=symmetric_model()
        self.n_per_block=int(round(c.horizon_s/c.blocks/c.prediction_dt_s))
        if self.n_per_block<1: raise ValueError('Prediction interval too large')
        self.N=self.n_per_block*c.blocks
        self.h=c.horizon_s/self.N
        self.block_dt=self.n_per_block*self.h
        # Complete required prefix for feasible motion plus the maximum
        # bound-action infeasible trial. The full shared preview is accepted;
        # the controller never queries physical road samples beyond it.
        self.used_preview_points=min(c.preview_points,int(math.ceil((c.v_max_mps*c.horizon_s+.5*c.a_max*c.horizon_s**2+core.L1+core.L2+1)/c.preview_spacing_m))+1)
        self.previous=np.zeros(c.blocks)
        self.last_action=0.
        self.last_diagnostics={}
        self._build()

    def _build(self):
        c=self.cfg;h=self.h
        eye=np.eye(10);F=np.linalg.solve(eye-.5*h*self.A,eye+.5*h*self.A)
        G=np.linalg.solve(eye-.5*h*self.A,.5*h*self.B)
        U=ca.MX.sym('U',c.blocks)
        extra=self.used_preview_points if c.preview_interpolation in ('pchip','cubic') else 0
        P=ca.MX.sym('P',11+self.used_preview_points+extra)
        x=P[:10];v=P[10];coeff=P[11:]
        grid=(np.arange(self.used_preview_points)*c.preview_spacing_m-core.L2).tolist()
        xp=ca.MX.sym('xp');cp=ca.MX.sym('cp',self.used_preview_points+extra)
        if c.preview_interpolation in ('pchip','cubic'):
            raw_index=(xp+core.L2)/c.preview_spacing_m
            idx=ca.fmin(self.used_preview_points-2,ca.fmax(0,ca.floor(raw_index)))
            tau=raw_index-idx;dx=c.preview_spacing_m
            y0=cp[idx];y1=cp[idx+1];m0=cp[self.used_preview_points+idx];m1=cp[self.used_preview_points+idx+1]
            height=(2*tau**3-3*tau**2+1)*y0+(-2*tau**3+3*tau**2)*y1+(tau**3-2*tau**2+tau)*dx*m0+(tau**3-tau**2)*dx*m1
        elif c.preview_interpolation=='linear':
            lut=ca.interpolant('shared_height','linear',[grid],1)
            height=lut(xp,cp)
        else:raise ValueError('Unknown preview interpolant')
        road=ca.Function('shared_road',[xp,cp],[height,ca.jacobian(height,xp)])
        def inputs(s,vv):
            zf,sf=road(s+core.L1,coeff);zr,sr=road(s-core.L2,coeff)
            return ca.vertcat(zf,zr,sf*vv,sr*vv),sf,sr
        s=ca.MX(0.);u,sf,sr=inputs(s,v)
        aa=ca.dot(ca.DM(self.A[9]),x)+ca.dot(ca.DM(self.B[9]),u)
        cost=ca.MX(0.);constraints=[];end_states=[]
        for k in range(self.N):
            a=U[k//self.n_per_block]
            vn=v+a*h;sn=s+v*h+.5*a*h*h
            un,sfn,srn=inputs(sn,vn)
            xn=ca.mtimes(ca.DM(F),x)+ca.mtimes(ca.DM(G),u+un)
            an=ca.dot(ca.DM(self.A[9]),xn)+ca.dot(ca.DM(self.B[9]),un)
            # The physical environment integrates the same cost; only the
            # prediction model's available road representation is coarser.
            L0=c.Q_seat*aa*aa+c.Q_a*a*a+c.Q_v*(v-c.v_ref_mps)**2+c.Q_slope_v*v*v*(sf*sf+sr*sr)/2
            L1=c.Q_seat*an*an+c.Q_a*a*a+c.Q_v*(vn-c.v_ref_mps)**2+c.Q_slope_v*vn*vn*(sfn*sfn+srn*srn)/2
            cost+=h*(L0+L1)/2
            x,v,s,u,aa,sf,sr=xn,vn,sn,un,an,sfn,srn
            if (k+1)%self.n_per_block==0: constraints.append(v)
            end_states.append(ca.vertcat(s,v,aa))
        g=ca.vertcat(*constraints)
        self.objective=ca.Function('objective',[U,P],[cost,g])
        self.rollout_fun=ca.Function('prediction',[U,P],[ca.horzcat(*end_states)])
        options={'ipopt.print_level':0,'print_time':False,'ipopt.sb':'yes','ipopt.max_iter':c.max_iter,'ipopt.tol':c.tol,'ipopt.acceptable_tol':max(c.tol*10,1e-4),'ipopt.acceptable_iter':3,'ipopt.hessian_approximation':'exact','error_on_fail':False}
        self.solver=ca.nlpsol('mpc','ipopt',{'x':U,'p':P,'f':cost,'g':g},options)
        self.lbx=np.full(c.blocks,c.a_min);self.ubx=np.full(c.blocks,c.a_max)
        self.lbg=np.full(c.blocks,c.v_min_mps);self.ubg=np.full(c.blocks,c.v_max_mps)

    def parameter_vector(self,state,v,preview_heights):
        heights=np.asarray(preview_heights,float).reshape(-1)
        if len(heights)!=self.cfg.preview_points or not np.isfinite(heights).all(): raise ValueError('Shared preview mismatch')
        selected=heights[:self.used_preview_points]
        if self.cfg.preview_interpolation in ('pchip','cubic'):
            grid=np.arange(self.used_preview_points)*self.cfg.preview_spacing_m-core.L2
            spline=PchipInterpolator(grid,selected) if self.cfg.preview_interpolation=='pchip' else CubicSpline(grid,selected,bc_type='natural')
            slopes=spline.derivative()(grid)
            return np.r_[reduce_state(state),float(v),selected,slopes]
        return np.r_[reduce_state(state),float(v),selected]

    def solve(self,state,v,preview_heights):
        c=self.cfg;p=self.parameter_vector(state,v,preview_heights)
        centers=(np.arange(c.blocks)+.5)*self.block_dt
        guess=np.interp(centers+c.control_dt_s,centers,self.previous)
        start=time.perf_counter();message='';ok=False
        try:
            ans=self.solver(x0=np.clip(guess,c.a_min,c.a_max),p=p,lbx=self.lbx,ubx=self.ubx,lbg=self.lbg,ubg=self.ubg)
            actions=np.asarray(ans['x']).reshape(-1);stats=self.solver.stats()
            _,speeds=self.objective(actions,p);speeds=np.asarray(speeds).reshape(-1)
            feasible=np.isfinite(actions).all() and speeds.min()>=c.v_min_mps-1e-5 and speeds.max()<=c.v_max_mps+1e-5
            ok=bool(stats.get('success',False) and feasible)
            message=str(stats.get('return_status','unknown'));iters=int(stats.get('iter_count',-1))
            candidate_objective=float(ans['f'])
            if ok:
                self.previous=actions.copy();action=float(actions[0]);objective=float(ans['f'])
            else:
                if feasible:self.previous=actions.copy()
                action=self.last_action;objective=candidate_objective
        except Exception as exc:
            action=self.last_action;message=repr(exc);iters=-1;objective=float('nan');feasible=False
        action=float(np.clip(action,c.a_min,c.a_max))
        if v<=c.v_min_mps+1e-9: action=max(0.,action)
        if v>=c.v_max_mps-1e-9: action=min(0.,action)
        self.last_action=action
        self.last_diagnostics={'solver_success':ok,'solver_status':message,'solution_feasible':bool(feasible),'iterations':iters,'wall_time_s':time.perf_counter()-start,'objective':objective,'action':action}
        return action,dict(self.last_diagnostics)

    def config(self): return asdict(self.cfg)
