"""Same move-blocked NMPC predictor, efficient modal filtering and analytic AD.

Linear dynamics are diagonalized once. scipy.signal.lfilter computes each modal
recurrence and its action sensitivities in compiled code. SLSQP solves the same
bounded four-variable nonlinear shooting problem; this is not a surrogate cost.
"""
from __future__ import annotations
import time,hashlib
from pathlib import Path
import numpy as np
from scipy.interpolate import CubicHermiteSpline
from scipy.signal import lfilter
from scipy.optimize import minimize,LinearConstraint
from move_blocked_mpc import MoveBlockedMPC,MPCConfig
from experiment_paths import RUN_ROOT,SEGMENTS
SOURCE_SHA_AT_IMPORT=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

class FastModalMPC(MoveBlockedMPC):
    def _build(self):
        c=self.cfg;h=self.h;I=np.eye(10)
        if c.preview_interpolation!='cubic':raise ValueError('FastModalMPC requires natural-cubic shared-preview interpolation')
        self.F=np.linalg.solve(I-.5*h*self.A,I+.5*h*self.A)
        self.G=np.linalg.solve(I-.5*h*self.A,.5*h*self.B)
        self.eigenvalues,self.V=np.linalg.eig(self.F);self.Vinv=np.linalg.inv(self.V)
        if np.linalg.cond(self.V)>1e8:raise ValueError('Ill-conditioned modal transform')
        self.modal_G=self.Vinv@self.G;self.seat_modal=self.A[9]@self.V
        self.action_map=np.repeat(np.eye(c.blocks),self.n_per_block,axis=0)
        self.v_jac=np.vstack([np.zeros((1,c.blocks)),h*np.cumsum(self.action_map,axis=0)])
        self.s_jac=np.vstack([np.zeros((1,c.blocks)),np.cumsum(.5*h*(self.v_jac[:-1]+self.v_jac[1:]),axis=0)])
        self.time_grid=np.arange(self.N+1)*h
        self.speed_end_jac=self.v_jac[self.n_per_block::self.n_per_block]
        self.filter_a=[np.array([1.,-lam],complex) for lam in self.eigenvalues]
        self.bounds=[(c.a_min,c.a_max)]*c.blocks

    def predictor(self,actions,p,gradient=True):
        c=self.cfg;u=np.asarray(actions,float);x0=p[:10];v0=p[10]
        n=self.used_preview_points;grid=np.arange(n)*c.preview_spacing_m-1.633
        spline=CubicHermiteSpline(grid,p[11:11+n],p[11+n:11+2*n])
        velocities=v0+self.v_jac@u
        positions=v0*self.time_grid+self.s_jac@u
        yf=positions+1.784;yr=positions-1.633
        zf=spline(yf);zr=spline(yr);sf=spline(yf,1);sr=spline(yr,1)
        inputs=np.array([zf,zr,sf*velocities,sr*velocities])
        force=self.modal_G@(inputs[:,:-1]+inputs[:,1:])
        modal_initial=self.Vinv@x0
        modes=np.empty((10,self.N),complex)
        for j in range(10):
            modes[j],_=lfilter([1.],self.filter_a[j],force[j],zi=[self.eigenvalues[j]*modal_initial[j]])
        seat=np.r_[float(self.A[9]@x0+self.B[9]@inputs[:,0]),np.real(self.seat_modal@modes+self.B[9]@inputs[:,1:])]
        accel=self.action_map@u
        grade2=(sf*sf+sr*sr)*.5
        cost=float(c.Q_seat*np.trapezoid(seat*seat,dx=self.h)+c.Q_a*np.sum(accel*accel)*self.h+c.Q_v*np.trapezoid((velocities-c.v_ref_mps)**2,dx=self.h)+c.Q_slope_v*np.trapezoid(velocities*velocities*grade2,dx=self.h))
        if not gradient:return cost,dict(s=positions,v=velocities,a_seat=seat)
        ds=self.s_jac;dv=self.v_jac
        dsf=spline(yf,2)[:,None]*ds;dsr=spline(yr,2)[:,None]*ds
        dinputs=np.array([sf[:,None]*ds,sr[:,None]*ds,dsf*velocities[:,None]+sf[:,None]*dv,dsr*velocities[:,None]+sr[:,None]*dv])
        dforce=np.einsum('ab,btk->atk',self.modal_G,dinputs[:,:-1]+dinputs[:,1:])
        dmodes=np.empty((10,self.N,c.blocks),complex)
        for j in range(10):dmodes[j]=lfilter([1.],self.filter_a[j],dforce[j],axis=0)
        dseat=np.vstack([np.zeros((1,c.blocks)),np.real(np.einsum('a,atk->tk',self.seat_modal,dmodes)+np.einsum('a,atk->tk',self.B[9],dinputs[:,1:]))])
        grad=(2*c.Q_seat*np.trapezoid(seat[:,None]*dseat,dx=self.h,axis=0)+2*c.Q_a*self.h*np.sum(accel[:,None]*self.action_map,axis=0)+2*c.Q_v*np.trapezoid((velocities-c.v_ref_mps)[:,None]*dv,dx=self.h,axis=0)+c.Q_slope_v*np.trapezoid(2*velocities[:,None]*dv*grade2[:,None]+velocities[:,None]**2*(sf[:,None]*dsf+sr[:,None]*dsr),dx=self.h,axis=0))
        return cost,grad

    def solve(self,state,v,preview_heights):
        started=time.perf_counter()
        c=self.cfg;p=self.parameter_vector(state,v,preview_heights)
        centers=(np.arange(c.blocks)+.5)*self.block_dt
        guess=np.interp(centers+c.control_dt_s,centers,self.previous)
        predicted=float(v)+self.speed_end_jac@guess
        if predicted.min()<c.v_min_mps or predicted.max()>c.v_max_mps:guess=np.zeros(c.blocks)
        constraint=LinearConstraint(self.speed_end_jac,np.full(c.blocks,c.v_min_mps-float(v)),np.full(c.blocks,c.v_max_mps-float(v)))
        try:
            result=minimize(lambda a:self.predictor(a,p),guess,jac=True,method='SLSQP',bounds=self.bounds,constraints=[constraint],options={'maxiter':c.max_iter,'ftol':c.tol,'disp':False})
        except (ValueError,FloatingPointError,np.linalg.LinAlgError) as exc:
            diag={'solver_success':False,'solution_feasible':False,'solver_status':f'{type(exc).__name__}: {exc}','iterations':0,'function_evaluations':0,'wall_time_s':time.perf_counter()-started,'objective':None,'action':float(self.last_action),'optimizer':'SLSQP_analytic_modal_gradient'}
            self.last_diagnostics=diag
            return float(self.last_action),diag
        a=np.asarray(result.x);speed=float(v)+self.speed_end_jac@a
        feasible=bool(np.isfinite(a).all() and np.isfinite(result.fun) and speed.min()>=c.v_min_mps-1e-6 and speed.max()<=c.v_max_mps+1e-6)
        ok=bool(result.success and feasible)
        if feasible:self.previous=a.copy()
        action=float(a[0]) if ok else self.last_action
        action=float(np.clip(action,c.a_min,c.a_max))
        if v<=c.v_min_mps+1e-9:action=max(0.,action)
        if v>=c.v_max_mps-1e-9:action=min(0.,action)
        self.last_action=action
        diag={'solver_success':ok,'solution_feasible':feasible,'solver_status':str(result.message),'iterations':int(result.nit),'function_evaluations':int(result.nfev),'wall_time_s':time.perf_counter()-started,'objective':float(result.fun),'action':action,'optimizer':'SLSQP_analytic_modal_gradient'}
        self.last_diagnostics=diag
        return action,diag

    def config(self):
        return dict(super().config(),optimizer='SLSQP_analytic_modal_gradient',modal_condition_number=float(np.linalg.cond(self.V)))

def validate_fast():
    import json,sys
    from pathlib import Path
    root=Path(__file__).resolve().parent;sys.path.insert(0,str(root.parent/'environment'))
    from common_env import VehicleEnv
    e=VehicleEnv([SEGMENTS/'WGAN_tune_120002_bump200m.csv'],dict(preview_ds=.05))
    reference=MoveBlockedMPC();fast=FastModalMPC()
    p=fast.parameter_vector(e.state,e.v,e.preview()[1]);a=np.array([-.31,.17,-.11,.09])
    cost,grad=fast.predictor(a,p);reference_cost=float(reference.objective(a,p)[0]);pred=np.asarray(reference.rollout_fun(a,p))
    _,trace=fast.predictor(a,p,False)
    eps=1e-5;fd=np.array([(fast.predictor(a+np.eye(4)[i]*eps,p)[0]-fast.predictor(a-np.eye(4)[i]*eps,p)[0])/(2*eps) for i in range(4)])
    checks={'cost_abs_difference_vs_casadi':abs(cost-reference_cost),'seat_max_abs_difference_vs_casadi':float(np.max(np.abs(trace['a_seat'][1:]-pred[2]))),'gradient_max_abs_difference_vs_centered_fd':float(np.max(np.abs(grad-fd))),'gradient':grad.tolist(),'finite_difference_gradient':fd.tolist(),'modal_condition_number':float(np.linalg.cond(fast.V))}
    assert checks['cost_abs_difference_vs_casadi']<1e-7
    assert checks['seat_max_abs_difference_vs_casadi']<1e-9
    assert checks['gradient_max_abs_difference_vs_centered_fd']<1e-3
    samples=[]
    for _ in range(3):samples.append(fast.solve(e.state,e.v,e.preview()[1])[1])
    checks['solve_probes']=samples;checks['passed']=all(r['solver_success'] for r in samples)
    (RUN_ROOT/'fast_modal_validation.json').write_text(json.dumps(checks,indent=2),encoding='utf-8');print(json.dumps(checks,indent=2))

if __name__=='__main__':validate_fast()
