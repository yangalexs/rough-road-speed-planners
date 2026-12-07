"""Causal Wk-based vertical-seat metrics for dense simulated time histories.

Filter parameters: Larson Davis HVM200 Reference Manual, Rev L (2026),
Table4.2 and AppendixA.11, which identify the ISO8041 weighting definition.
https://larsondavis.com/contentstore/MktgContent/LinkedDocuments/LarsonDavis/HVM200-Manual.pdf
This numerical implementation is not a certified measurement instrument.
"""
from __future__ import annotations
import numpy as np
from scipy import signal
from functools import lru_cache

DEFAULT_FS=2000.
PARAMETERS={'highpass_hz':.4,'lowpass_hz':100.,'transition_zero_hz':12.5,
            'transition_poles_hz':12.5,'transition_Q':.63,
            'step_zeros_hz':2.37,'step_zeros_Q':.91,'step_poles_hz':3.35,'step_poles_Q':.91,'gain':1.}

def analog_sections():
    p=PARAMETERS;w1=2*np.pi*p['highpass_hz'];w2=2*np.pi*p['lowpass_hz']
    w3=2*np.pi*p['transition_zero_hz'];w4=2*np.pi*p['transition_poles_hz']
    w5=2*np.pi*p['step_zeros_hz'];w6=2*np.pi*p['step_poles_hz']
    return [([w2*w2],[1,np.sqrt(2)*w2,w2*w2]),
            ([1,0,0],[1,np.sqrt(2)*w1,w1*w1]),
            ([w4*w4/w3,w4*w4],[1,w4/p['transition_Q'],w4*w4]),
            ([1,w5/p['step_zeros_Q'],w5*w5],[1,w6/p['step_poles_Q'],w6*w6])]

@lru_cache(maxsize=8)
def wk_sos(fs=DEFAULT_FS):
    fs=float(fs)
    if fs<1000:raise ValueError('This protocol requires at least1000Hz; lower rates need separate validation')
    # Preserve the exact declared band-edge frequencies by the standard
    # digital Butterworth design; use the bilinear map for transition/step.
    sections=[signal.butter(2,PARAMETERS['lowpass_hz'],fs=fs,output='sos'),
              signal.butter(2,PARAMETERS['highpass_hz'],btype='highpass',fs=fs,output='sos')]
    for numerator,denominator in analog_sections()[2:]:
        b,a=signal.bilinear(numerator,denominator,fs=fs)
        sections.append(signal.tf2sos(b,a))
    sos=np.vstack(sections)
    if np.any(np.abs(signal.sos2zpk(sos)[1])>=1):raise AssertionError('Unstable weighting filter')
    return sos

def analog_gain(frequencies):
    z=2j*np.pi*np.asarray(frequencies,dtype=float)
    response=np.ones(z.shape,dtype=complex)
    for numerator,denominator in analog_sections():response*=np.polyval(numerator,z)/np.polyval(denominator,z)
    return np.abs(response)

def filter_wk_uniform(acceleration,fs=DEFAULT_FS):
    values=np.asarray(acceleration,dtype=np.float64)
    if values.ndim!=1 or not np.isfinite(values).all():raise ValueError('Finite one-dimensional acceleration required')
    # Causal, zero initial filter state: no future padding, detrending or filtfilt.
    return signal.sosfilt(wk_sos(float(fs)),values)

def resample_and_weight(t,acceleration,fs=DEFAULT_FS):
    t=np.asarray(t,dtype=np.float64);a=np.asarray(acceleration,dtype=np.float64)
    if t.ndim!=1 or a.shape!=t.shape or len(t)<2 or not np.isfinite(t).all() or not np.isfinite(a).all():raise ValueError('Malformed dense trajectory')
    if np.any(np.diff(t)<=0):raise ValueError('Strictly increasing time required')
    t=t-t[0];duration=float(t[-1]);fs=float(fs)
    if np.max(np.diff(t))>.002:raise ValueError('Sparse control-endpoint acceleration is not a valid dense input; use internal plant samples')
    times=np.arange(int(np.ceil(duration*fs))+1,dtype=np.float64)/fs
    raw=np.interp(times,t,a) # Interpolation, no downsampling of the declared1240Hz plant grid at default2000Hz.
    weighted=filter_wk_uniform(raw,fs)
    # Integrate over exactly the simulated exposure, not an integer sample count.
    # At most one endpoint sample is linearly interpolated from the causal
    # uniform output; the input is held for at most1/fs beyond the physical end.
    before=times<duration
    exact_times=np.r_[times[before],duration]
    exact_raw=np.r_[raw[before],np.interp(duration,times,raw)]
    exact_weighted=np.r_[weighted[before],np.interp(duration,times,weighted)]
    return exact_times,exact_raw,exact_weighted

def scalar_metrics(t,values):
    duration=float(t[-1]-t[0]);energy=float(np.trapezoid(values**2,t));dose4=float(np.trapezoid(values**4,t))
    rms=float(np.sqrt(energy/duration));peak=float(np.max(np.abs(values)))
    return {'rms_m_s2':rms,'peak_abs_m_s2':peak,'crest_factor':peak/rms if rms>0 else 0.,'vdv_m_s1p75':dose4**.25,'duration_s':duration,'energy_m2_s3':energy,'dose_fourth_power':dose4}

def dense_metrics(t,acceleration,fs=DEFAULT_FS):
    t=np.asarray(t,dtype=float);a=np.asarray(acceleration,dtype=float)
    ut,ua,wa=resample_and_weight(t,a,fs)
    raw=scalar_metrics(t,a);uniform=scalar_metrics(ut,ua);weighted=scalar_metrics(ut,wa)
    return {'duration_s':raw['duration_s'],'raw_dense':raw,'raw_uniform':uniform,'wk_weighted':weighted,
            'resampling_rms_difference_pct':100*(uniform['rms_m_s2']/raw['rms_m_s2']-1) if raw['rms_m_s2'] else 0.,
            'filter_fs_hz':float(fs),'interpretation_band_hz':[.5,80.],
            'initialization':'zero filter state, zero pre-start seat acceleration; simulation startup retained',
            'endpoint':'same actual route duration for raw and weighted integrals; no post-route filter tail included',
            'scope':'modeled vertical seat acceleration; no comfort category, exposure-limit or instrumentation-conformity claim'}

def protocol():
    return {'weighting':'Wk-based vertical-seat weighting','parameters':PARAMETERS,'resampling_hz':DEFAULT_FS,
            'sampling':'Linear interpolation from dense internal time stamps to2000Hz; no filtering from the sparse20Hz controller samples. All controller comparisons use the same complete run set.',
            'filter':'Four causal second-order sections. Butterworth bandlimits at0.4/100Hz; bilinear a-v transition and upward step. Zero initial state. No zero-phase forward/backward filter, no magnitude squaring, no per-window filter restart.',
            'duration':'Exact physical route exposure; no unreported warm-up removal. Full-route startup retained. Endpoint adjustment less than0.0005s; after-route filter tail excluded.',
            'metrics':'Wk-weighted RMS, absolute peak, crest factor and VDV; VDV units m/s^1.75. Report travel/exposure duration beside every dose.',
            'limits':'Single simulated vertical seat channel. Not a measured whole-body exposure or certification.0.5-80Hz interpretation band; numerical filter response independently checked.',
            'sources':[{'title':'HVM200 Reference Manual RevL, Table4.2 andA.11','url':'https://larsondavis.com/contentstore/MktgContent/LinkedDocuments/LarsonDavis/HVM200-Manual.pdf'},
                       {'title':'ISO2631-1:1997 official status and scope','url':'https://www.iso.org/standard/7612.html'}]}
