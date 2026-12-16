"""Thin callable adapters: import the installed matching ObsPy, not the extracted snapshot.
These functions require ObsPy in the host project and must be smoke-tested on Windows.
"""
def ppsd(stream,inventory,seconds=3600,overlap=.5):
    from obspy.signal import PPSD
    out={}
    for ns in sorted({tr.id for tr in stream}):
        for fs in sorted({tr.stats.sampling_rate for tr in stream if tr.id==ns}):
            from obspy import Stream
            part=Stream([tr.copy() for tr in stream if tr.id==ns and tr.stats.sampling_rate==fs]); part.sort()
            if not part:continue
            # caller splits response epochs and gaps before passing data; PPSD uses original counts
            p=PPSD(part[0].stats,metadata=inventory,ppsd_length=seconds,overlap=overlap,skip_on_gaps=True)
            p.add(part); out[(ns,fs)]=p
    return out

def pick_ar(z,n,e,fs,fmin=1.,fmax=20.,lta_p=1.,sta_p=.1,lta_s=4.,sta_s=.5,m_p=2,m_s=8,l_p=.1,l_s=.2):
    from obspy.signal.trigger import ar_pick
    import numpy as np
    x=[np.asarray(v,dtype=float) for v in (z,n,e)]
    if len({len(v) for v in x})!=1 or not all(np.isfinite(v).all() for v in x) or not 0<fmin<fmax<fs/2:raise ValueError('invalid aligned waveforms or band')
    return ar_pick(*x,fs,fmin,fmax,lta_p,sta_p,lta_s,sta_s,m_p,m_s,l_p,l_s,s_pick=True)

def theoretical_arrivals(station_lat,station_lon,event_lat,event_lon,depth_km,origin_utc,model='iasp91',phases=('P','S','p','s','Pg','Sg','Pn','Sn')):
    from obspy import UTCDateTime
    from obspy.geodetics import locations2degrees,gps2dist_azimuth
    from obspy.taup import TauPyModel
    deg=locations2degrees(event_lat,event_lon,station_lat,station_lon); dist,az,baz=gps2dist_azimuth(event_lat,event_lon,station_lat,station_lon)
    arr=TauPyModel(model=model).get_travel_times(source_depth_in_km=depth_km,distance_in_degree=deg,phase_list=list(phases))
    return dict(distance_deg=deg,distance_m=dist,azimuth=az,back_azimuth=baz,arrivals=[dict(phase=a.name,time_s=a.time,utc=str(UTCDateTime(origin_utc)+a.time),takeoff_deg=a.takeoff_angle,incident_deg=a.incident_angle) for a in arr])

def response_correct_segment(trace,inventory,output='VEL',pre_filt=None,water_level=60):
    import numpy as np
    if not np.isfinite(trace.data).all():raise ValueError('split true gaps and response epochs before correction')
    if output not in ('DISP','VEL','ACC'):raise ValueError('unknown output quantity')
    return trace.copy().remove_response(inventory=inventory,output=output,pre_filt=pre_filt,water_level=water_level)

def dispersion(period_s,thickness_m,vp_m_s,vs_m_s,density_kg_m3,wave='rayleigh',mode=0,kind='phase'):
    import numpy as np
    from disba import PhaseDispersion,GroupDispersion
    cls={'phase':PhaseDispersion,'group':GroupDispersion}[kind]
    model=cls(np.asarray(thickness_m)/1000,np.asarray(vp_m_s)/1000,np.asarray(vs_m_s)/1000,np.asarray(density_kg_m3)/1000)
    out=model(np.sort(np.asarray(period_s,float)),mode=mode,wave=wave)
    return dict(period_s=out.period,velocity_m_s=out.velocity*1000,mode=mode,wave=wave,kind=kind)
