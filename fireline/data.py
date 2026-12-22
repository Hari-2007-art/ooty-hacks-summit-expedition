import numpy as np
import pandas as pd

SIZE=64
ALIASES={
"elevation":["elev","altitude","height","dem"],
"slope":["slope","gradient"],
"vegetation":["veget","fuel","ndvi","landcover","canopy"],
"moisture":["moist","fuel_moist","soil_water"],
"temperature":["temp"],
"wind":["wind_speed","windspeed","wind"],
"latitude":["latitude","lat"],
"longitude":["longitude","lon","lng"],
"fire":["burn","fire","ignition","active"]
}

def demo_grid():
    rng=np.random.default_rng(21)
    y,x=np.mgrid[0:SIZE,0:SIZE]
    elev=450+120*np.sin(x/10)+75*np.cos(y/13)+rng.normal(0,8,(SIZE,SIZE))
    slope=np.clip(np.hypot(np.gradient(elev,axis=0),np.gradient(elev,axis=1))*2,0,45)
    vegetation=np.clip(.45+.25*np.sin(x/8)*np.cos(y/9)+rng.normal(0,.08,(SIZE,SIZE)),.05,1)
    moisture=np.clip(.28+.2*np.cos(x/12)+rng.normal(0,.05,(SIZE,SIZE)),.03,.9)
    return {"elevation":elev,"slope":slope,"vegetation":vegetation,"moisture":moisture,
            "temperature":np.full((SIZE,SIZE),34.0),"wind":np.full((SIZE,SIZE),22.0),
            "initial_fire":np.zeros((SIZE,SIZE),dtype=np.uint8)}

def _norm(series):
    s=pd.to_numeric(series,errors="coerce")
    if s.notna().sum()==0: return None
    lo,hi=s.quantile(.02),s.quantile(.98)
    if pd.isna(lo) or pd.isna(hi): return None
    if hi-lo<1e-9: return np.full(len(s),float(s.fillna(s.median()).iloc[0]))
    return np.clip((s.fillna(s.median())-lo)/(hi-lo),0,1).to_numpy()

def load_and_grid(df,mapping):
    original=len(df)
    df=df.drop_duplicates().copy()
    duplicates=original-len(df)
    # resolve columns to normalized arrays; absent fields receive conservative defaults
    out={}
    defaults={"elevation":.35,"slope":.15,"vegetation":.6,"moisture":.35,"temperature":.55,"wind":.35}
    used={}
    for key in ["elevation","slope","vegetation","moisture","temperature","wind"]:
        col=mapping.get(key)
        if col and col!="(not available)" and col in df:
            arr=_norm(df[col])
            if arr is not None:
                out[key]=arr.reshape(-1); used[key]=str(col); continue
        out[key]=np.full(len(df),defaults[key])
    # Coordinate-based binning where possible; otherwise preserve row order in a 64x64 raster.
    lat=mapping.get("latitude"); lon=mapping.get("longitude")
    grid={}
    coord_ok=lat in df.columns and lon in df.columns and pd.to_numeric(df[lat],errors="coerce").notna().sum()>1 and pd.to_numeric(df[lon],errors="coerce").notna().sum()>1
    if coord_ok:
        la=pd.to_numeric(df[lat],errors="coerce"); lo=pd.to_numeric(df[lon],errors="coerce")
        yi=np.clip(((la-la.min())/(la.max()-la.min()+1e-9)*(SIZE-1)).fillna(0).astype(int),0,SIZE-1)
        xi=np.clip(((lo-lo.min())/(lo.max()-lo.min()+1e-9)*(SIZE-1)).fillna(0).astype(int),0,SIZE-1)
        for k,vals in out.items():
            temp=np.full((SIZE,SIZE),np.nan)
            sums=np.zeros((SIZE,SIZE)); counts=np.zeros((SIZE,SIZE))
            for y,x,v in zip(yi,xi,vals):
                sums[y,x]+=v; counts[y,x]+=1
            mask=counts>0; temp[mask]=sums[mask]/counts[mask]
            fill=float(np.nanmedian(temp)) if np.isfinite(temp).any() else defaults.get(k,.3)
            grid[k]=np.nan_to_num(temp,nan=fill)
    else:
        n=min(len(df),SIZE*SIZE)
        for k,vals in out.items():
            arr=np.full(SIZE*SIZE,np.nan); arr[:n]=vals[:n]
            fill=float(np.nanmedian(arr)) if np.isfinite(arr).any() else defaults.get(k,.3)
            grid[k]=np.nan_to_num(arr,nan=fill).reshape(SIZE,SIZE)
    # Map normalized values into useful approximate physical scales
    grid["elevation"]=grid["elevation"]*1800
    grid["slope"]=grid["slope"]*45
    grid["vegetation"]=grid["vegetation"]
    grid["moisture"]=grid["moisture"]
    grid["temperature"]=grid["temperature"]*45+5
    grid["wind"]=grid["wind"]*45
    firecol=mapping.get("fire")
    fire=np.zeros((SIZE,SIZE),dtype=np.uint8)
    if firecol in df.columns:
        raw=pd.to_numeric(df[firecol],errors="coerce").fillna(0).to_numpy()
        vals=(raw>0).astype(np.uint8)
        if coord_ok:
            for y,x,v in zip(yi,xi,vals): fire[y,x]=max(fire[y,x],v)
        else: fire.ravel()[:min(len(vals),SIZE*SIZE)]=vals[:SIZE*SIZE]
    grid["initial_fire"]=fire
    report={"input_rows":original,"rows_after_duplicate_removal":len(df),"duplicates_removed":duplicates,
            "grid_shape":[SIZE,SIZE],"coordinate_binning":bool(coord_ok),"mapped_columns":used,
            "missing_or_unmapped_layers":[k for k in ["elevation","slope","vegetation","moisture","temperature","wind"] if k not in used],
            "note":"Numeric layers are normalized by 2nd/98th percentiles then scaled to simulation units. Review mappings and units against organizer metadata."}
    return grid,report

def make_training_examples(grid,env,n=1200):
    rng=np.random.default_rng(4)
    y=rng.integers(0,64,n); x=rng.integers(0,64,n)
    rows=[]
    for yy,xx in zip(y,x):
        vals=[grid["elevation"][yy,xx],grid["slope"][yy,xx],grid["vegetation"][yy,xx],grid["moisture"][yy,xx],env["temperature"],env["wind_speed"],env["humidity"]]
        risk=(.22*vals[1]/45+.28*vals[2]+.2*(1-vals[3])+.14*env["wind_speed"]/60+.1*env["temperature"]/48+.06*(1-env["humidity"]/100))
        prompt=f"Assess wildfire spread risk at grid cell ({xx},{yy}) with elevation={vals[0]:.1f}m, slope={vals[1]:.2f}deg, vegetation={vals[2]:.3f}, moisture={vals[3]:.3f}, temperature={env['temperature']}C, wind={env['wind_speed']}km/h, humidity={env['humidity']}%."
        completion=f"Estimated proxy risk={min(1,max(0,risk)):.3f}. Monitor {'high' if risk>.65 else 'moderate' if risk>.4 else 'lower'} risk conditions; this is a synthetic training label, not an observed fire outcome."
        rows.append({"prompt":prompt,"completion":completion})
    return pd.DataFrame(rows)
