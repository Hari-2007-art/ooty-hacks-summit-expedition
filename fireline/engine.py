import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

def risk_map(grid,env):
    veg=grid["vegetation"]; moist=grid["moisture"]; slope=grid["slope"]/45
    temp=np.clip((env["temperature"]-10)/38,0,1)
    wind=np.clip(env["wind_speed"]/60,0,1)
    humidity=1-env["humidity"]/100
    r=.24*veg+.2*(1-moist)+.18*slope+.16*temp+.16*wind+.06*humidity
    return np.clip(r,0,1)

def _features(grid,env):
    return np.stack([grid["elevation"]/1800,grid["slope"]/45,grid["vegetation"],grid["moisture"],
        np.full((64,64),env["temperature"]/50),np.full((64,64),env["wind_speed"]/60),
        np.full((64,64),env["humidity"]/100)],axis=-1)

def train_predictor(grid,env):
    X=_features(grid,env).reshape(-1,7)
    risk=risk_map(grid,env).ravel()
    # Synthetic proxy targets to provide an executable baseline when no labeled history is supplied.
    rng=np.random.default_rng(11)
    y=(risk+rng.normal(0,.055,len(risk))>.53).astype(int)
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.25,random_state=42,stratify=y)
    model=RandomForestClassifier(n_estimators=100,max_depth=8,class_weight="balanced",random_state=42,n_jobs=-1)
    model.fit(Xtr,ytr)
    return model,accuracy_score(yte,model.predict(Xte)),["elevation","slope","vegetation","moisture","temperature","wind speed","humidity"]

def _spread_probability(risk,grid,env,dy,dx):
    # Directional wind factor and uphill acceleration; simplified physics-inspired cellular spread.
    angle=np.degrees(np.arctan2(dx,-dy))%360
    diff=np.radians((angle-env["wind_dir"]+180)%360-180)
    wind_factor=1+.75*np.cos(diff)*min(env["wind_speed"]/40,1)
    uphill=np.maximum(0,(grid["elevation"]-np.roll(grid["elevation"],shift=(dy,dx),axis=(0,1)))/500)
    return np.clip((.06+.34*risk)*wind_factor*(1+.35*uphill)*(1-grid["moisture"]*.55),0,.85)

def simulate(grid,env,strategy="optimized",steps=24,units=4):
    rng=np.random.default_rng(2026)
    risk=risk_map(grid,env)
    fire=grid["initial_fire"].astype(bool).copy()
    if not fire.any(): fire[32,32]=True
    agents=[(8+i*14,8+(i%2)*44) for i in range(units)]
    initial=fire.copy(); burned=fire.copy(); frames=[]; used=0; travel=0; contained=None; cooldown=[0 for _ in agents]
    neighbors=[(-1,0),(1,0),(0,-1),(0,1),(-1,-1),(-1,1),(1,-1),(1,1)]
    for t in range(steps):
        # Agent placement: baseline pursues nearest active fire; optimized goes to highest-risk active frontier.
        fy,fx=np.where(fire)
        if len(fx)==0:
            contained=t*10 if contained is None else contained
            frames.append({"fire":fire.copy(),"agents":agents.copy()}); break
        new_agents=[]
        for idx,(ay,ax) in enumerate(agents):
            if strategy=="baseline":
                target_idx=np.argmin((fy-ay)**2+(fx-ax)**2)
                ty,tx=int(fy[target_idx]),int(fx[target_idx])
            else:
                scores=risk[fy,fx]+.15/(1+np.sqrt((fy-ay)**2+(fx-ax)**2))
                target_idx=int(np.argmax(scores)); ty,tx=int(fy[target_idx]),int(fx[target_idx])
            ny=ay+int(np.sign(ty-ay)); nx=ax+int(np.sign(tx-ax))
            travel+=abs(ny-ay)+abs(nx-ax)
            new_agents.append((ny,nx))
            # Suppression radius and per-step capacity/cooldown abstraction
            radius=2 if strategy=="optimized" else 1
            if cooldown[idx] <= 0:
                y0,y1=max(0,ny-radius),min(64,ny+radius+1); x0,x1=max(0,nx-radius),min(64,nx+radius+1)
                patch=fire[y0:y1,x0:x1]
                before=int(patch.sum())
                if before:
                    patch[:]=False
                    used+=before
                    cooldown[idx]=1  # one-step operational cooldown after suppression
            else:
                cooldown[idx]-=1
        agents=new_agents
        nxt=fire.copy()
        for dy,dx in neighbors:
            shifted=np.roll(np.roll(fire,dy,axis=0),dx,axis=1)
            prob=_spread_probability(risk,grid,env,dy,dx)
            if dy == -1: shifted[-1,:]=False
            if dy == 1: shifted[0,:]=False
            if dx == -1: shifted[:,-1]=False
            if dx == 1: shifted[:,0]=False
            ign=shifted & (~fire) & (rng.random((64,64))<prob)
            nxt |= ign
        # Boundary conditions: no wrap-around propagation
        nxt[0,:]=fire[0,:] | nxt[0,:]; nxt[-1,:]=fire[-1,:] | nxt[-1,:]
        nxt[:,0]=fire[:,0] | nxt[:,0]; nxt[:,-1]=fire[:,-1] | nxt[:,-1]
        fire=nxt
        burned |= fire
        frames.append({"fire":fire.copy(),"agents":agents.copy()})
    burned_count=int(burned.sum())
    return {"frames":frames,"burned_cells":burned_count,"burned_area_ha":burned,"containment_min":contained if contained is not None else steps*10,
            "resource_units":used,"travel_cells":travel,"strategy":strategy}

def compare_runs(base,opt):
    rows=[]
    for metric,label in [("burned_area_ha","Burned area (ha)"),("containment_min","Containment time (min)"),("resource_units","Suppression actions"),("travel_cells","Unit travel (cells)")]:
        rows.extend([{"Metric":label,"Strategy":"Baseline","Value":getattr_metric(base,metric)},
                     {"Metric":label,"Strategy":"Optimized","Value":getattr_metric(opt,metric)}])
    br=base["burned_area_ha"]; orr=opt["burned_area_ha"]
    return {"rows":rows,"burn_reduction":100*(br-orr)/max(br,1),
            "resource_reduction":100*(base["resource_units"]-opt["resource_units"])/max(base["resource_units"],1)}
def getattr_metric(d,k): return d[k]
