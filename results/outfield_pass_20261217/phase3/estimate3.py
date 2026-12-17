"""Fixed, match-clustered, descriptive comparisons of attempts toward two different targets."""
from collections import defaultdict
import numpy as np

NBOOT=10000
SEED=20261217
CORE=("advance_keep","kept_or_shot","failed","progress","direct","onward","third","retained",
      "received","visible_progress","shot","threat","turnover","deep_loss","unresolved","redirected",
      "no_position","pressured")
ENDPOINTS=(*CORE,"free","escape","escape_P")
BASIC=("advance_keep","kept_or_shot","failed","progress","direct","onward","free","escape")
XNAME=("switch","x","wide","near","density","ahead","risk0","len0","len1")
def design(r,action=False):
    x=[r["played"],r["x"]/25,r["wide"]/20,min(15,r["near"])/5,r["density"]/2,
       r["ahead"]/4,r["risk"][0]/.05,r["length"][0]/20,r["length"][1]/20]
    if action:
        x.extend([r["length"][r["played"]]/20,r["forward"]/20])
    return x

def draws(n):
    res=np.random.default_rng(SEED).multinomial(n,np.ones(n)/n,NBOOT)
    return np.vstack([np.ones(n),res])

def interval(values):
    point=values[0]
    boot=values[1:][np.isfinite(values[1:])]
    bounds=np.quantile(boot,[.025,.975])*100 if len(boot)>=.95*NBOOT else [None,None]
    return dict(pp=point*100 if np.isfinite(point) else None,lo=bounds[0],hi=bounds[1],valid=len(boot))

def centered(rows,midlist,endpoints,team=False,action=False):
    # Demean before resampling. Each copy of a cluster has its original nuisance intercept(s).
    p=len(XNAME)+2*action
    pieces=np.zeros((len(midlist),p,p+len(endpoints)))
    groups=defaultdict(list)
    for r in rows:
        groups[(r['mid'],r['team'] if team else 0)].append(r)
    for (mid,_),sub in groups.items():
        x=np.array([design(r,action) for r in sub],float)
        y=np.array([[r[k] for k in endpoints] for r in sub],float)
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError("Missing control or outcome")
        x-=x.mean(axis=0)
        y-=y.mean(axis=0)
        pieces[midlist.index(mid)]+=x.T @ np.hstack((x,y))
    return pieces

def slopes(pieces,weights):
    # One solve for the coefficient of interest, shared across outcomes on the same sample.
    n,p,total=pieces.shape
    matrices=(weights @ pieces.reshape(n,-1)).reshape(len(weights),p,total)
    gram=matrices[:,:,:p]
    eig=np.linalg.eigvalsh(gram)
    valid=eig[:,0]>1.e-10*np.maximum(1.,eig[:,-1])
    slopes=np.full((len(weights),total-p),np.nan)
    if valid.any():
        eye=np.zeros((valid.sum(),p,1))
        eye[:,0,0]=1.
        w=np.linalg.solve(gram[valid],eye)
        slopes[valid]=np.einsum('bik,bij->bj',w,matrices[valid,:,p:])
    return slopes

def rate(rows,k):
    obs=[r[k] for r in rows if r[k] is not None]
    return dict(yes=int(sum(obs)),n=len(obs),pct=100*sum(obs)/len(obs) if obs else None)

def estimates(rows,ids,keys=ENDPOINTS,team=False,action=False):
    # The pressure outcomes have their own at-risk sets.
    weights=draws(len(ids))
    groups=defaultdict(list)
    for k in keys:
        groups[tuple(i for i,r in enumerate(rows) if r[k] is not None
              and (not action or r["forward"] is not None))].append(k)
    result={}
    for indexes,names in groups.items():
        obs=[rows[i] for i in indexes]
        totals=np.zeros((len(ids),2,1+len(names)))
        for r in obs:
            totals[ids.index(r["mid"]),r['played']]+=[1]+[r[k] for k in names]
        counts=(weights @ totals.reshape(len(ids),-1)).reshape(len(weights),2,-1)
        with np.errstate(divide='ignore',invalid='ignore'):
            prob=counts[:,:,1:]/counts[:,:,:1]
            delta=prob[:,1]-prob[:,0]
        pieces=centered(obs,ids,names,team,action)
        adj=slopes(pieces,weights)
        for i,k in enumerate(names):
            result[k]=dict(reference=rate([r for r in obs if r['played']==0],k),
                proposed=rate([r for r in obs if r['played']==1],k),
                crude=interval(delta[:,i]),adjusted=interval(adj[:,i]),
                games_both=int((totals[:,:,0]>0).all(axis=1).sum()))
    return result

def pairs(rows,ids):
    # Fixed deterministic order and calipers. No replacement. Diagnostics only.
    game_counts=[]
    matched=[]
    for mid in ids:
        a=[r for r in rows if r["mid"]==mid and r["played"]==0]
        b=[r for r in rows if r["mid"]==mid and r["played"]==1]
        edges=[]
        for i,r in enumerate(a):
            for j,t in enumerate(b):
                dx=abs(r["x"]-t["x"])
                dr=abs(r["risk"][0]-t["risk"][0])
                if dx>20 or r["pressured"]!=t["pressured"] or dr>.05:
                    continue
                distance=dx/20+dr/.05+abs(r["wide"]-t["wide"])/17+abs(min(r["near"],15)-min(t["near"],15))/5
                edges.append((distance,i,j))
        used_a,used_b=set(),set()
        for _,i,j in sorted(edges):
            if i in used_a or j in used_b:
                continue
            matched.append((a[i],b[j]))
            used_a.add(i)
            used_b.add(j)
        game_counts.append(len(used_a))
    weights=draws(len(ids))
    results={}
    for k in BASIC:
        t=np.zeros((len(ids),3))
        for a,b in matched:
            if a[k] is not None and b[k] is not None:
                t[ids.index(a["mid"])]+=[1,a[k],b[k]]
        counts=weights@t
        with np.errstate(divide='ignore',invalid='ignore'):
            delta=(counts[:,2]-counts[:,1])/counts[:,0]
        results[k]=dict(n=int(counts[0,0]),reference=int(counts[0,1]),proposed=int(counts[0,2]),crude=interval(delta))
    return dict(pairs=len(matched),games=sum(x>0 for x in game_counts),by_game=game_counts,results=results,
                balance=balance([r for ab in matched for r in ab]))

def balance(rows):
    features=dict(x=lambda r:r["x"],wide=lambda r:r["wide"],near=lambda r:min(15,r["near"]),
              density=lambda r:r["density"],ahead=lambda r:r["ahead"],reference_risk=lambda r:r["risk"][0],
              proposed_risk=lambda r:r["risk"][1],original_length=lambda r:r["length"][0],
              proposal_length=lambda r:r["length"][1],chosen_length=lambda r:r["length"][r["played"]],
              forward=lambda r:r["forward"],pressured=lambda r:r["pressured"])
    out={}
    for k,func in features.items():
        arms=[np.array([func(r) for r in rows if r['played']==v and func(r) is not None]) for v in (0,1)]
        if min(map(len,arms))<2:
            continue
        a,b=arms
        s=np.sqrt((a.var(ddof=1)+b.var(ddof=1))/2)
        out[k]=dict(reference=a.mean(),proposed=b.mean(),smd=(b.mean()-a.mean())/s if s else None)
    return out

def decide(main,ids):
    z=main['advance_keep']
    def bound(k,direction,condition):
        v=main[k]['adjusted'][direction]
        return bool(v is not None and condition(v))
    checks=dict(sample=len(ids)==16 and z['games_both']>=12 and min(z[k]['n'] for k in ('reference','proposed'))>=50,
                identified=z["adjusted"]["pp"] is not None,
                progress=bound("advance_keep","lo",lambda s:s>0),
                failure=bound("failed","hi",lambda s:s<=5),
                possession=bound("kept_or_shot","lo",lambda s:s>=-5))
    return dict(criteria=checks,meets_screen=all(checks.values()))
