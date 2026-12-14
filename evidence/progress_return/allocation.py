"""Fixed allocation experiment using anonymous offer strata."""
from pathlib import Path
import numpy as np

DRAWS, SEED, PRIMARY = 5000, 20261214, "progress"

def describe(x):
    return dict(mean=float(np.mean(x)),q025=float(np.quantile(x,.025)),q975=float(np.quantile(x,.975)))


def allocation(rows,rng):
    n=len(rows)
    def vector(f):return np.array([bool(f(t)) for t in rows])
    early=vector(lambda t:t['stops']['ready']==t['entry']+1)
    late=vector(lambda t:t['stops']['ready']==20)
    direct=vector(lambda t:t['stops'][PRIMARY]==t['entry']+1)
    delayed=vector(lambda t:t['stops'][PRIMARY]==20)
    valid=vector(lambda t:t['stops']['any_ready'])
    probe=vector(lambda t:t['preview']['no_fallback'])
    prior=vector(lambda t:t['taken'])
    live=vector(lambda t:t['stops']['k20'])
    assert np.all(~early|direct) and np.all(~late|direct|delayed)
    assert np.all(~direct|(probe&valid)) and np.all(~delayed|(live&valid))
    first=np.broadcast_to(early,(DRAWS,n)).copy()
    strata={}
    for took in (False,True):
        pool=np.flatnonzero(valid&probe&~early&(prior==took))
        count=int((direct[pool]).sum())
        strata[str(took)]=dict(first_pool=len(pool),first_extra=count)
        if count:
            keys=rng.random((DRAWS,len(pool)))
            chosen=np.argpartition(keys,count-1,axis=1)[:,:count]
            first[np.arange(DRAWS)[:,None],pool[chosen]]=True
    assert np.all(first.sum(axis=1)==direct.sum())
    # Later public fields become available only at this step.
    fallback=~first&late
    offered=np.where(first,1,np.where(fallback,2,0))
    missing=np.zeros(DRAWS,int)
    for took in (False,True):
        pool=np.flatnonzero(valid&live&~early&~late&(prior==took))
        target=int(delayed[pool].sum())
        available=~first[:,pool]
        counts=available.sum(axis=1)
        missing+=np.maximum(0,target-counts)
        strata[str(took)].update(late_extra=target,available=describe(counts))
        if target:
            keys=rng.random((DRAWS,len(pool)))
            keys[~available]=np.inf
            pics=np.argpartition(keys,target-1,axis=1)[:,:target]
            draw,j=np.where(np.take_along_axis(available,pics,axis=1))
            offered[draw,pool[pics[draw,j]]]=2
    assert not ((offered==2)&~live).any()
    assert np.all((offered==2).sum(axis=1)==fallback.sum(axis=1)+int((delayed&~late).sum())-missing)
    return offered,dict(strata=strata,clipped=int((missing>0).sum()),shortfall=describe(missing),
                        early=int(direct.sum()),late=int(delayed.sum()),
                        own_fallback=int((late&~direct).sum()),random_fallback=describe(fallback.sum(axis=1)))


def experiment(panels, result, choose, arms):
    data={}
    with np.load(Path(__file__).with_name("strata.npz"), allow_pickle=False) as f:
        taken={tag:f[tag] for tag in ("cal","extension")}
        gaps=f["sensitive"]
    for mode in ("PANEL","ADAPTIVE"):
        rows={}
        active={}
        for tag in ("cal","extension"):
            d=choose(panels[tag],mode)
            active[tag]=np.flatnonzero(d["active"])
            rows[tag]=[dict(stops=dict(zip(arms,np.array([0,int(d["first"][i]),20])[d["offer"][i]],strict=True)),
                taken=taken[tag][i],entry=d["first"][i]-1,
                preview=dict(zip(arms,d["preview"][i],strict=True))) for i in active[tag]]
        levels=sorted({tuple(panels[tag]["score"][i]) for tag in rows for i in active[tag]})
        levels={k:i for i,k in enumerate(levels)}
        streams=np.random.SeedSequence(SEED).spawn(5)
        for tag in ("cal","extension"):
            d=choose(panels[tag],mode)
            rng=np.random.default_rng(streams[0 if tag=="cal" else 4])
            offers,design=allocation(rows[tag],rng)
            keys=np.array([levels[tuple(panels[tag]["score"][i])] for i in active[tag]])
            y=d["won"][active[tag]]
            ix=np.arange(len(y))
            assert (y[ix,offers]>=0).all()
            if tag=="cal":
                assert len(y)==511
                errors=np.where(y[ix,offers]<y[:,0],keys,len(levels))
                threshold=np.partition(errors,1,axis=1)[:,1]
                continue
            selected=np.where(keys<threshold[:,None],offers,0)
            score=y[ix,selected]
            won=score.sum(axis=1)+d["won"][~d["active"],0].sum()
            losses=(score<y[:,0]).sum(axis=1)
            target=result["modes"][mode]["policies"]["original/own/progress"]["wins"]
            success=(won>=target)&(200*losses<=len(y))
            data[mode]=dict(qualifying_draws=int(success.sum()),wins=describe(won),
                            clipped=design["clipped"],target=target)
    assert data["PANEL"]["qualifying_draws"]==101 and data["ADAPTIVE"]["qualifying_draws"]==0
    assert len(gaps)==583 and gaps.sum()==3
    outcomes=[]
    for mode,arm in (("ADAPTIVE","progress"),("PANEL","broad")):
        d=choose(panels["extension"],mode)
        idx=np.arange(len(gaps))
        y=d["won"][idx,d["offer"][:,arms.index(arm)]]
        assert y.sum()==result["modes"][mode]["policies"]["original/own/"+arm]["wins"]
        outcomes.append(y)
    fixed=int((outcomes[0]-outcomes[1])[~gaps].sum())
    data["transport_net_bounds"]=[fixed-3,fixed+3]
    assert data["transport_net_bounds"]==[66,72]
    return data
