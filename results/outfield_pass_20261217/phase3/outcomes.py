"""Event-only labels. The caller has already committed the two possible choices."""
from collections import defaultdict

HORIZON=5.0
PRESSURE={'N','P','L','A'}

def actor(e,sign):
    g=e["gameEvents"]
    if not g.get("playerId"):
        return None
    it=e["homePlayers" if g["homeTeam"] else "awayPlayers"] or []
    positions=[(sign*p["x"],abs(p["y"]),p["visibility"]=="VISIBLE") for p in it
               if p["playerId"]==g["playerId"] and p.get("x") is not None and p.get("y") is not None]
    return positions[0] if len(positions)==1 else None

def group_events(source):
    grouped=defaultdict(list)
    for e in source:
        g=e["gameEvents"]
        if g["period"] in (1,2) and e["startTime"] is not None:
            grouped[g["period"],e["gameEventId"]].append(e)
    halves=defaultdict(list)
    ids={}
    for (half,_),rows in grouped.items():
        rows.sort(key=lambda e: e["eventTime"] if e["eventTime"] is not None else e["startTime"])
        halves[half].append(rows)
    for half,groups in halves.items():
        groups.sort(key=lambda a:a[0]["startTime"])
        for i,rows in enumerate(groups):
            for e in rows:
                if e["possessionEvents"]["possessionEventType"]=="PA":
                    k=str(e["possessionEventId"])
                    ids[k]=(e,groups,i) if k not in ids else None
    return ids

def live(e):
    g=e['gameEvents']
    return (g["gameEventType"]=="OTB" and g["playerId"] is not None
            and g["initialNonEvent"] is False and g["setpieceType"]=="O")

def valid(e):
    p=e["possessionEvents"]
    return p.get("nonEvent") is not True and p.get("possessionEventType") is not None

def shot(e):
    return valid(e) and e["possessionEvents"]["possessionEventType"]=="SH"

def confirmed(p,head):
    g=head["gameEvents"]
    return (p.get('passOutcomeType')=='C' and p.get("receiverPlayerId") is not None
            and p["receiverPlayerId"]==p.get("targetPlayerId")==g.get("playerId"))

def score(e,groups,i):
    # Attacking coordinates come from event snapshots for evaluation only.
    p=e["possessionEvents"]
    g=e["gameEvents"]
    time=e["eventTime"]
    cutoff=time+HORIZON
    team=g["teamId"]
    seq=e.get("sequence")
    stadium=e["stadiumMetadata"]
    sign={"L":-1,"R":1}[stadium["teamAttackingDirection"]]
    half=stadium.get("pitchLength",stadium.get("pitch_length"))/2
    start=actor(e,sign)
    if g["playerId"]!=p["passerPlayerId"]:
        raise ValueError("Ambiguous source passer")
    failed=p["passOutcomeType"]!="C"
    pressured=p["pressureType"] in ("P","L","A")
    out=dict(failed=int(failed),pressured=int(pressured),received=0,retained=0,kept_or_shot=0,
             progress=0,advance_keep=0,direct=0,onward=0,third=0,threat=0,shot=0,turnover=0,
             deep_loss=0,free=0,escape=0 if pressured else None,escape_P=0 if p["pressureType"]=="P" else None,
             no_position=0,unresolved=0,visible_progress=0,redirected=int(not failed and
             p.get("targetPlayerId")!=p.get("receiverPlayerId")))
    active=not failed and seq is not None and g.get("initialNonEvent") is not True
    seen=False
    receiving=None
    previous=None
    # A later group is allowed only to verify a same-sequence ball in flight at the horizon.
    for j in range(i+1,len(groups)):
        rows=groups[j]
        head=rows[0]
        h=head["gameEvents"]
        t=head["startTime"]
        if t < time-0.001:
            break
        same=live(head) and h["teamId"]==team and head.get("sequence")==seq and valid(head)
        if t>cutoff:
            if active and seen and same and t<=cutoff+3. and previous is not None:
                last=previous[-1]
                lp=last["possessionEvents"]
                if (last['eventTime'] is not None and last['eventTime']<=cutoff and
                    lp.get("passOutcomeType")=="C" and lp.get("receiverPlayerId")==h["playerId"]):
                    out['retained']=1
            break
        if not same:
            if live(head) and h["teamId"]!=team and valid(head):
                pos=actor(head,sign)
                out['turnover']=1
                out['deep_loss']=int(pos is not None and pos[0]<=-half/3)
            break
        if not active:
            break
        if not seen:
            if not confirmed(p,head):
                break
            seen=True
            out["received"]=1
            receiving=actor(head,sign)
            pr=(head.get("initialTouch") or {}).get("initialPressureType")
            out["free"]=int(pr=="N") if pr in PRESSURE else None
            if pressured:
                out["escape"]=out["free"]
            if p["pressureType"]=="P":
                out["escape_P"]=out["free"]
        is_receiver=j==i+1
        # At most one touch in each group counts as the initial reception.
        for k,row in enumerate(rows):
            rt=row.get("eventTime")
            if rt is None or rt>cutoff or rt<time or not valid(row) or row.get("sequence")!=seq:
                continue
            if shot(row):
                out["shot"]=1
                out["threat"]=1
            pos=actor(row,sign)
            if start is None or pos is None:
                out["no_position"]=1
                continue
            gain=pos[0]-start[0]
            in_box=lambda x:x[0]>=half-16.5 and x[1]<=20.16
            if in_box(pos) and not in_box(start):
                out["threat"]=1
            if gain>=10:
                out["progress"]=1
                if start[2] and pos[2]:
                    out["visible_progress"]=1
                if is_receiver and k==0:
                    out["direct"]=1
                if not is_receiver and h["playerId"] not in (g["playerId"],p["receiverPlayerId"]):
                    out["third"]=1
                    if j==i+2 and k==0 and receiving and pos[0]-receiving[0]>=5:
                        prev=groups[j-1][-1]
                        lp=prev['possessionEvents']
                        if (valid(prev) and prev.get("sequence")==seq and lp.get("possessionEventType")=="PA"
                            and lp.get('passOutcomeType')=="C" and lp.get("receiverPlayerId")==h["playerId"]):
                            out["onward"]=1
        if out["shot"]:
            break
        if any(row.get('sequence')!=seq and row.get('eventTime') is not None
               and row['eventTime']<=cutoff for row in rows):
            break
        if head["endTime"] is not None and head["endTime"]>=cutoff:
            out["retained"]=1
            break
        previous=rows
    out["unresolved"]=int(not failed and not out["received"])
    out["kept_or_shot"]=int(out["retained"] or out["shot"])
    out["advance_keep"]=out["progress"]*out["kept_or_shot"]
    return out
