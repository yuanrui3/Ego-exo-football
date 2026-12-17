"""Cross-check primary tallies directly in file order, independent of the grouped-label implementation."""
from collections import Counter
import json
from pathlib import Path
HERE=Path(__file__).resolve().parent

def player_x(e):
    pid=e["gameEvents"]["playerId"]
    return next(p["x"] for k in ("homePlayers","awayPlayers") for p in e[k] or [] if p["playerId"]==pid)

def check(split):
    z=json.loads((HERE/(split+".json")).read_bytes())
    root=HERE if split=="validation" else HERE.parent/"external_pff"
    counts=Counter()
    for mid in z["ids"]:
        data=json.loads((root/"private/raw"/f"{mid}.json").read_bytes())
        seq={str(e['possessionEventId']):i for i,e in enumerate(data) if e['possessionEvents']['possessionEventType']=='PA'}
        menus=json.loads((HERE/"private/menus"/f"{mid}.json").read_bytes())['data']['marker']['proposals']
        for r in menus:
            if not (r['open'] and r['simple']):
                continue
            i=seq[r['id']]
            e=data[i]
            p=e['possessionEvents']
            g=e["gameEvents"]
            who=r['played']
            side="homePlayers" if g["homeTeam"] else "awayPlayers"
            if who<0:
                assert p["targetPlayerId"] and p["passOutcomeType"]
                assert p["targetPlayerId"]!=p["passerPlayerId"]
                counts["other"]+=1
                counts["in_snapshot"]+=int(p['targetPlayerId'] in [a["playerId"] for a in e[side] or []])
                continue
            counts[who,'n']+=1
            if p['passOutcomeType']!='C':
                counts[who,'failed']+=1
                continue
            if p['targetPlayerId']!=p['receiverPlayerId']:
                counts[who,'redirected']+=1
                continue
            nex=data[i+1]
            ng=nex['gameEvents']
            assert (nex['sequence']==e['sequence'] and ng['teamId']==g['teamId']
                    and ng['playerId']==p['receiverPlayerId'] and 0<=nex['eventTime']-e['eventTime']<=5)
            counts[who,'received']+=1
            if nex['initialTouch']['initialPressureType']=='N':
                counts[who,'free']+=1
            sign=1 if e['stadiumMetadata']['teamAttackingDirection']=='R' else -1
            t=e['eventTime']
            if sign*(player_x(nex)-player_x(e))>=10:
                counts[who,'direct']+=1
            for u in data[i+1:]:
                h=u["gameEvents"]
                if (u["eventTime"]>t+5 or u["sequence"]!=e["sequence"] or h["teamId"]!=ng["teamId"]
                    or h["gameEventType"]!="OTB" or h["initialNonEvent"] or h["setpieceType"]!="O"
                    or h["period"]!=g["period"]):
                    break
                q=u["possessionEvents"]
                if q["nonEvent"] is True or not q["possessionEventType"]:
                    continue
                if sign*(player_x(u)-player_x(e))>=10:
                    counts[who,"progress"]+=1
                    break
                if q["possessionEventType"]=="SH":
                    break
    flow=z["flow"]["by_condition"]["main"]
    assert counts["other"]==flow["outside"]
    for a,arm in enumerate(["reference","proposed"]):
        assert counts[a,"n"]==flow[arm]
        for k in ("failed","redirected","received","free","direct","progress"):
            assert counts[a,k]==z["comparisons"]["main"][k][arm]["yes"],(split,a,k,counts[a,k])
    print(split,"verified",counts[0,'n']+counts[1,'n'],"attempts,",counts["other"],"other targets,",
          counts["in_snapshot"],"in event roster")

if __name__=="__main__":
    check("development")
    check("validation")
