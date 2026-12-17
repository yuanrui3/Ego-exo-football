"""Synthetic sequence and estimation tests. No need for licensed data."""
from copy import deepcopy
import unittest
import numpy as np
import outcomes as o
import estimate3 as s

def row(i,t,x,*,pid=None,typ="IT",team=1,seq=1,period=1,end=None,pr="N",outcome=None,
        target=None,recv=None,sign=1,visible=True):
    if pid is None:
        pid=i
    g=dict(period=period,gameEventType="OTB",homeTeam=team==1,playerId=pid,
           teamId=team,initialNonEvent=False,setpieceType="O")
    p=dict(possessionEventType=typ,passerPlayerId=pid,passOutcomeType=outcome,receiverPlayerId=recv,
           targetPlayerId=target,pressureType=pr,nonEvent=False)
    actor=dict(playerId=pid,x=x*sign,y=0.,visibility="VISIBLE" if visible else "ESTIMATED")
    return dict(gameEvents=g,possessionEvents=p,initialTouch=dict(initialPressureType=pr),
                homePlayers=[actor],awayPlayers=[actor],gameEventId=i,possessionEventId=i if typ=="PA" else None,
                sequence=seq,startTime=t,endTime=end if end is not None else t,eventTime=t,
                stadiumMetadata=dict(pitchLength=105,teamAttackingDirection="R" if sign==1 else "L"))

def base():
    return [row(1,0,0,typ="PA",outcome="C",target=2,recv=2,pr="P"),
            row(2,1,3,typ="PA",outcome="C",target=3,recv=3),
            row(3,2,11,end=6)]

def grade(rows):
    return o.score(*o.group_events(rows)["1"])

class Sequences(unittest.TestCase):
    def test_success(self):
        a=grade(base())
        for k in ("advance_keep","kept_or_shot","escape","escape_P","third","onward","received"):
            self.assertEqual(a[k],1,k)
        self.assertEqual(a["direct"],0)
    def test_direction(self):
        r=base()
        for e in r:
            e["stadiumMetadata"]["teamAttackingDirection"]="L"
            e["homePlayers"][0]["x"]*=-1
        self.assertEqual(grade(r),grade(base()))
    def test_failure_never_gets_credit(self):
        r=base()
        r[0]["possessionEvents"]["passOutcomeType"]="D"
        a=grade(r)
        self.assertEqual((a["failed"],a["progress"],a["retained"],a["escape"]),(1,0,0,0))
    def test_wrong_receiver(self):
        r=base()
        r[0]["possessionEvents"]["targetPlayerId"]=99
        a=grade(r)
        self.assertEqual((a["failed"],a["unresolved"],a["progress"],a["redirected"]),(0,1,0,1))
    def test_restart_or_half(self):
        for field,v in (("period",2),("setpieceType","K"),("initialNonEvent",True),("gameEventType","OUT")):
            r=base()
            r[1]["gameEvents"][field]=v
            self.assertEqual(grade(r)["received"],0)
            self.assertEqual(grade(r)["advance_keep"],0)
        r=base()
        r[1]["sequence"]=2
        self.assertEqual(grade(r)["received"],0)
    def test_deep_turnover(self):
        r=base()
        r[2]=row(3,3,-22,seq=2,team=2)
        a=grade(r)
        self.assertEqual((a["turnover"],a["deep_loss"],a["onward"],a["retained"]),(1,1,0,0))
    def test_shot_with_or_without_progress(self):
        for x in (9.99,10):
            r=base()
            r[2]=row(3,3,x,typ="SH")
            a=grade(r)
            self.assertEqual((a["shot"],a["kept_or_shot"],a["retained"],a["advance_keep"]),(1,1,0,int(x>=10)))
    def test_confirm_flight_only(self):
        for t in (5,5.01,8,8.01):
            r=base()
            r[2]=row(3,t,12,end=9)
            a=grade(r)
            self.assertEqual((a["onward"],a["progress"],a["retained"]),(int(t<=5),int(t<=5),int(t<=8)))
    def test_return_to_passer(self):
        r=base()
        r[2]=row(3,2,12,pid=1,end=6)
        r[1]['possessionEvents']['receiverPlayerId']=1
        a=grade(r)
        self.assertEqual((a["advance_keep"],a["third"],a["onward"]),(1,0,0))
    def test_multiple_rows_and_visibility(self):
        r=base()
        first=row(2,0.5,4)
        r[1]["startTime"]=.5
        r.insert(1,first)
        r[-1]['homePlayers'][0]['visibility']="ESTIMATED"
        a=grade(r)
        self.assertEqual((a["progress"],a["onward"],a["visible_progress"]),(1,1,0))
    def test_no_restart_after_shot(self):
        r=base()
        r[1]=row(2,1,8,typ="SH")
        a=grade(r)
        self.assertEqual((a["shot"],a["progress"],a["third"]),(1,0,0))
    def test_no_future_threshold_crossing(self):
        r=base()
        r[2]=row(3,2,9.9,end=6)
        later=row(3,6,39,typ="PA",outcome="C",target=4,recv=4)
        later["startTime"]=2
        a=grade(r+[later])
        self.assertEqual((a["retained"],a["progress"],a["threat"]),(1,0,0))

class Estimation(unittest.TestCase):
    def test_reference_regression_and_resampling(self):
        rng=np.random.default_rng(123)
        rows=[]
        ids=list(range(5))
        for mid in ids:
            for _ in range(24):
                x,y,z,w,h,u,v,t=rng.normal(size=8)
                rows.append(dict(mid=mid,played=int(rng.random()<.5),x=x,wide=y,near=z,density=w,ahead=h,
                    risk=[u/20],length=[v,t],progress=int(rng.random()<.5)))
        blocks=s.centered(rows,ids,["progress"])
        w=np.array([[1]*5,[2,1,1,0,1],[0,0,5,0,0]],dtype=float)
        beta=s.slopes(blocks,w)
        for i,count in enumerate(w):
            sample=[r for r in rows for _ in range(int(count[r["mid"]]))]
            x=[s.design(r)+[int(r["mid"]==m) for m in ids] for r in sample]
            y=[r["progress"] for r in sample]
            self.assertAlmostEqual(np.linalg.lstsq(x,y,rcond=None)[0][0],beta[i,0],places=9)
        self.assertTrue(np.all(s.draws(5).sum(1)==5))
    def test_no_overlap(self):
        self.assertTrue(np.isnan(s.slopes(np.zeros((3,9,10)),np.ones((1,3)))).all())
    def test_screen(self):
        v=dict(reference={"n":124},proposed={"n":50},games_both=12,adjusted=dict(pp=3,lo=0.1,hi=5))
        a={k:deepcopy(v) for k in ("advance_keep","failed","kept_or_shot")}
        self.assertTrue(s.decide(a,list(range(16)))["meets_screen"])
        a["advance_keep"]["adjusted"]["lo"]=0.
        self.assertFalse(s.decide(a,list(range(16)))["meets_screen"])
        self.assertFalse(s.decide(a,list(range(7)))["meets_screen"])

if __name__=="__main__":
    unittest.main()
