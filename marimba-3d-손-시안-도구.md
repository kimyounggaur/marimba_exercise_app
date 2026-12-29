# 마림바 — 3D 손 시안의 도구

2026-12-29. `claude/marimba-3d-손-연주법-구상.md`의 시안에서 새로 쓴 도구를 그대로 적어 둔 기록입니다(작업 공간 `/home/claude/mb/py`는 오래 보관되지 않습니다). 쓰는 순서와 값은 `claude/marimba-3d-손-시안-치수와-자세값.md`에 있습니다. `handfk.py`, `hand_data.py`, `preview.py`는 콘트라베이스 3D 화면(`0245b9bd-41be-4bbe-9d56-6248966c5ffc`)의 `make/py/`에 있는 것을 그대로 씁니다(`hand_data.py`의 `RAW` 경로만 고침). 파일 안의 `/home/claude/mb/out/` 경로는 쓰는 곳에 맞게 고칩니다.

## solve_mb.py — 손 풀이의 바탕(공용 손 v1). 콘트라베이스 `make/py/solve_cb.py`에서 손에 관한 부분만 옮긴 것

```python
"""마림바 말렛을 잡는 손 자세 풀기의 바탕(공용 손 v1). 콘트라베이스 solve_cb.py 에서 손에 관한 부분만 그대로 옮겼다(악기와 닿는 조건은 grip_mb.py).
변수 = 관절 각 25(편 손에서 돌아간 양, 도) + 손목 방향 3(회전 벡터) + 손목 자리 3(100mm 단위). 왼손은 x 를 뒤집어 쓴다."""
import json,sys,time,os,numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Ro
from handfk import *
from hand_data import HS
SK=H['skin']; NL=H['nail']; OWN=SK['W'].argmax(1); ONE=np.ones(3); u_=lambda *v:np.array(v,float)/np.linalg.norm(v)
BASE={n:Ro.from_matrix(LOCAL[i][:3,:3]).as_euler('XYZ',degrees=True) for i,n in enumerate(NAMES)}; DOF=[]
def dof(j,a,lo,hi,w,base=True): b=BASE[j][a] if base else 0.; DOF.append((j,a,lo-b,hi-b,w))
SPREAD=float(os.environ.get('SPREAD','0'))          # 벌림 한계를 넓힐 때 더하는 각
for f in FOUR: dof(J(f,1),0,-18,84,.014); dof(J(f,1),2,-(20 if f=='pinky' else 15)-SPREAD,(20 if f=='pinky' else 15)+SPREAD,.045,False); dof(J(f,2),0,3,100,.014); dof(J(f,3),0,-4,64,.020)
for a,lo,hi in ((0,-14,42),(1,-30,30),(2,-16,38)): dof(J('thumb',0),a,lo,hi,.03,False)
dof(J('thumb',1),0,-10,60,.02); dof(J('thumb',2),0,-24,70,.02); dof(J('ring',0),0,-3,8,.12,False); dof(J('pinky',0),0,-4,14,.08,False); dof('wrist',0,-50,55,.02,False); dof('wrist',2,-22,28,.035,False)
ND=len(DOF); NX=ND+6; IX={(j,a):i for i,(j,a,*_) in enumerate(DOF)}; DJ=np.array([ID[d[0]] for d in DOF]); DA=np.array([d[1] for d in DOF]); LO=np.array([d[2] for d in DOF]+[-12]*3+[-9]*3,float); HI=np.array([d[3] for d in DOF]+[12]*3+[9]*3,float); WQ=np.array([d[4] for d in DOF]); XS=np.array([8.]*ND+[.25]*3+[.12]*3); STEP=np.array([.02]*ND+[4e-4]*3+[2e-4]*3)
def fk(X):
    X=np.atleast_2d(X); m=len(X); E=np.zeros((m,26,3)); E[:,DJ,DA]=X[:,:ND]; R=rot_xyz(E); L=np.broadcast_to(LOCAL,(m,26,4,4)).copy(); L[:,:,:3,:3]=L[:,:,:3,:3]@R; return chain(L,Ro.from_rotvec(X[:,ND:ND+3]).as_matrix(),X[:,ND+3:NX]*100),drive(logm(R))
ALLP={}
def verts(x,side='R',part='skin'):
    if part not in ALLP: ALLP[part]=Part(part)
    M,w=fk(np.asarray(x)[:NX]); return ALLP[part](M,w)[0]*(MIR if side=='L' else ONE)
_k=np.unique(np.round(SK['P'],3),axis=0,return_inverse=True)[1].ravel(); _n=np.cross(SK['P'][SK['F'][:,1]]-SK['P'][SK['F'][:,0]],SK['P'][SK['F'][:,2]]-SK['P'][SK['F'][:,0]]); _s=np.zeros((_k.max()+1,3)); [np.add.at(_s,_k[SK['F'][:,c]],_n) for c in range(3)]; VN=_s[_k]/np.maximum(np.linalg.norm(_s[_k],axis=1,keepdims=True),1e-12)
def local(j): i=ID[j]; return (SK['P']-REST[i][:3,3])@REST[i][:3,:3],VN@REST[i][:3,:3]
TIPL={f:np.linalg.norm(LOCAL[ID[TIPJ(f)]][:3,3]) for f in ('thumb',*FOUR)}; END=lambda f:J(f,2 if f=='thumb' else 3)
def region(j,y,th,own,n=80,seed=1,out=.25):
    """뼈 j 의 좌표에서 길이 y 구간, 둘레 각 th(도. 90 = 손바닥 쪽, 0 = 엄지 쪽, 180 = 새끼 쪽) 안의 살"""
    q,nn=local(j); a=np.degrees(np.arctan2(nn[:,2],nn[:,0])); m=np.isin(OWN,[ID[k] for k in own])&(q[:,1]>y[0])&(q[:,1]<y[1])&(a>th[0])&(a<th[1])&(np.hypot(nn[:,0],nn[:,2])>out); i=np.where(m)[0]; return i if len(i)<=n else np.random.default_rng(seed).choice(i,n,replace=False)
PADN=np.array([0,np.sin(np.radians(12)),np.cos(np.radians(12))])
KEEP=np.where((OWN!=FI)&(local('wrist')[0][:,1]>-45*HS))[0]; SAMP=np.random.default_rng(5).choice(KEEP,2800,replace=False); SO=OWN[SAMP]; SP=Part('skin',SAMP); own=lambda *n:np.isin(SO,[ID[k] for k in n]); BONES=lambda f,*k:[J(f,i) for i in k]
_o=NL['W'].argmax(1); _i=np.concatenate([np.random.default_rng(7).choice(np.where(_o==ID[END(f)])[0],50,replace=False) for f in ('thumb',*FOUR)]); NS=Part('nail',_i)
RAD={k:v*HS for k,v in {('index',1):8.8,('index',2):8.0,('index',3):7.0,('middle',1):8.9,('middle',2):8.2,('middle',3):7.2,('ring',1):8.5,('ring',2):7.8,('ring',3):6.9,('pinky',1):7.6,('pinky',2):6.9,('pinky',3):6.2,('thumb',1):9.8,('thumb',2):8.8}.items()}
PAIRS=[((a,i),(b,k)) for a,b in (('index','middle'),('middle','ring'),('ring','pinky')) for i in (1,2,3) for k in (1,2,3) if not (i==1 and k==1)]+[(('thumb',i),(f,k)) for i in (1,2) for f in ('index','middle') for k in (2,3)]
FCH={f:[ID[J(f,k)] for k in ((1,2) if f=='thumb' else (1,2,3))]+[ID[TIPJ(f)]] for f in ('thumb',*FOUR)}; PA=np.array([[FCH[a][i-1],FCH[a][i],FCH[b][k-1],FCH[b][k]] for (a,i),(b,k) in PAIRS]); PR=np.array([RAD[a]+RAD[b] for a,b in PAIRS]); TT=np.linspace(0,1,6)
def pair_gap(M):
    Q=M[:,:,:3,3]; A0,A1,B0,B1=[Q[:,PA[:,k]] for k in range(4)]; A=A0[:,:,None]+TT[:,None]*(A1-A0)[:,:,None]; B=B0[:,:,None]+TT[:,None]*(B1-B0)[:,:,None]; return np.sqrt(((A[:,:,:,None]-B[:,:,None])**2).sum(-1)).min((2,3))-PR
def ease(mcp=26,pip=36,dip=17,thumb=(12,8,0,8,6),wrist=-10):
    q=np.zeros(ND)
    for f in FOUR:
        for k,a in ((1,mcp),(2,pip),(3,dip)): q[IX[J(f,k),0]]=a-BASE[J(f,k)][0]
    for a in range(3): q[IX[J('thumb',0),a]]=thumb[a]
    q[IX[J('thumb',1),0]]=thumb[3]-BASE[J('thumb',1)][0]; q[IX[J('thumb',2),0]]=thumb[4]-BASE[J('thumb',2)][0]; q[IX['wrist',0]]=wrist; return q
def angles(x): return {f'{j.replace("-finger-phalanx","").replace("phalanx-","").replace("-finger-metacarpal","-mc")}.{"xyz"[a]}':round(float(v+(BASE[j][a] if a==0 and j not in ('wrist',J('thumb',0),J('ring',0),J('pinky',0)) else 0))) for v,(j,a,*_) in zip(x[:ND],DOF)}
ALLS,ALLN=Part('skin'),Part('nail')
if __name__=='__main__':
    np.set_printoptions(precision=1,suppress=True,linewidth=200)
    print('자유도',ND,'변수',NX); W=REST[WI]; inv=np.linalg.inv(W)
    print('편 손의 관절 자리(손목 뼈 좌표, mm: x 엄지 쪽, y 손끝 쪽, z 손바닥 쪽)')
    for i,n in enumerate(NAMES): p=(inv@REST[i])[:3,3]; print(f'  {n:38s}',p.round(1), ' 뼈의 y축',(inv@REST[i])[:3,1].round(2))
    q,nn=local('wrist'); hand=OWN!=FI; print('손(아래팔 빼고) 범위',q[hand].min(0).round(1),q[hand].max(0).round(1)); print('아래팔 범위',q[~hand].min(0).round(1),q[~hand].max(0).round(1))
    print('기본 각',{k:v.round(1).tolist() for k,v in BASE.items() if np.abs(v).max()>1})
```

## mallet.py — 말렛의 치수와 거리 함수

```python
"""마림바 말렛의 치수와 거리 함수(시안). 잡는 좌표(mm): x = 연주자 오른쪽(높은 음 쪽), y = 앞(머리 쪽), z = 위.
말렛 하나는 머리 가운데 H 와 꼬리 쪽 방향(방위각 az, 올림각 el)으로 놓는다. s = 꼬리 끝에서 자루를 따라 잰 거리.
치수는 판매처 제원에서 고른 시안 값이다: 전체 420mm(16.5인치), 자작나무 자루 지름 7.9mm(5/16인치), 실 감은 머리 지름 36mm."""
import numpy as np
MAL=dict(L=420.,r=3.97,hr=18.,hh=20.)                  # 전체 길이, 자루 반지름, 머리 반지름, 머리 반길이
LS=MAL['L']-MAL['hh']                                  # 꼬리 끝에서 머리 가운데까지
SHAFT_END=LS-MAL['hh']+2.                              # 자루가 머리 속으로 들어가는 곳
def axis(Hc,az,el):
    """머리 가운데 Hc, 각(라디안) -> 꼬리 끝 B, 꼬리에서 머리 쪽 방향 a.  az 0 = 꼬리가 연주자 쪽(-y), + 이면 꼬리가 +x 로. el + 이면 꼬리가 머리보다 높다"""
    az,el=np.asarray(az,float),np.asarray(el,float); u=np.stack([np.sin(az)*np.cos(el),-np.cos(az)*np.cos(el),np.sin(el)],-1); return np.asarray(Hc,float)+LS*u,-u
def capsule(P,B,a,s0,s1,r):
    """점 P(...,n,3)에서 선분 B+s a (s0<=s<=s1) 까지의 거리 - r.  B,a: (...,3)"""
    v=P-B[...,None,:]; t=np.clip((v*a[...,None,:]).sum(-1),s0,s1); return np.linalg.norm(v-t[...,None]*a[...,None,:],axis=-1)-r
def each(P,Bs,As):
    """P (m,n,3), 말렛 K 자루의 Bs, As (m,K,3) -> 거리 (m,n,2K): 자루0, 머리0, 자루1, 머리1 ..."""
    K=Bs.shape[1]; D=np.empty(P.shape[:2]+(2*K,))
    for k in range(K): D[...,2*k]=capsule(P,Bs[:,k],As[:,k],0.,SHAFT_END,MAL['r']); D[...,2*k+1]=capsule(P,Bs[:,k],As[:,k],LS-(MAL['hh']-MAL['hr']),LS+(MAL['hh']-MAL['hr']),MAL['hr'])
    return D
def mesh(B,a,seg=28):
    """그려 볼 때 쓰는 말렛 한 자루: [(점, 세모, 이름)] 자루와 머리"""
    a=np.asarray(a,float)/np.linalg.norm(a); t=np.cross(a,[0,0,1.]); t=t/np.linalg.norm(t) if np.linalg.norm(t)>1e-6 else np.array([1.,0,0]); b=np.cross(a,t); th=np.linspace(0,2*np.pi,seg,endpoint=False); ring=np.cos(th)[:,None]*t+np.sin(th)[:,None]*b
    def tube(ss,rr):
        V=np.vstack([B+s*a+r*ring for s,r in zip(ss,rr)]); F=[]
        for i in range(len(ss)-1):
            for j in range(seg): p,q=i*seg+j,i*seg+(j+1)%seg; F+=[[p,q,p+seg],[q,q+seg,p+seg]]
        n=len(V); V=np.vstack([V,B+ss[0]*a,B+ss[-1]*a]); F+=[[n,(j+1)%seg,j] for j in range(seg)]+[[n+1,(len(ss)-1)*seg+j,(len(ss)-1)*seg+(j+1)%seg] for j in range(seg)]; return V,np.array(F)
    r=MAL['r']; sh=tube([0.,.6,SHAFT_END],[r*.8,r,r]); u=np.linspace(-1,1,17); hh,hr=MAL['hh'],MAL['hr']; hs=LS+hh*u; hrad=hr*np.sqrt(np.maximum(1-np.abs(u)**2.6,0.)); hrad[0]=hrad[-1]=.6; hd=tube(hs,hrad); return [(sh[0],sh[1],'shaft'),(hd[0],hd[1],'yarn')]
```

## grip_mb.py — 말렛 잡은 손 풀이(닿는 살, 조건, 풀기, 재기)

```python
"""말렛을 잡은 손(시안). 잡는 좌표(mallet.py): x 오른쪽, y 앞(머리 쪽), z 위. 머리는 건반에 닿은 자리에 두고, 손이 거기에 맞춰 온다.
변수 = 손 31(관절 25 + 손목 방향 3 + 손목 자리 3) + 말렛마다 각 2(방위각, 올림각. 10도 단위).  오른손으로 풀고 왼손은 좌우로 뒤집어 쓴다.
잡는 법: two(2말렛), stevens, burton, trad(4말렛). 근거는 PAS 'Playing with Four Mallets: How to Hold Them', Jenks(야마하) - 문서 claude/marimba-3d-손-연주법-구상.md"""
import sys,time,os
from solve_mb import *
import mallet as ML
from mallet import MAL,LS
R_=MAL['r']; UP=np.array([0,0,1.]); RT=np.array([1.,0,0]); FW=np.array([0,1.,0])
# ── 닿는 살 ──
_W=(SK['P']-REST[WI][:3,3])@REST[WI][:3,:3]; _N=VN@REST[WI][:3,:3]; HANDV=OWN!=FI
def pick(i,n,seed=1): i=np.asarray(i); return i if len(i)<=n else np.random.default_rng(seed).choice(i,n,replace=False)
def region2(j,y,c,half,own_,n=110,seed=1,out=.25):
    """뼈 j 좌표에서 길이 y 구간, 둘레 각이 c 에서 half 도 안인 살(0 = 엄지 쪽, 90 = 손바닥 쪽, 180 = 새끼 쪽, -90 = 손등)"""
    q,nn=local(j); a=np.degrees(np.arctan2(nn[:,2],nn[:,0])); da=np.abs((a-c+180)%360-180); m=np.isin(OWN,[ID[k] for k in own_])&(q[:,1]>y[0])&(q[:,1]<y[1])&(da<half)&(np.hypot(nn[:,0],nn[:,2])>out); return pick(np.where(m)[0],n,seed)
def palm(c,rad,nrm=(0,0,1.),cmin=.4,n=140,seed=2):
    """손목 뼈 좌표의 점 c 둘레 rad 안에서 nrm 쪽을 보는 살"""
    nrm=u_(*nrm); m=HANDV&(np.linalg.norm(_W-np.asarray(c,float),axis=1)<rad)&(_N@nrm>cmin); return pick(np.where(m)[0],n,seed)
L1={f:np.linalg.norm(LOCAL[ID[J(f,2)]][:3,3]) for f in FOUR}; L2={f:np.linalg.norm(LOCAL[ID[J(f,3)]][:3,3]) for f in FOUR}   # 첫마디, 가운데 마디 길이
TIPP={f:Part('skin',region2(END(f),(.42*TIPL[f],1.14*TIPL[f]),90,55,[END(f)],120)) for f in ('thumb',*FOUR)}                              # 손끝 지문면
MIDP={f:Part('skin',np.unique(np.r_[region2(J(f,2),(.15*L2[f],1.15*L2[f]),90,55,[J(f,2),J(f,3)],130),region2(END(f),(-2.,.45*TIPL[f]),90,55,[J(f,2),J(f,3)],60)])) for f in FOUR}   # 가운데 마디 안쪽 살
PROX={f:Part('skin',region2(J(f,1),(.25*L1[f],1.0*L1[f]),90,55,[J(f,1)],130)) for f in FOUR}                                                # 첫마디 안쪽 살
SIDE={(f,k,s):Part('skin',region2(J(f,k),(.2*(L1 if k==1 else L2)[f],1.0*(L1 if k==1 else L2)[f]),0 if s=='rad' else 180,50,[J(f,k)],110)) for f in FOUR for k in (1,2) for s in ('rad','uln')}   # 손가락 옆면(rad 엄지 쪽, uln 새끼 쪽)
IDX_DIP=Part('skin',np.unique(np.r_[region2(J('index',3),(-9.,8.),20,60,[J('index',2),J('index',3)],120),region2(J('index',2),(.55*L2['index'],1.2*L2['index']),20,60,[J('index',2),J('index',3)],60)]))   # 검지 끝마디 주름의 엄지 쪽 옆면(스티븐스의 받침)
THUMB_IN=Part('skin',region2(J('thumb',2),(.05*TIPL['thumb'],1.05*TIPL['thumb']),140,45,[J('thumb',2)],120))                               # 엄지 끝마디의 검지 쪽 면
THUMB_ALL=Part('skin',region2(J('thumb',2),(.15*TIPL['thumb'],1.0*TIPL['thumb']),90,140,[J('thumb',2)],160)); IDX_ALL=Part('skin',np.unique(np.r_[region2(J('index',2),(.45*L2['index'],1.15*L2['index']),90,150,[J('index',2),J('index',3)],110),region2(J('index',3),(-3.,.6*TIPL['index']),90,150,[J('index',2),J('index',3)],90)]))   # 엄지 끝마디 둘레, 검지 끝마디 관절 둘레(트래디셔널의 C자)
FLEX={f:Part('skin',np.unique(np.r_[MIDP[f].idx,TIPP[f].idx])) for f in FOUR}                                                               # 가운데 마디 안쪽부터 손끝 지문면까지
THENAR=Part('skin',palm((38,42,30),20)); PALMC=Part('skin',palm((6,48,22),18)); HYPO=Part('skin',palm((-34,30,28),19)); DPALM=Part('skin',palm((-24,68,28),17)); HEEL=Part('skin',palm((-6,18,26),18)); PALMS=Part('skin',np.unique(np.r_[palm((-6,18,26),18),palm((-34,30,28),19),palm((6,48,22),18),palm((-18,45,27),18)]))
_wn=u_(.74,.64,-.18); WEBP=Part('skin',pick(np.where((np.linalg.norm(_W-np.array([42.,60.,12.]),axis=1)<12)&(_N@_wn>.45))[0],140,3))            # 엄지와 검지 사이의 물갈퀴
# 손가락 뼈 선분(자루가 손가락 속을 지나가지 않게 막는 데 쓴다): (시작 뼈, 끝 뼈, 반지름)
SEG=[(ID[J(f,k)],ID[J(f,k+1)] if k<3 else ID[TIPJ(f)],RAD[f,k]) for f in FOUR for k in (1,2,3)]+[(ID[J('thumb',1)],ID[J('thumb',2)],RAD['thumb',1]),(ID[J('thumb',2)],ID[TIPJ('thumb')],RAD['thumb',2]),(ID[J('thumb',0)],ID[J('thumb',1)],11.5)]
SEGA=np.array([a for a,b,r in SEG]); SEGB=np.array([b for a,b,r in SEG]); SEGR=np.array([r for a,b,r in SEG]); SEGT=np.linspace(0,1,7)
def bone_rod(M,B,A,k):
    """뼈 선분마다 k번 자루 축까지의 거리 - (손가락 반지름 + 자루 반지름)"""
    Q=M[:,:,:3,3]; P=Q[:,SEGA][:,:,None]+SEGT[:,None]*(Q[:,SEGB]-Q[:,SEGA])[:,:,None]; m,ns,nt,_=P.shape; D=ML.capsule(P.reshape(m,ns*nt,3),B[:,k],A[:,k],0.,ML.SHAFT_END,0.).reshape(m,ns,nt).min(2); return D-(SEGR+R_)
# ── 변수 ──
A10=np.radians(10.)
def bounds(K): return np.r_[LO,[-7.,-3.]*K],np.r_[HI,[7.,5.]*K],np.r_[XS,[.5]*2*K],np.r_[STEP,[2e-3]*2*K]
class Grip:
    """heads: 머리 가운데들 (K,3).  con: 닿는 조건, dirs: 뼈의 축 방향, 그 밖의 조건은 아래 res 참고"""
    def __init__(s,heads,q0,name=''):
        s.name=name; s.heads=np.asarray(heads,float).reshape(-1,3); s.K=len(s.heads); s.NV=NX+2*s.K; s.LOB,s.HIB,s.XSB,s.STB=bounds(s.K); s.q0=np.asarray(q0,float).copy(); s.wq=WQ.copy(); s.kp=1.
        s.con=[]; s.dirs=[]; s.near=[]; s.cross=None; s.lim=np.full((len(SAMP),2*s.K),.25); s.angw=np.zeros(2*s.K); s.ang0=np.zeros(2*s.K); s.prior=None; s.wprior=None; s.wristw=(.030,.045); s.sink=1.6
    def hit(s,name,part,k,sat=None,sd=10.,n=None,wn=.5,gap=-.5,w=1.,head=False): s.con.append(dict(name=name,P=part,k=k,s=sat,sd=sd,n=None if n is None else np.asarray(n,float),wn=wn,gap=gap,w=w,part=2*k+(1 if head else 0)))
    def soft(s,mask,k,v,head=False): s.lim[mask,2*k+(1 if head else 0)]=v
    def aim(s,bone,ax,v,w,comp=(0,1,2)): s.dirs.append((ID[bone] if isinstance(bone,str) else bone,ax,v,w,list(comp)))   # v: 벡터 또는 ('shaft',k,부호). comp: 견줄 성분(예: (2,) 는 높이만)
    def axes(s,X): ang=X[:,NX:].reshape(len(X),s.K,2)*A10; return ML.axis(s.heads[None],ang[...,0],ang[...,1])
    def touch(s,X=None,M=None,w=None,BA=None):
        B,A=BA; out={}
        for c in s.con:
            V=c['P'](M,w); k=c['k']; D=(ML.capsule(V,B[:,k],A[:,k],0.,ML.SHAFT_END,R_) if c['part']%2==0 else ML.capsule(V,B[:,k],A[:,k],LS-2,LS+2,MAL['hr'])); e=np.exp(-(D-D.min(1,keepdims=True))/.35); e/=e.sum(1,keepdims=True); q=np.einsum('mn,mni->mi',e,V); out[c['name']]=(q,(e*D).sum(1),D.min(1))
        return out
    def res(s,X,tags=None):
        X=np.atleast_2d(X); m=len(X); M,w=fk(X[:,:NX]); B,A=s.axes(X); R=[]
        def add(r,name=''): r=np.asarray(r,float).reshape(m,-1); R.append(r); tags is not None and tags.append((name,r.shape[1]))
        K=s.touch(X,M,w,(B,A))
        for c in s.con:
            q,d,_=K[c['name']]; k=c['k']; r=d-c['gap']; add(2.2*c['w']*np.sign(r)*np.minimum(np.abs(r),5+.25*np.abs(r)),c['name']+' 닿기'); v=q-B[:,k]; sq=(v*A[:,k]).sum(1)
            if c['s'] is not None: add(.8*c['w']*(sq-c['s'])/c['sd'],c['name']+' 자리')
            if c['n'] is not None: rho=v-sq[:,None]*A[:,k]; rho/=np.maximum(np.linalg.norm(rho,axis=1,keepdims=True),1e-6); nt=c['n'][None]-(A[:,k]@c['n'])[:,None]*A[:,k]; nt/=np.linalg.norm(nt,axis=1,keepdims=True); add(c['wn']*c['w']*(rho-nt),c['name']+' 둘레')
        for P_,k,g,wt in s.near: V=P_(M,w); D=ML.capsule(V,B[:,k],A[:,k],0.,ML.SHAFT_END,R_); add(wt*np.maximum(D.min(1)-g,0),'가까이')
        for j,ax,v,wt,cp in s.dirs:
            t=(A[:,v[1]]*v[2] if isinstance(v,tuple) and v[0]=='shaft' else np.broadcast_to(np.asarray(v,float),(m,3))); add(wt*(M[:,j,:3,ax]-t)[:,cp],'방향')
        V=SP(M,w); D=ML.each(V,B,A); add(np.minimum((D-s.lim).min(2),0)*.7*s.kp,'겹침'); Dn=ML.each(NS(M,w),B,A).min(2); add(np.minimum(Dn-.15,0)*1.2*s.kp,'손톱')
        for k in range(s.K): add(1.1*np.minimum(bone_rod(M,B,A,k)+s.sink,0)*min(s.kp,1.5),'자루가 손가락 속')
        g=pair_gap(M); add(1.4*np.minimum(g-.3,0),'손가락끼리'); q=X[:,:ND]; add(s.wq*(q-s.q0),'편한 손')
        for f in FOUR: a,b=IX[J(f,2),0],IX[J(f,3),0]; Aa=q[:,a]+BASE[J(f,2)][0]; Bb=q[:,b]+BASE[J(f,3)][0]; add(.05*(Bb-.55*Aa),'마디'); add(.22*np.maximum(0,Bb-.75*Aa-8),'마디')
        wx,wz=q[:,IX['wrist',0]],q[:,IX['wrist',2]]; add(np.c_[wx*s.wristw[0],wz*s.wristw[1]],'손목')
        add(s.angw*(X[:,NX:]-s.ang0),'말렛 각')
        if s.cross is not None:
            # 교차 그립: 두 자루가 맞닿는 곳. 위에서 볼 때 만나는 점에서 높이 차가 자루 지름이 되게(top 번 말렛이 위)
            top,wt=s.cross; a0,a1=A[:,0],A[:,1]; b0,b1=B[:,0],B[:,1]; den=a0[:,0]*a1[:,1]-a0[:,1]*a1[:,0]; den=np.where(np.abs(den)<1e-6,1e-6,den); db=b1-b0; t0=(db[:,0]*a1[:,1]-db[:,1]*a1[:,0])/den; t1=(db[:,0]*a0[:,1]-db[:,1]*a0[:,0])/den; z0=b0[:,2]+t0*a0[:,2]; z1=b1[:,2]+t1*a1[:,2]; dz=(z0-z1)*(1 if top==0 else -1); add(wt*(dz-2*R_-.2),'교차')
        if s.prior is not None: add(s.wprior*(X-s.prior),'이웃')
        return np.concatenate(R,1)
    def jac(s,x,free): X=np.vstack([x,x+np.diag(s.STB)[free]]); r=s.res(X); return ((r[1:]-r[0])/s.STB[free][:,None]).T
    def solve(s,x0,n=60,free=None,tol=1e-6):
        free=np.arange(s.NV) if free is None else np.asarray(free); x=np.clip(x0,s.LOB+1e-6,s.HIB-1e-6)
        def full(z): y=x.copy(); y[free]=z; return y
        o=least_squares(lambda z:s.res(full(z))[0],x[free],jac=lambda z:s.jac(full(z),free),bounds=(s.LOB[free],s.HIB[free]),x_scale=s.XSB[free],max_nfev=n,ftol=tol,xtol=1e-7); return full(o.x),float(o.cost)
    def run(s,x0,sched=((.05,25),(.3,25),(1.,40),(2.5,60)),free=None):
        for kp,n in sched: s.kp=kp; x0,c=s.solve(x0,n,free)
        return x0,c
    def cost(s,x):
        t=[]; r=s.res(x,t)[0]; out={}; i=0
        for n,k in t: out[n]=out.get(n,0)+float((r[i:i+k]**2).sum())/2; i+=k
        return {n:round(v,2) for n,v in sorted(out.items(),key=lambda a:-a[1]) if v>.05}
    def report(s,x):
        X=np.atleast_2d(x); M,w=fk(X[:,:NX]); B,A=s.axes(X); K=s.touch(X,M,w,(B,A)); V=ALLS(M,w); D=ML.each(V[:,HANDV],B,A)[0]; i=D.min(1).argmin(); g=pair_gap(M)[0]; a=angles(x[:NX]); N=ALLN(M,w); Dn=ML.each(N,B,A).min()
        fore=-M[0,FI,:3,1]; ang=(x[NX:]*10).round(1).tolist(); br=min(float(bone_rod(M,B,A,k).min()) for k in range(s.K))
        return dict(닿은곳={n:(round(float(((q[0]-B[0,c['k']])*A[0,c['k']]).sum()),1),round(float(d[0]),2),round(float(dm[0]),2)) for c in s.con for n,(q,d,dm) in [(c['name'],K[c['name']])]},파고듦=(round(float(-D.min(1)[i]),2),NAMES[OWN[HANDV][i]],['자루0','머리0','자루1','머리1'][int(D[i].argmin())]),손톱=round(float(Dn),2),뼈와_자루=round(br,2),사이=(round(float(g.min()),1),PAIRS[g.argmin()]),
                    MCP=[a[f+'-proximal.x'] for f in FOUR],벌림=[a[f+'-proximal.z'] for f in FOUR],PIP=[a[f+'-intermediate.x'] for f in FOUR],DIP=[a[f+'-distal.x'] for f in FOUR],엄지=[a['thumb-metacarpal.x'],a['thumb-metacarpal.y'],a['thumb-metacarpal.z'],a['thumb-proximal.x'],a['thumb-distal.x']],손목각=(a['wrist.x'],a['wrist.z']),
                    손목자리=M[0,WI,:3,3].round().tolist(),손바닥이_보는_쪽=M[0,WI,:3,2].round(2).tolist(),손가락_쪽=M[0,WI,:3,1].round(2).tolist(),팔꿈치_쪽=fore.round(2).tolist(),말렛각=ang,꼬리=B[0].round().tolist())
def start(Y,Z,at,curl=(30,45,25),q0=None,K=1,ang=()):
    """손가락 방향 Y, 손바닥이 보는 방향 Z, 손목 자리 at(잡는 좌표 mm)"""
    Y=u_(*Y); Z=np.array(Z,float); Z-=(Z@Y)*Y; Z/=np.linalg.norm(Z); x=np.zeros(NX+2*K)
    if q0 is not None: x[:ND]=q0
    else:
        for f in FOUR:
            for k in (1,2,3): x[IX[J(f,k),0]]=curl[k-1]-BASE[J(f,k)][0]
        x[IX[J('thumb',0),0]]=14; x[IX[J('thumb',0),1]]=10
    x[ND:ND+3]=Ro.from_matrix(np.stack([np.cross(Y,Z),Y,Z],1)).as_rotvec(); x[ND+3:NX]=np.asarray(at,float)/100; x[NX:]=np.asarray(ang,float)/10 if len(ang) else 0.; return x
def setq(q,f,mcp=None,pip=None,dip=None,spread=None):
    for k,a in ((1,mcp),(2,pip),(3,dip)):
        if a is not None: q[IX[J(f,k),0]]=a-BASE[J(f,k)][0]
    if spread is not None: q[IX[J(f,1),2]]=spread
    return q
```

## land.py — 손 좌표에서 살 덩어리의 자리를 보고 자루를 놓는 도구(스티븐스의 시작 자세에 씀)

```python
"""손 좌표(손목이 원점, 방향 그대로)에서 손 모양 q 의 살 덩어리 가운데와 방향을 본다"""
from grip_mb import *
def hand0(q): x=np.zeros(NX); x[:ND]=q; return x
def cen(part,q):
    M,w=fk(hand0(q)); V=part(M,w)[0]; return V.mean(0)
def cen_n(part,q):
    """가운데와 바깥 방향(살 전체에서 그 점들의 방향 평균)"""
    M,w=fk(hand0(q)); Vall=ALLS(M,w)[0]; F=SK['F']; fn=np.cross(Vall[F[:,1]]-Vall[F[:,0]],Vall[F[:,2]]-Vall[F[:,0]]); vn=np.zeros_like(Vall); [np.add.at(vn,F[:,c],fn) for c in range(3)]; vn/=np.maximum(np.linalg.norm(vn,axis=1,keepdims=True),1e-9); i=part.idx; return Vall[i].mean(0),u_(*vn[i].mean(0))
if __name__=='__main__':
    np.set_printoptions(precision=1,suppress=True)
    q=ease(mcp=60,pip=78,dip=38,thumb=(10,6,-2,10,14)); setq(q,'index',28,84,30); setq(q,'middle',66,96,50); setq(q,'ring',68,90,45); setq(q,'pinky',70,86,40)
    for n,P in (('검지 받침',IDX_DIP),('엄지 끝',TIPP['thumb']),('중지 끝',TIPP['middle']),('약지 끝',TIPP['ring']),('새끼 끝',TIPP['pinky']),('손바닥 가운데',PALMC),('엄지 밑동',THENAR),('손날 살',HYPO),('손바닥 뒤꿈치',HEEL),('약지 첫마디 엄지쪽',SIDE['ring',1,'rad']),('중지 첫마디 새끼쪽',SIDE['middle',1,'uln']),('약지 가운데마디 안',MIDP['ring']),('새끼 가운데마디 안',MIDP['pinky'])):
        c,n_=cen_n(P,q); print(f'{n:14s}',c.round(1),n_.round(2))
    M,_=fk(hand0(q)); [print(NAMES[i],M[0,i,:3,3].round(1)) for i in range(26) if 'tip' in NAMES[i] or 'intermediate' in NAMES[i] or 'distal' in NAMES[i]]

def line(p,q,s_p):
    """두 점 p -> q 를 지나는 자루: 꼬리 끝 B(p 가 꼬리에서 s_p 인 곳), 방향 a, 머리 가운데 H"""
    a=u_(*(np.asarray(q)-np.asarray(p))); B=np.asarray(p,float)-s_p*a; return B,a,B+LS*a
def to_grip(q,rods,el=10.,K=None):
    """손 좌표에서 정한 자루들(B,a,H)을 잡는 좌표로 옮긴다. 자루가 둘이면 머리가 (-d/2,0,0),(d/2,0,0) 에 오고, 0번 자루가 손 쪽으로 el 도 올라가게 돌린다.
    -> 시작 자세 x(손 31 + 말렛 각), 머리 사이 거리"""
    K=len(rods); x=np.zeros(NX+2*K); x[:ND]=q
    if K==2:
        (B0,a0,H0),(B1,a1,H1)=rods; Xg=u_(*(H1-H0)); d=float(np.linalg.norm(H1-H0)); Z0=np.array([1.,0,0])-Xg[0]*Xg; Z0/=np.linalg.norm(Z0); Y0=np.cross(Z0,Xg); best=None
        for ph in np.radians(np.arange(-90,90.01,.25)):
            Zg=np.cos(ph)*Z0+np.sin(ph)*Y0; Yg=np.cross(Zg,Xg); e=np.degrees(np.arcsin(np.clip(-a0@Zg,-1,1)))
            if a0@Yg>0 and (best is None or abs(e-el)<best[0]): best=(abs(e-el),Zg,Yg)
        _,Zg,Yg=best; R=np.stack([Xg,Yg,Zg]); mid=(H0+H1)/2
    else:
        (B0,a0,H0),=rods; d=0.; Yh=a0-np.array([0,0,1.])*(a0[2]); # 한 자루: 자루의 방향을 앞(+y)으로, 손바닥(손 z)이 아래로
        Zg=-np.array([0,0,1.])+ (a0[2])*a0; Zg/=np.linalg.norm(Zg); Xg=np.cross(a0,Zg); R0=np.stack([Xg,a0,Zg]); c,s_=np.cos(np.radians(el)),np.sin(np.radians(el)); Rel=np.array([[1,0,0],[0,c,s_],[0,-s_,c]]); R=Rel@R0; mid=H0   # 머리를 원점에 두고 꼬리가 el 도 올라가게
    x[ND:ND+3]=Ro.from_matrix(R).as_rotvec(); x[ND+3:NX]=(R@(-mid))/100
    for k,(B,a,H) in enumerate(rods): u=-(R@a); x[NX+2*k]=np.degrees(np.arctan2(u[0],-u[1]))/10; x[NX+2*k+1]=np.degrees(np.arcsin(u[2]))/10
    return x,d
```

## grips.py — 잡는 법 넷: two, stevens, burton, trad

```python
"""잡는 법 넷(시안): two, stevens, burton, trad.  make(name, d) -> (Grip, 시작 자세들, 풀 변수)
d = 두 머리 사이 거리(mm). 오른손 기준: 0번 말렛 = 안쪽(왼쪽 머리), 1번 = 바깥쪽(오른쪽 머리)."""
from grip_mb import *
EL=10.                                                   # 치는 순간 자루가 손 쪽으로 올라간 각(도). 손목을 건반 가까이 낮게 둔다(PAS)
def base_q(mcp,pip,dip,thumb=(14,8,-4,14,22),wrist=0): return ease(mcp=mcp,pip=pip,dip=dip,thumb=thumb,wrist=wrist)
def two(opt=None):
    """2말렛: 엄지 살과 검지 끝마디 주름으로 받치고 나머지 손가락을 가볍게 감는다. 손바닥은 아래. 머리에서 2/3 되는 곳을 잡는다(Jenks).
    옆에서 볼 때 자루는 아래팔에서 곧게 이어지고(Zivkovic), 손바닥은 바닥과 나란하며 새끼손가락이 건반을 스칠 듯 낮다(Varner). 위에서 볼 때 자루와 아래팔이 벌어진 각은 yaw 도쯤으로 둔다"""
    o=dict(opt or {}); G=Grip([[0,0,0.]],base_q(46,64,30),'two'); sf=MAL['L']/3; G.sf=sf; G.el=o.get('el',5.); v=lambda *a:np.array(a,float); yaw=np.radians(o.get('yaw',20.))
    G.hit('엄지',TIPP['thumb'],0,sf,6.,v(-1.,0,.2),.45,-.6); G.hit('검지',MIDP['index'],0,sf+4,8.,v(.8,0,-.6),.35,-.6)
    for f,n in (('middle','중지'),('ring','약지'),('pinky','새끼')): G.hit(n,FLEX[f],0,None,10.,v(.5,0,-.85),.2,-.4,.7)
    G.near.append((PALMS,0,o.get('pg',3.),.35))
    G.soft(own(*[J(f,k) for f in FOUR for k in (2,3)],*BONES('thumb',1,2),'wrist',J('pinky',0)),0,-.9)
    G.aim('wrist',2,(0,0,-1.),o.get('wp',.9)); G.aim('forearm',1,('shaft',0,1.),o.get('wf',.9),(2,)); G.aim(J('thumb',2),1,('shaft',0,1.),.5)
    if o.get('wy',.8): G.aim('forearm',1,(np.sin(yaw),np.cos(yaw),0),o.get('wy',.8),(0,1)); G.wristw=(.03,.015); G.wq[IX['wrist',2]]=.012
    B,A=ML.axis(G.heads[0],0.,np.radians(G.el)); F=B+sf*A; S=[]
    for yw,dx in ((22,14.),(32,24.),(12,6.),(42,32.)): c,s_=np.cos(np.radians(yw)),np.sin(np.radians(yw)); S.append(start((s_,c,-.06),(0,0,-1.),F+np.array([dx-88*s_,-88*c,18.]),q0=G.q0,ang=(0,G.el)))
    return G,S,np.arange(NX)
def heads(d): return [[-d/2,0,0.],[d/2,0,0.]]
def stevens(d=171.,opt=None):
    """스티븐스: 손을 세워 엄지가 위, 두 손바닥이 마주 본다. 안쪽 자루는 꼬리를 손바닥 가운데에 두고(중지 끝이 붙든다) 검지 끝마디 주름에 얹으며 엄지가 위에서 누른다.
    바깥 자루는 약지와 새끼가 감싸고 중지와 약지 사이로 나간다. 꼬리는 손날 밖으로 25mm 넘게 나오지 않는다(PAS). 간격은 검지를 펴고 오므려 바꾼다"""
    import land
    o=dict(opt or {}); v=lambda *a:np.array(a,float)
    def posture(t): q=ease(mcp=60,pip=78,dip=38,thumb=(10,6,-2,10,14)); setq(q,'index',28+27*t,84-44*t,26); setq(q,'middle',66,96,50); setq(q,'ring',68,90,45); setq(q,'pinky',70,86,40); return q
    def rods(q):
        ci,ni=land.cen_n(IDX_DIP,q); P0=ci+ni*(R_-.3); cm,nm=land.cen_n(TIPP['middle'],q); Bp=cm+nm*(R_+.2)+np.array([4.,-10.,0]); c5,n5=land.cen_n(MIDP['pinky'],q); Cp=c5+n5*(R_+.5); cr,_=land.cen_n(SIDE['ring',1,'rad'],q); cu,_=land.cen_n(SIDE['middle',1,'uln'],q); return [land.line(Bp,P0,12.),land.line(Cp,(cr+cu)/2,32.)]
    lo,hi=-.3,1.5
    for _ in range(18):
        t=(lo+hi)/2; q=posture(t); R2=rods(q); dd=np.linalg.norm(R2[0][2]-R2[1][2]); lo,hi=(t,hi) if dd<d else (lo,t)
    x0,dd=land.to_grip(q,R2,el=EL); q0=q.copy(); G=Grip(heads(d),q0,'stevens'); G.t=t
    G.hit('엄지',TIPP['thumb'],0,None,10.,v(0,0,1.),.5,-.6); G.hit('검지 받침',IDX_DIP,0,None,10.,v(.15,0,-1.),.5,-.6); G.hit('중지 끝',TIPP['middle'],0,o.get('sm',12.),10.,None,0,-.5,.8); G.near.append((PALMC,0,2.5,.35))
    G.aim(J('thumb',2),1,('shaft',0,1.),.9)
    G.hit('약지',MIDP['ring'],1,None,12.,None,0,-.5,.9); G.hit('새끼',MIDP['pinky'],1,o.get('sp',32.),10.,None,0,-.5,.9); G.hit('약지 옆',SIDE['ring',1,'rad'],1,None,10.,v(0,0,-1.),.3,-.3,.6); G.hit('중지 옆',SIDE['middle',1,'uln'],1,None,10.,v(0,0,1.),.3,-.3,.6); G.near.append((HYPO,1,6.,.2))
    G.soft(own(*[J(f,k) for f in FOUR for k in (1,2,3)],*BONES('thumb',1,2),'wrist'),0,-.9); G.soft(own(*[J(f,k) for f in FOUR for k in (1,2,3)],'wrist',J('pinky',0)),1,-.9)
    G.aim('wrist',2,(-1.,0,0),o.get('wp',.5)); G.aim('forearm',1,(0,0,o.get('fz',-.34)),o.get('wf',1.5),(2,)); G.wristw=(.03,.012); G.wq[IX['wrist',2]]=.012
    G.wq[[IX[J('index',1),0],IX[J('index',2),0]]]=.03; G.ang0[:]=x0[NX:]; G.angw[:]=o.get('angw',.15)
    S=[x0]; return G,S,np.r_[np.arange(NX),NX,NX+2,NX+3]
def cross_rods(d,sc,el,top):
    """교차 그립의 두 자루: 꼬리에서 sc 되는 곳에서 서로 얹힌다(top 번 말렛이 위). -> 말렛 각(도) (az0, el0, az1, el1), 만나는 점"""
    Lf=LS-sc; th=np.degrees(np.arcsin((d/2)/(Lf*np.cos(np.radians(el))))); dl=np.degrees(np.arcsin((2*R_+.2)/2/Lf)); e=[el-dl,el-dl]; e[top]=el+dl
    ang=(th,e[0],-th,e[1]); B,A=ML.axis(np.array(heads(d)),np.radians([th,-th]),np.radians(e)); C=((B[0]+sc*A[0])+(B[1]+sc*A[1]))/2; return ang,C,th
def burton(d=171.,opt=None):
    """버튼(교차): 손등이 위. 바깥 자루가 안쪽 자루 위에 얹힌다. 안쪽 자루는 한 자루 잡듯 엄지와 검지가 양옆에서 받치고 약지와 새끼가 뒤쪽을 감는다.
    검지는 두 자루 사이(X자의 위 칸)에 들어가고, 바깥 자루는 검지와 중지 사이로 나가며 중지가 걸친다(PAS)"""
    o=dict(opt or {}); v=lambda *a:np.array(a,float); sc=o.get('sc',125.); el=o.get('el',6.); ang,C,th=cross_rods(d,sc,el,1)
    q0=base_q(55,75,38,thumb=(14,8,-4,14,22)); setq(q0,'index',o.get('imcp',48),o.get('ipip',52),24); setq(q0,'middle',52,70,34); setq(q0,'ring',64,86,44); setq(q0,'pinky',68,86,42)
    G=Grip(heads(d),q0,'burton'); G.sc=sc; G.C=C; f0=sc+o.get('ff',44.)
    G.hit('엄지',TIPP['thumb'],0,f0,10.,v(-1.,0,.15),.45,-.6); G.hit('검지 안쪽',SIDE['index',2,'rad'],0,f0+2,12.,v(1.,0,-.1),.4,-.5); G.hit('약지',MIDP['ring'],0,None,12.,v(.3,0,-.95),.2,-.4,.8); G.hit('새끼',MIDP['pinky'],0,None,12.,v(.3,0,-.95),.2,-.4,.8)
    G.hit('검지 바깥쪽',SIDE['index',2,'uln'],1,None,12.,v(-1.,0,-.1),.4,-.5,.9); G.hit('중지',MIDP['middle'],1,None,12.,v(.6,0,-.8),.25,-.5,.9); G.near.append((PALMC,1,2.5,.3)); G.near.append((THENAR,1,5.,.2))
    allf=[J(f,k) for f in FOUR for k in (1,2,3)]; G.soft(own(*allf,*BONES('thumb',1,2),'wrist',J('pinky',0),J('thumb',0)),0,-.9); G.soft(own(*allf,'wrist',J('thumb',0),J('thumb',1)),1,-.9)
    G.aim('wrist',2,(0,0,-1.),o.get('wp',.8)); G.aim('forearm',1,(0,0,-np.sin(np.radians(el+4))),o.get('wf',.6),(2,)); G.aim(J('thumb',2),1,('shaft',0,1.),.5)
    S=[]
    for psi,c_h in ((35-th,(22,60,33)),(45-th,(20,62,33)),(25-th,(22,58,33)),(30-th,(14,66,33))):
        Y=np.array([np.sin(np.radians(psi)),np.cos(np.radians(psi)),-.05]); Y/=np.linalg.norm(Y); Z=np.array([0,0,-1.]); Z=Z-(Z@Y)*Y; Z/=np.linalg.norm(Z); X=np.cross(Y,Z); S.append(start(Y,Z,C-(X*c_h[0]+Y*c_h[1]+Z*c_h[2]),q0=q0,K=2,ang=ang))
    G.ang0[:]=np.array(ang)/10; return G,S,np.arange(NX)
def trad(d=171.,opt=None):
    """트래디셔널(교차): 손등이 위(또는 45도). 안쪽 자루가 바깥 자루 위에 얹히고, 꼬리에서 5~7.5cm 되는 곳에서 만난다. 엄지와 검지가 X자의 위 칸에 들어가 C자를 이룬다:
    엄지 끝마디는 안쪽 자루에, 검지 끝마디 관절 둘레는 바깥 자루에 닿는다. 중지 끝은 안쪽 자루에 얹고, 약지와 새끼가 만나는 곳을 감싼다(PAS)"""
    o=dict(opt or {}); v=lambda *a:np.array(a,float); sc=o.get('sc',65.); el=o.get('el',6.); ang,C,th=cross_rods(d,sc,el,0)
    q0=base_q(58,80,40,thumb=o.get('thumb',(22,4,8,12,18))); setq(q0,'index',o.get('imcp',36),o.get('ipip',46),22); setq(q0,'middle',56,80,40); setq(q0,'ring',64,86,44); setq(q0,'pinky',66,86,42)
    G=Grip(heads(d),q0,'trad'); G.sc=sc; G.C=C
    G.hit('엄지',THUMB_ALL,0,sc+o.get('ft',62.),14.,v(1.,0,.1),.45,-.5); G.hit('검지',IDX_ALL,1,sc+o.get('fi',78.),14.,v(-1.,0,.1),.45,-.5); G.hit('중지 끝',TIPP['middle'],0,None,12.,v(.2,0,-1.),.2,-.4,.8)
    G.hit('약지',MIDP['ring'],1,sc+o.get('sr',8.),14.,v(.2,0,-1.),.25,-.4,.9); G.hit('새끼',MIDP['pinky'],0,None,10.,v(.2,0,-1.),.25,-.4,.9); G.near.append((DPALM,0,2.5,.3)); G.near.append((PALMC,0,4.,.2))
    allf=[J(f,k) for f in FOUR for k in (1,2,3)]; G.soft(own(*allf,*BONES('thumb',1,2),'wrist',J('pinky',0),J('thumb',0)),0,-.9); G.soft(own(*allf,'wrist',J('pinky',0)),1,-.9)
    G.aim('wrist',2,(0,0,-1.),o.get('wp',.6)); G.aim('forearm',1,(0,0,-np.sin(np.radians(el+4))),o.get('wf',.6),(2,))
    S=[]
    for psi,c_h in ((28,(-8,50,33)),(20,(-6,52,33)),(36,(-10,50,33)),(28,(-2,46,33))):
        Y=np.array([np.sin(np.radians(psi)),np.cos(np.radians(psi)),-.05]); Y/=np.linalg.norm(Y); Z=np.array([0,0,-1.]); Z=Z-(Z@Y)*Y; Z/=np.linalg.norm(Z); X=np.cross(Y,Z); S.append(start(Y,Z,C-(X*c_h[0]+Y*c_h[1]+Z*c_h[2]),q0=q0,K=2,ang=ang))
    G.ang0[:]=np.array(ang)/10; return G,S,np.arange(NX)
```

## run_grip.py — 잡는 법 하나 풀기

```python
"""잡는 법 하나를 풀어 본다: run_grip.py 이름 [간격mm] -> out/<이름>[_간격].npy 와 확인 그림
STAGES: 처음에는 느슨한 조건으로 풀고, 그 답에서 조건을 조금씩 세게 해 다시 푼다(한꺼번에 세게 걸면 손가락이 자루를 지나간 답으로 빠진다)"""
import sys,time,json
import grips
from grip_mb import *
import look_mb,cv2
STAGES=dict(stevens=[{'wf':.3},{'wf':3.,'wrist_only':1}])
WRIST=[IX['wrist',0],IX['wrist',2]]
SHORT=((1.,40),(2.5,60))
def go(name,args=(),tag='',verbose=True,x_from=None,stages=None):
    stages=stages if stages is not None else STAGES.get(name,[None]); t=time.time(); x=x_from
    for n,opt in enumerate(stages):
        G,S,free=getattr(grips,name)(*args,**({'opt':opt} if opt is not None else {}))
        if x is None:
            best=None
            for i,x0 in enumerate(S):
                y,c=G.run(x0,free=free); verbose and print(name,tag,'시작',i,'비용',round(c,2),round(time.time()-t),'s',G.cost(y),flush=True)
                if best is None or c<best[1]: best=(y,c)
            x,c=best
        elif opt and opt.get('wrist_only'): G.kp=2.5; x,c=G.solve(x,40,free=WRIST); verbose and print(name,tag,'손목만',opt,'비용',round(c,2),flush=True)
        else: x,c=G.run(x,SHORT,free=free); verbose and print(name,tag,'단계',n,opt,'비용',round(c,2),round(time.time()-t),'s',G.cost(x),flush=True)
    return G,x,c
if __name__=='__main__':
    name=sys.argv[1]; args=tuple(float(a) for a in sys.argv[2:]); tag='_'.join([name]+[str(int(a)) for a in args]); G,x,c=go(name,args)
    np.save(f'/home/claude/mb/out/{tag}.npy',x); print('비용',round(c,2)); [print('  ',a,b) for a,b in G.report(x).items()]; cv2.imwrite(f'/home/claude/mb/out/look_{tag}.jpg',look_mb.sheet(G,x)[:,:,::-1])
```

## sweep.py — 머리 사이를 바꿔 가며 풀기

```python
"""간격을 바꿔 가며 잡는 법을 풀어 본다: sweep.py 이름 d1 d2 ... -> out/sweep_<이름>.npz, out/sweep_<이름>.json
앞 간격의 답에서 이어 풀고(이웃), 처음부터 푼 것과 견주어 나은 쪽을 쓴다"""
import sys,time,json
import grips,run_grip
from grip_mb import *
def one(name,d,prev=None):
    G,x,c=run_grip.go(name,(d,),verbose=False); src='새로'
    if prev is not None:
        G2,S,free=getattr(grips,name)(d,**({'opt':run_grip.STAGES[name][0]} if name in run_grip.STAGES else {})); y=prev.copy(); y[NX:]=S[0][NX:] if name!='stevens' else prev[NX:]; y2,c2=G2.run(y,run_grip.SHORT,free=free)
        if name in run_grip.STAGES: G3,_,_=getattr(grips,name)(d,opt=run_grip.STAGES[name][-1]); G3.kp=2.5; y2,c2=G3.solve(y2,40,free=run_grip.WRIST); G2=G3
        if c2<c: G,x,c,src=G2,y2,c2,'이웃'
    return G,x,c,src
if __name__=='__main__':
    name=sys.argv[1]; ds=[float(a) for a in sys.argv[2:]]; out={}; log={}; prev=None; t=time.time()
    for d in ds:
        G,x,c,src=one(name,d,prev); r=G.report(x); out[str(int(d))]=x; log[str(int(d))]=dict(cost=round(c,2),src=src,**{k:r[k] for k in ('파고듦','뼈와_자루','사이','MCP','PIP','DIP','벌림','엄지','손목각','말렛각','손바닥이_보는_쪽','팔꿈치_쪽')},touch={k:v[1] for k,v in r['닿은곳'].items()}); prev=x
        print(name,int(d),'비용',round(c,2),src,'파고듦',r['파고듦'][0],'뼈와 자루',r['뼈와_자루'],'검지 MCP/PIP',r['MCP'][0],r['PIP'][0],'엄지',r['엄지'],round(time.time()-t),'s',flush=True)
    np.savez(f'/home/claude/mb/out/sweep_{name}.npz',**out); json.dump(log,open(f'/home/claude/mb/out/sweep_{name}.json','w'),ensure_ascii=False,indent=1)
```

## bars.py — 음판(시안용 어림 치수)

```python
"""마림바 음판(시안용 어림 치수). 세계 좌표(mm): x 연주자 오른쪽(높은 음), y 앞(연주자에게서 멀어지는 쪽), z 위.
아래줄(자연음) 음판의 윗면이 z=0, 가운데 선이 y=0, C4 의 가운데가 x=0.
근거가 있는 값: 4와 1/3옥타브 야마하의 음판 폭 65~41mm, 두께 24~20mm(사용설명서). 나머지(음판 사이 틈, 길이, 윗줄의 높이와 겹침)는 어림값이다."""
import numpy as np
PITCH=66.; WID=56.; THK=22.; GAPV=24.; OVER=12.          # 이웃한 자연음 음판 가운데 사이, 폭, 두께, 윗줄이 높은 만큼, 윗줄과 아래줄이 겹친 길이
L_C4,L_C5=346.,283.                                      # 길이(어림): C4, C5. 그 사이는 반음마다 고르게 줄인다
NODE=.224                                                # 줄이 지나는 곳: 끝에서 길이의 22.4%(고른 막대의 진동 마디. 실제 음판은 밑을 파내 조금 다르다)
NAT=[('C',0),('D',2),('E',4),('F',5),('G',7),('A',9),('B',11)]; ACC=[('C#',1,.5),('D#',3,1.5),('F#',6,3.5),('G#',8,4.5),('A#',10,5.5)]
def length(semi): return L_C4+(L_C5-L_C4)*semi/12.
def layout(lo=0,hi=1):
    """옥타브 lo..hi-1 과 마지막 도: {이름: dict(c=(x,y,z 윗면 가운데), w, l, t, row)}  이름 예: C4, F#4, C5"""
    out={}
    for o in range(lo,hi):
        for i,(n,s) in enumerate(NAT): l=length(12*o+s); out[f'{n}{4+o}']=dict(c=np.array([(7*o+i)*PITCH,0.,0.]),w=WID,l=l,t=THK,row=0,semi=12*o+s)
        for n,s,k in ACC: l=length(12*o+s); ln=length(12*o+s-1); out[f'{n}{4+o}']=dict(c=np.array([(7*o+k)*PITCH,ln/2+l/2-OVER,GAPV]),w=WID,l=l,t=THK,row=1,semi=12*o+s)
    out[f'C{4+hi}']=dict(c=np.array([7*hi*PITCH,0.,0.]),w=WID,l=length(12*hi),t=THK,row=0,semi=12*hi); return out
def box(c,w,l,t,r=3.):
    """윗면 가운데가 c 인 상자(모서리를 r 만큼 깎음): 점, 세모"""
    x,y=w/2,l/2; P=[]
    for z,k in ((0.,r),(-r,0.),(-t,0.)): P+=[[-x+k,-y+k,z],[x-k,-y+k,z],[x-k,y-k,z],[-x+k,y-k,z]]
    P=np.array(P,float)+np.asarray(c,float); F=[[0,1,2],[0,2,3]]
    for a in (0,4):
        for i in range(4): p,q=a+i,a+(i+1)%4; F+=[[p,p+4,q],[q,p+4,q+4]]
    F+=[[8,10,9],[8,11,10]]; return P,np.array(F)
COL={0:(196,142,92),1:(150,98,60),'cord':(70,52,40),'rail':(88,90,96)}
def mesh(B,cords=True):
    """[(점, 세모, 색)]"""
    out=[]
    for n,b in B.items():
        out.append((*box(b['c'],b['w'],b['l'],b['t']),COL[b['row']]))
        if cords:
            for sgn in (-1,1): y=sgn*(.5-NODE)*b['l']; out.append((*box(b['c']+np.array([0,y,.35]),b['w']-6,2.2,.6,0.),COL['cord']))
    return out
if __name__=='__main__':
    B=layout()
    for n,b in B.items(): print(n,b['c'].round(1),'길이',round(b['l']),'줄',round((.5-NODE)*b['l']))
```

## scene_mb.py — 음판 위에 놓기, 손목만 움직이기, 소매

```python
"""음판 위의 손(시안). 세계 좌표는 bars.py 와 같다(mm): x 연주자 오른쪽, y 앞, z 위. 아래줄 음판 윗면이 z=0.
잡는 좌표에서 푼 오른손(grip_mb)을 z 축 둘레로 돌리고 옮겨 머리를 타점에 놓는다. 왼손은 x 를 뒤집어 놓는다.
손 모양(손가락)은 그대로 두고, 손목 두 각(굽힘, 좌우)만으로 아래팔 방향을 맞추고 한 타의 움직임을 만든다."""
import sys,json
from grip_mb import *
import grips,bars,preview as V_
from scipy.optimize import minimize
LOWER,UPPER=255.,300.                                    # 아래팔, 위팔(다른 악기와 같은 값)
HR=MAL['hr']; MIRX=np.array([-1.,1,1])
def rz(deg): c,s=np.cos(np.radians(deg)),np.sin(np.radians(deg)); return np.array([[c,-s,0],[s,c,0],[0,0,1.]])
def T4(R,t): T=np.eye(4); T[:3,:3]=R; T[:3,3]=t; return T
def ap(T,P): return np.asarray(P,float)@T[:3,:3].T+T[:3,3]
def arm(x):
    """잡는 좌표에서 손목 자리, 팔꿈치 자리, 손목에서 팔꿈치 쪽 방향"""
    M,_=fk(np.asarray(x)[None,:NX]); w=M[0,WI,:3,3]; f=-M[0,FI,:3,1]; f/=np.linalg.norm(f); return w,w+LOWER*f,f
def set_wrist(x,flex,dev): y=np.asarray(x,float).copy(); y[IX['wrist',0]],y[IX['wrist',2]]=flex,dev; return y
def aim(x,target,reg=2.0):
    """손가락은 그대로 두고 손목 두 각만 바꿔 팔꿈치를 target(잡는 좌표) 쪽으로"""
    i0,i2=IX['wrist',0],IX['wrist',2]
    def cost(v): w,e,f=arm(set_wrist(x,*v)); return float(((e-target)**2).sum())+reg*(v[0]**2+v[1]**2)
    o=minimize(cost,[x[i0],x[i2]],bounds=[(LO[i0]+1,HI[i0]-1),(LO[i2]+1,HI[i2]-1)],method='L-BFGS-B'); return set_wrist(x,*o.x)
def stroke(x,axis,deg):
    """아래팔을 그대로 두고 손목만 deg 도 더 돌린다 -> (새 x, 잡는 좌표에서 손과 말렛에 곱할 변환)"""
    M0,_=fk(x[None,:NX]); y=x.copy(); y[IX['wrist',axis]]+=deg; M1,_=fk(y[None,:NX]); return y,M0[0,FI]@np.linalg.inv(M1[0,FI])
def about(p,axis,deg):
    """점 p 를 지나는 axis 둘레로 deg 도 도는 변환"""
    R=Ro.from_rotvec(np.radians(deg)*np.asarray(axis,float)/np.linalg.norm(axis)).as_matrix(); return T4(R,np.asarray(p,float)-R@np.asarray(p,float))
class Placed:
    """세계에 놓은 한 손. G,x: 잡는 법과 답, side: 'R' 또는 'L', psi: z 축 둘레로 돌린 각(오른손 기준 +면 말렛이 안쪽(왼쪽)을 봄), at: 0번 말렛 머리 가운데(두 자루면 두 머리의 가운데)가 놓일 자리, pre: 잡는 좌표에서 먼저 곱할 변환(한 타의 움직임)"""
    def __init__(s,G,x,side='R',psi=0.,at=(0,0,HR),pre=None):
        s.G,s.x,s.side=G,np.asarray(x,float),side; s.pre=np.eye(4) if pre is None else pre; m=np.diag([-1.,1,1]) if side=='L' else np.eye(3); c=G.heads.mean(0); s.T=T4(rz(psi if side=='R' else -psi)@m,np.asarray(at,float)-rz(psi if side=='R' else -psi)@m@c); s.flip=side=='L'
    def pts(s,P): return ap(s.T,ap(s.pre,P))
    def skin(s): M,w=fk(s.x[None,:NX]); return s.pts(ALLS(M,w)[0])
    def nail(s): M,w=fk(s.x[None,:NX]); return s.pts(ALLN(M,w)[0])
    def rods(s): B,A=s.G.axes(s.x[None]); B=s.pts(B[0]); H=s.pts(s.G.heads); return B,H            # 꼬리 끝들, 머리 가운데들
    def arm(s): w,e,f=arm(s.x); return s.pts(w),s.pts(e)
    def parts(s,yarn=(60,110,150),sleeve=True):
        F=SK['F'][:,::-1] if s.flip else SK['F']; Fn=NL['F'][:,::-1] if s.flip else NL['F']; P=[(s.skin(),F,V_.SKIN),(s.nail(),Fn,V_.NAIL)]; B,A=s.G.axes(s.x[None])
        if sleeve: v,f=sleeve_mesh(s.x); P.append((s.pts(v),f[:,::-1] if s.flip else f,NAVY))
        for k in range(s.G.K):
            for v,f,n in ML.mesh(B[0,k],A[0,k]): P.append((s.pts(v),f[:,::-1] if s.flip else f,(214,186,140) if n=='shaft' else yarn))
        return P
def gap(a,b,n=6000):
    """두 점 무리 사이의 가장 가까운 거리"""
    from scipy.spatial import cKDTree as KD
    return float(KD(a).query(b)[0].min())
def rod_pts(B,H,r=MAL['r'],n=60):
    """자루와 머리의 겉면을 대신하는 점들(거리 재기용)"""
    out=[]
    for b,h in zip(np.atleast_2d(B),np.atleast_2d(H)): t=np.linspace(0,1,n)[:,None]; out.append(b+(h-b)*t)
    return np.vstack(out)
TEAL=(31,122,156); ORANGE=(208,106,60); NAVY=(52,66,102)
def sleeve_mesh(x,t0=68.,seg=40):
    """소매(시안용): 손목 뒤 t0 mm 부터 팔꿈치까지. 살의 둘레를 재서 그보다 조금 크게 두른다. 잡는 좌표의 점, 세모"""
    w,e,f=arm(x); V=ALLS(*fk(np.asarray(x)[None,:NX]))[0]; t=(V-w)@f; a=np.cross(f,[0,0,1.]); a=a/np.linalg.norm(a) if np.linalg.norm(a)>1e-6 else np.array([1.,0,0]); b=np.cross(f,a); th=np.linspace(0,2*np.pi,seg,endpoint=False); rings=[]; last=None
    for tt in (t0,t0+4,85,100,120,140,165,185):
        m=np.abs(t-tt)<9; q=V[m]-w-np.outer(t[m],f); c=q.mean(0); rad=np.linalg.norm(q-c,axis=1).max()+(3.2 if tt>t0 else 4.6); rings.append((tt,c,rad)); last=(c,rad)
    for tt,k in ((215,1.5),(240,2.5),(LOWER,3.)): rings.append((tt,last[0],last[1]+k))
    for tt,k in ((LOWER+10,.92),(LOWER+17,.7),(LOWER+21,.35)): rings.append((tt,last[0],(last[1]+3.)*k))
    P=np.vstack([w+tt*f+c+r*(np.cos(th)[:,None]*a+np.sin(th)[:,None]*b) for tt,c,r in rings]); F=[]
    for i in range(len(rings)-1):
        for j in range(seg): p,q=i*seg+j,i*seg+(j+1)%seg; F+=[[p,p+seg,q],[q,p+seg,q+seg]]
    n=len(P); P=np.vstack([P,w+rings[-1][0]*f+rings[-1][1],w+(t0+1)*f+rings[0][1]]); k=(len(rings)-1)*seg; F+=[[n,k+j,k+(j+1)%seg] for j in range(seg)]; return P,np.array(F)
```

## shots_mb.py — 시안 그림을 한 장으로 모으는 도구

```python
"""시안 그림(빠른 확인용): 음판 위의 손을 여러 방향에서 그려 한 장으로 모은다. 조명은 단순하다(견본부터 다른 악기와 같은 피부 재질로 그린다)."""
from scene_mb import *
import cv2
from PIL import Image,ImageDraw,ImageFont
FONT='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'; FONTB='/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc'
def font(sz,bold=False): return ImageFont.truetype(FONTB if bold else FONT,sz,index=1)     # index 1 = KR
def view(parts,at,frm,half,size=(640,520),up=(0,0,1)): return V_.shot(parts,at,frm,half,size,up=up)
def label(img,text,sub=None):
    im=Image.fromarray(img); d=ImageDraw.Draw(im); d.rectangle([0,0,im.width,34],fill=(250,248,243)); d.text((12,4),text,font=font(22,True),fill=(34,50,60))
    if sub: d.text((14,im.height-30),sub,font=font(19),fill=(60,70,78))
    return np.asarray(im)
def grid(tiles,cols,title=None,foot=None,pad=10,bg=(246,243,236)):
    h,w=tiles[0].shape[:2]; rows=(len(tiles)+cols-1)//cols; top=70 if title else pad; bot=(34*len(foot)+16) if foot else pad; W=cols*w+(cols+1)*pad; H=top+rows*h+(rows-1)*pad+bot; im=Image.new('RGB',(W,H),bg); d=ImageDraw.Draw(im)
    if title: d.text((pad+4,14),title,font=font(34,True),fill=(34,50,60))
    for i,t in enumerate(tiles): r,c=divmod(i,cols); im.paste(Image.fromarray(t),(pad+c*(w+pad),top+r*(h+pad)))
    if foot:
        for i,t in enumerate(foot): d.text((pad+4,top+rows*h+(rows-1)*pad+8+34*i),t,font=font(22),fill=(70,78,84))
    return im
def bars_parts(names=None,cords=True):
    B=bars.layout(); B={k:v for k,v in B.items() if names is None or k in names}; return bars.mesh(B,cords)
```

## trial2.py — 두 말렛: 놓고 재기

```python
"""시안 2말렛: 음판 위에 두 손을 놓고 잰 값(out/two_final.json)과 그림(out/sheet_*.jpg)"""
from shots_mb import *
np.set_printoptions(precision=1,suppress=True)
B=bars.layout(); G,S,free=grips.two(); x0=np.load('/home/claude/mb/out/two_y20.npy'); THETA=34.; XE=240.; ZE=100.; XC=66.
def place_R(theta,head,xc=XC,xe=XE,ze=ZE,x_=None):
    at=np.asarray(head,float); R=rz(theta); x_=x0 if x_ is None else x_; w,_,_=arm(x_); W=at+R@w; dx=xc+xe-W[0]; dz=ze-W[2]; dy=np.sqrt(max(LOWER**2-dx**2-dz**2,0)); E=np.array([xc+xe,W[1]-dy,ze]); return aim(x_,R.T@(E-at),reg=.02),E
def up(v=HR): return np.array([0,0,v])
hR=B['E4']['c']+up(); hL=B['C4']['c']+up(); x,E=place_R(THETA,hR); R=Placed(G,x,'R',THETA,hR); L=Placed(G,x,'L',THETA,hL); a=angles(x[:NX]); w,e=R.arm(); f=(e-w)/LOWER; V=R.skin(); out={}
r=G.report(x); hand=HANDV
out['잡기']=dict(비용=round(float((G.res(x)[0]**2).sum()/2),2),닿음={k:v[1] for k,v in r['닿은곳'].items()},닿은자리={k:v[0] for k,v in r['닿은곳'].items()},파고듦=r['파고듦'],손톱과말렛=r['손톱'],손가락사이=r['사이'][0],MCP=r['MCP'],PIP=r['PIP'],DIP=r['DIP'],엄지=r['엄지'])
out['음판위']=dict(말렛이_안쪽을_보는_각=THETA,두_말렛이_이루는_각=2*THETA,자루_기울기=G.el,받침점_꼬리에서=round(G.sf),손목각=(a['wrist.x'],a['wrist.z']),손목한계=(round(float(LO[IX['wrist',0]])),round(float(HI[IX['wrist',0]])),round(float(LO[IX['wrist',2]])),round(float(HI[IX['wrist',2]]))),손목=w.round().tolist(),팔꿈치=e.round().tolist(),
    아래팔_기울기=round(float(np.degrees(np.arcsin(f[2]))),1),아래팔이_안쪽을_보는_각=round(float(np.degrees(np.arctan2(f[0],-f[1]))),1),말렛과_아래팔=round(float(THETA-np.degrees(np.arctan2(f[0],-f[1]))),1),가장_낮은_살=round(float(V[hand,2].min()),1),손목_높이=round(float(w[2]),1),두_손목_사이=round(float(2*(w[0]-XC))),두_손_살_사이=round(gap(R.skin(),L.skin())),두_머리_사이=round(float(hR[0]-hL[0])),받침점=R.pts(G.axes(x[None])[0][0,0]+G.sf*G.axes(x[None])[1][0,0]).round().tolist())
# 손목을 좌우로 전혀 꺾지 않으면(0도) 말렛과 아래팔이 벌어지는 각
xn=set_wrist(x,x[IX['wrist',0]],0.); wn,en,fn=arm(xn); A0=G.axes(xn[None])[1][0,0]; yawn=float(np.degrees(np.arctan2(fn[0],-fn[1])-np.arctan2(-A0[0],A0[1])))
xq=set_wrist(x,x[IX['wrist',0]],x[IX['wrist',2]]); wq,eq,fq=arm(xq); yawq=float(np.degrees(np.arctan2(fq[0],-fq[1])-np.arctan2(-A0[0],A0[1])))
out['손목_좌우와_말렛각']=dict(손목0도일때_말렛과_아래팔=round(abs(yawn),1),시안_손목=round(float(x[IX['wrist',2]]),1),시안_말렛과_아래팔=round(abs(yawq),1),꼬리가_손목_뒤로=round(float(-(G.axes(x[None])[0][0,0]-arm(x)[0])@G.axes(x[None])[1][0,0]),1))
# 악기 높이: 팔꿈치가 음판보다 얼마나 위에 있느냐에 따라 손목이 얼마나 젖혀지나
tab={}
for ze in (60,100,150,200,250):
    y,_=place_R(THETA,hR,ze=float(ze)); b=angles(y[:NX]); P=Placed(G,y,'R',THETA,hR); w2,e2=P.arm(); tab[ze]=dict(손목각=(b['wrist.x'],b['wrist.z']),아래팔_기울기=round(float(np.degrees(np.arcsin((e2-w2)[2]/LOWER))),1),팔꿈치=e2.round().tolist())
out['팔꿈치_높이별']=tab
# 한 타: 손목만 / 팔꿈치에서 아래팔을 들고
i0=IX['wrist',0]; lo=LO[i0]-x[i0]; lifts={}
for d in (-5,-10,-15,-20,-25,-30,-35,-40):
    if d>lo+.5: y,T=stroke(x,0,d); P=Placed(G,y,'R',THETA,hR,pre=T); h=P.rods()[1][0]; lifts[d]=dict(머리_밑이_뜬_높이=round(float(h[2]-HR)),머리가_옮겨간_거리=(h-hR)[:2].round().tolist())
y,T=stroke(x,0,lo+1); P=Placed(G,y,'R',THETA,hR,pre=T); out['한타_손목만']=dict(각별=lifts,끝까지=(round(float(lo+1)),round(float(P.rods()[1][0][2]-HR))))
wg,eg,fg=arm(x); ax=np.cross([0,0,1.],R.T[:3,:3]@fg); axg=R.T[:3,:3].T@ax; comb={}
for el_ in (5,10,15,20):
    Te=about(eg,axg,el_); row={}
    for d in (0,-20,-30):
        y,T=stroke(x,0,d); P=Placed(G,y,'R',THETA,hR,pre=Te@T); row[d]=round(float(P.rods()[1][0][2]-HR))
    comb[el_]=row
out['한타_아래팔과_손목']=comb
# 교대: 같은 음판(C4)에서 R 은 치고 L 은 들고 있다(타점을 앞뒤로 조금 나눔). 손과 팔은 통째로 옮긴다(손목 각은 그대로)
sp=20.; hR2=B['C4']['c']+up()+np.array([0,sp,0]); hL2=B['C4']['c']+up()+np.array([0,-sp,0]); x2=x.copy(); R2=Placed(G,x2,'R',THETA,hR2); L2d=Placed(G,x2,'L',THETA,hL2); yL,TL=stroke(x2,0,-25.); L2=Placed(G,yL,'L',THETA,hL2,pre=TL)
BR,HRr=R2.rods(); BL,HL=L2d.rods(); out['교대_같은_음판']=dict(타점_나눔=2*sp,두_머리_가운데_사이=round(float(np.linalg.norm(HRr[0]-HL[0])),1),둘다_내렸을때_자루와_자루=round(gap(rod_pts(BR,HRr),rod_pts(BL,HL))-2*MAL['r'],1),둘다_내렸을때_머리와_상대_자루=round(float(min(np.linalg.norm(rod_pts(BL,HL)-HRr[0],axis=1).min(),np.linalg.norm(rod_pts(BR,HRr)-HL[0],axis=1).min())-MAL['hr']-MAL['r']),1),두_손_살_사이=round(gap(R2.skin(),L2.skin())),L_머리_높이=round(float(L2.rods()[1][0][2]-HR)))
# 교차: R 은 E4 를 친 채, L 이 G4 로 넘어간다(L 이 위 경로)
hR3=B['E4']['c']+up(); x3=x.copy(); R3=Placed(G,x3,'R',THETA,hR3); cr={}
for lift in (0,20,40,60,80,100,120):
    hL3=B['G4']['c']+up()+np.array([0,0,lift]); L3=Placed(G,x3,'L',THETA,hL3); BR,HRr=R3.rods(); BL,HL=L3.rods(); cr[lift]=dict(자루와_자루=round(gap(rod_pts(BR,HRr),rod_pts(BL,HL))-2*MAL['r'],1),L자루와_R손=round(gap(R3.skin(),rod_pts(BL,HL,n=200))-MAL['r'],1),R자루와_L손=round(gap(L3.skin(),rod_pts(BR,HRr,n=200))-MAL['r'],1),두_손=round(gap(R3.skin(),L3.skin()),1))
out['교차_E4_G4']=cr
ct={}
for dlt in (0,3,6,9,12,15):
    hL3=B['G4']['c']+up(); L3=Placed(G,x3,'L',THETA,hL3,pre=about((0,0,0),(1,0,0),-dlt)); BR,HRr=R3.rods(); BL,HL=L3.rods(); wl,el_=L3.arm(); ct[dlt]=dict(자루와_자루=round(gap(rod_pts(BR,HRr,n=400),rod_pts(BL,HL,n=400))-2*MAL['r'],1),L손이_올라간_높이=round(float(wl[2]-R3.arm()[0][2])),두_손=round(gap(R3.skin(),L3.skin()),1),L자루와_R손=round(gap(R3.skin(),rod_pts(BL,HL,n=300))-MAL['r'],1))
out['교차_E4_G4_왼손을_세움']=ct
json.dump(out,open('/home/claude/mb/out/two_final.json','w'),ensure_ascii=False,indent=1,default=lambda o:o.tolist() if hasattr(o,'tolist') else str(o)); print(json.dumps(out,ensure_ascii=False,default=lambda o:o.tolist() if hasattr(o,'tolist') else str(o)))
np.savez('/home/claude/mb/out/two_scene.npz',x=x,x2=x2,x3=x3,yL=yL,TL=TL)
```

## trial4.py — 네 말렛: 놓고 재기와 그림

```python
"""시안 4말렛: 세 가지 잡는 법(간격 198mm = 음판 세 칸, 4도)을 음판 위에 놓고 잰 값(out/four_final.json)과 그림(out/sheet4.jpg)"""
from shots_mb import *
np.set_printoptions(precision=1,suppress=True)
B=bars.layout(); D=198.; HC=(B['G4']['c']+B['C5']['c'])/2+np.array([0,0,HR]); out={}; KO={'stevens':'스티븐스','burton':'버튼','trad':'트래디셔널'}
PSI=dict(stevens=0.,burton=28.,trad=28.); ZEL=dict(stevens=None,burton=100.,trad=100.); placed={}
for name in ('stevens','burton','trad'):
    G,S,free=getattr(grips,name)(D); x=np.load(f'/home/claude/mb/out/{name}_198.npy'); psi=PSI[name]; Rm=rz(psi); c=G.heads.mean(0)
    x_solved=x.copy()
    if ZEL[name] is not None: w,_,_=arm(x); W=HC+Rm@(w-c); dx=0.; dz=ZEL[name]-W[2]; dy=np.sqrt(max(LOWER**2-dx**2-dz**2,0)); E=np.array([W[0],W[1]-dy,ZEL[name]]); x=aim(x,Rm.T@(E-HC)+c,reg=.02)
    np.save(f'/home/claude/mb/out/{name}_198_scene.npy',x); P=Placed(G,x,'R',psi,HC); placed[name]=(G,x,P); a=angles(x[:NX]); w,e=P.arm(); f=(e-w)/LOWER; V=P.skin(); r=G.report(x); Bt,Hd=P.rods(); M,_=fk(x[None,:NX])
    hand_axis=P.T[:3,:3]@M[0,WI,:3,1]; palm=P.T[:3,:3]@M[0,WI,:3,2]
    row=dict(비용=round(float((G.res(x)[0]**2).sum()/2),2),닿음={k:v[1] for k,v in r['닿은곳'].items()},닿은자리={k:v[0] for k,v in r['닿은곳'].items()},파고듦=r['파고듦'],손톱과말렛=r['손톱'],손가락사이=r['사이'][0],MCP=r['MCP'],PIP=r['PIP'],DIP=r['DIP'],벌림=r['벌림'],엄지=r['엄지'],말렛각=r['말렛각'],
        놓은각=psi,푼_손목각=(angles(x_solved[:NX])['wrist.x'],angles(x_solved[:NX])['wrist.z']),손목각=(a['wrist.x'],a['wrist.z']),손목=w.round().tolist(),팔꿈치=e.round().tolist(),아래팔_기울기=round(float(np.degrees(np.arcsin(f[2]))),1),아래팔이_안쪽을_보는_각=round(float(np.degrees(np.arctan2(f[0],-f[1]))),1),손이_보는_쪽=round(float(np.degrees(np.arctan2(-hand_axis[0],hand_axis[1]))),1),손바닥이_보는_쪽=palm.round(2).tolist(),
        가장_낮은_살=round(float(V[HANDV,2].min()),1),손목_높이=round(float(w[2]),1),꼬리_높이=[round(float(b[2])) for b in Bt],꼬리가_손_밖으로=None,두_자루가_만나는_곳=round(float(getattr(G,'sc',0))),머리_자리=[h.round().tolist() for h in Hd])
    # 한 타: 두 머리를 함께(더블 버티컬). 스티븐스는 손목 좌우, 교차 그립은 손목 굽힘
    ax=2 if name=='stevens' else 0; i=IX['wrist',ax]; lo=LO[i]-x[i]; lifts={}
    for d in (-10,-20,-30):
        if d>lo+.5: y,T=stroke(x,ax,d); Q=Placed(G,y,'R',psi,HC,pre=T); h=Q.rods()[1]; lifts[d]=[round(float(h[0][2]-HR)),round(float(h[1][2]-HR))]
    row['함께_들기']=dict(손목축='좌우' if ax==2 else '굽힘',남은범위=round(float(lo)),들림=lifts)
    # 한 자루만(싱글 인디펜던트): 가만히 있는 자루를 축으로 손 전체를 돌린다
    Bg,Ag=G.axes(x[None]); one={}
    for mv,st in ((0,1),(1,0)):
        res={}
        for d in (10,20,30):
            for sgn in (1,-1):
                T=about(Bg[0,st],Ag[0,st],sgn*d); h=ap(T,G.heads[mv]); 
                if h[2]>.5: res[d]=round(float(h[2]))
        one['안쪽' if mv==0 else '바깥쪽']=res
    row['한_자루만_들기']=one; out[name]=row
    print(KO[name],json.dumps(row,ensure_ascii=False,default=lambda o:o.tolist() if hasattr(o,'tolist') else str(o)))
json.dump(out,open('/home/claude/mb/out/four_final.json','w'),ensure_ascii=False,indent=1,default=lambda o:o.tolist() if hasattr(o,'tolist') else str(o))
if __name__=='__main__':
    BP=bars_parts(); tiles=[]; c=HC+np.array([0,-205.,45.])
    for name in ('stevens','burton','trad'):
        G,x,P=placed[name]; S=BP+P.parts(ORANGE)
        for t,frm,u,h in (('위에서',(0,0,1),(0,1,0),330),('연주자 눈높이에서',(0,-.72,.69),(0,0,1),330),('엄지 쪽 옆에서',(-1,0,.1),(0,0,1),330)): tiles.append(label(view(S,c,frm,h,(560,470),up=u),KO[name]+' · '+t))
    grid(tiles,3,'마림바 손 시안 4 · 네 말렛 세 가지 잡는 법(오른손, 솔과 높은 도)',['두 머리 사이 198mm(4도쯤). 스티븐스는 손을 세워 엄지가 위, 버튼과 트래디셔널은 손등이 위이고 두 자루가 손바닥 안에서 엇갈립니다.','공용 손 v1 그대로 풀었습니다. 교차하는 두 그립은 자료의 글과 사진만으로 맞춘 것이라 선생님 확인이 꼭 필요합니다.']).save('/home/claude/mb/out/sheet4.jpg',quality=90); print('ok')
```
