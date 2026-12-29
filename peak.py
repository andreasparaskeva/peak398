from numpy import*
from base64 import*
Y=zeros(784,'B')
s=v=0
R={}
for u in frombuffer(b85decode('S2)#8AvoJ+H?c)`i&afE2jqB`?nq;$GVwNSr_aJ|@PC_jo$1|IJD{s<ng>0gZ=v2sHWjl|$cOT*KENVG@cUJO_4aLt%%&Z&fHZ9^t4*IhG4PL8)TB3t7ev2ZJi3CW2DJ)^=GE?<JZSt}-3GXYE-{3JL&1hW9;{Pc'),'<I'):
 i=u//5**10*2+(v>127)
 R[i]=v=f(i)
 s=s+u//5**arange(10)%5*v
 for j in i-29,i-1,i+27:Y[j:j+4]=v
Y[[*R]]=[*R.values()]
c=argmax(s)
