from pathlib import Path
from html import escape
import xml.etree.ElementTree as ET
OUT=Path(__file__).resolve().parent
s=[]
C=['#cbc8ed','#ccebd7','#fff0b6','#f2cbd3']
def text(x,y,v,size=22,anchor='start',bold=False):
 s.append(f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" font-weight="{"bold" if bold else "normal"}">{escape(str(v))}</text>')
def rect(x,y,w,h,fill,stroke='white',sw=1):
 s.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>')
def cell(x,y,w,h,v,L):
 rect(x,y,w,h,C[L//16]);text(x+w/2,y+h/2+7,v,20,'middle')
 if L==0:rect(x+1.5,y+1.5,w-3,h-3,'none','#17212e',3)
def memory(x,y,n,kind,mode):
 rh=40 if n==32 else 80
 for b in range(8):text(x+b*130+65,y-19,f'D{16*b}:{16*b+16}',21,'middle')
 for r in range(n):
  text(x-20,y+r*rh+rh/2+7,f'{kind}{r}',22,'end')
  for b in range(8):
   L=(r*8+b)%64 if kind=='H' and mode=='w' else (r%8)*8+b if mode=='w' else r%16+16*(b%4)
   cell(x+b*130,y+r*rh,130,rh,f'L{L}',L)
 for r in range(0,n+1,8 if mode=='w' or kind=='T' else 16):
  rect(x,y+r*rh,1040,0,'none','#526174',2)
  text(x+1055,y+r*rh+8,f'{r*128} B',19)
 rect(x,y,1040,n*rh,'none','#526174',2)
def regs(x,y,kind):
 cols=[f'rq[0][{h}][{d}]' for h in range(2) for d in range(2)] if kind=='q' else [f'rw[0][{c}]' for c in range(8)] if kind=='w' else ['rk[0]','rk[1]']
 cw=400 if kind=='q' else 200 if kind=='w' else 600
 for c,v in enumerate(cols):text(x+c*cw+cw/2,y-18,v,23,'middle',True)
 for L in range(64):
  g,a=divmod(L,16);text(x-20,y+L*22+18,f'L{L}',19,'end')
  for c in range(len(cols)):
   if kind=='q':
    h,d=divmod(c,2);D=g*16+d*64;v=f'H{a+h*16}  D{D}:{D+16}'
   elif kind=='w':
    h,c0=divmod(c,4);v=f'W[H{h*16+c0*4+g}]'
   else:
    D=g*16+c*64;v=f'T{a}  D{D}:{D+16}'
   cell(x+c*cw,y+L*22,cw,22,v,L)
  if L%16==0:rect(x,y+L*22,len(cols)*cw,0,'none','#526174',2)
 rect(x,y,len(cols)*cw,1408,'none','#526174',2)
def section(n,title,left,right):
 y=190+(n-1)*1680
 rect(40,y,3420,1640,'white','#d9e1eb',2)
 text(85,y+55,f'{n:02d}   {title}',32,bold=True)
 text(180,y+110,left,28,bold=True);text(1750,y+110,right,28,bold=True)
 s.append(f'<path d="M1390,{y+830} H1610" stroke="#526174" stroke-width="4" marker-end="url(#arrow)"/>')
 return y+170
s.append('<svg xmlns="http://www.w3.org/2000/svg" width="3500" height="8650" viewBox="0 0 3500 8650">')
s.append('<title>Figure 1: v2.cpp thread-data layout</title><style>text{font-family:Arial,sans-serif;fill:#263445}</style><defs><marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="10" markerHeight="10" orient="auto"><path d="M0 0 L10 5 L0 10 Z" fill="#526174"/></marker></defs>')
rect(0,0,3500,8650,'#f2f5fa','none')
text(85,65,'Figure 1 · v2.cpp',40,bold=True)
for g in range(4):
 rect(85+g*520,108,42,26,C[g]);text(145+g*520,132,f'L{g*16}–L{g*16+15}',25)
rect(2310,108,42,26,'none','#17212e',3);text(2370,132,'L0',25)
text(2680,132,'L: lane   H: head   T: token   D: dim',24)
y=section(1,'GMem q → SMem sq','q + first × 4096','sq[4096]')
memory(180,y,32,'H','w');memory(1750,y,32,'H','w')
y=section(2,'SMem sq → Reg rq','sq[4096]','rq[0][2][2]')
memory(180,y,32,'H','r');regs(1750,y,'q')
y=section(3,'GMem weights → Reg rw','weights + first × 32','rw[0][8]')
for h in range(2):
 for c in range(4):
  yy=y+40+(h*4+c)*150;text(160,yy+40,f'h={h}, c={c}',22,'end')
  for g in range(4):
   cell(180+g*260,yy,260,76,f'W[H{h*16+c*4+g}]',g*16)
   text(310+g*260,yy+109,f'L{g*16}–L{g*16+15}',23,'middle')
regs(1750,y,'w')
y=section(4,'GMem k → SMem sk','page + i × 2048','sk[2048]')
memory(180,y,16,'T','w');memory(1750,y,16,'T','w')
y=section(5,'SMem sk → Reg rk','sk[2048]','rk[2]')
memory(180,y,16,'T','r');regs(1750,y,'k')
s.append('</svg>')
p=OUT/'figure1_v2_memory_thread_layout.svg';p.write_text('\n'.join(s));ET.parse(p)
q_copy={(8*j+L//8,(L%8)*16) for j in range(4) for L in range(64)}
q_read={(L%16+h*16,(L//16)*16+d*64) for L in range(64) for h in range(2) for d in range(2)}
k_copy={(8*it+L//8,(L%8)*16) for it in range(2) for L in range(64)}
k_read={(L%16,(L//16+d*4)*16) for L in range(64) for d in range(2)}
assert q_copy==q_read and len(q_copy)==256
assert k_copy==k_read and len(k_copy)==128
print(p)
