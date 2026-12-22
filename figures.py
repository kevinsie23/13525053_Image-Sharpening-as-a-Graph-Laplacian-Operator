from experiment import root, out, methods
from PIL import Image
import numpy as np
from PIL import ImageDraw, ImageFont
fig=root/'figures'
fig.mkdir(exist_ok=True)
def font(size):
    for name in ('times.ttf','LiberationSerif-Regular.ttf','DejaVuSerif.ttf'):
        try: return ImageFont.truetype(name,size)
        except OSError: pass
    return ImageFont.load_default(size=size)
def label(x,y,s,size=38):
    draw.text((x,y),s,fill='black',anchor='mm',font=font(size))
def canvas(h):
    global im,draw
    im=Image.new('RGB',(1000,h),'white')
    draw=ImageDraw.Draw(im)
canvas(305)
for j,c in enumerate('abcd'):
    x=95+j%2*125
    y=28+j//2*125
    draw.rectangle((x,y,x+125,y+125),fill=['#f2f2f2','#cdd9e4','#cdd9e4','#f2f2f2'][j],outline='black',width=3)
    label(x+62,y+62,c,46)
draw.line((413,151,553,151),fill='black',width=4)
draw.polygon([(549,136),(579,151),(549,166)],fill='black')
draw.rectangle((682,56,874,247),outline='black',width=4)
for j,c in enumerate('abcd'):
    x=682+j%2*192
    y=56+j//2*191
    draw.ellipse((x-40,y-40,x+40,y+40),fill='#e7eef3',outline='black',width=3)
    label(x,y,c,46)
im.save(fig/'grid.png')
canvas(278)
for k,signs in enumerate(['++++','+-+-','++--','+--+']):
    for j,v in enumerate(signs):
        x=33+250*k+92*(j%2)
        y=12+92*(j//2)
        draw.rectangle((x,y,x+92,y+92),fill='#e7eef3' if v=='+' else '#476481',outline='black',width=2)
        draw.text((x+46,y+46),'+' if v=='+' else '−',anchor='mm',font=font(50),fill='black' if v=='+' else 'white')
    label(125+250*k,238,'λ = '+str([0,2,2,4][k]))
im.save(fig/'basis.png')
canvas(622)
for y in range(0,9,2):
    yy=493-46*y
    draw.line((104,yy,940,yy),fill='#cccccc',width=2)
    label(66,yy,str(y))
draw.line((104,125,104,493,940,493),width=3,fill='black')
for i in [1,16,32,45,64]:
    x=104+(i-1)*836/63
    label(x,526,str(i))
label(535,586,'Eigenvalue index (ascending order)')
label(27,308,'λ',40)
for i,(m,col) in enumerate(zip(methods[1:],['#152333','#b14320','#127352','#4d68cc'])):
    x=122+(i%2)*430
    y=25+i//2*51
    draw.line((x,y,x+80,y),fill=col,width=6)
    draw.text((x+105,y),m,anchor='lm',font=font(38),fill=col)
    lambdas=np.loadtxt(out/(m+'.csv'),delimiter=',')[:,0]
    coords=[(104+j*836/63,493-v*46) for j,v in enumerate(lambdas)]
    draw.line(coords,fill=col,width=5)
    for x,y in coords[::3]: draw.ellipse((x-4,y-4,x+4,y+4),fill=col)
im.save(fig/'spectrum.png')
for i,t,box in [(1,0,(367,215,587,365)),(2,1,(155,143,375,293))]:
    for m in ['Original']+methods:
        src=Image.open(root/'images'/f'kodim0{i}.png').convert('L') if m=='Original' else Image.open(out/f'K{i:02d}_{t}_{m}.png')
        src.crop(box).save(fig/f'{i}{m}.png')
