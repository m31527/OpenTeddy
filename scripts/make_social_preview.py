"""Render docs/media/social-preview.png (1280x640) for GitHub's social preview.

    python3 scripts/make_social_preview.py . docs/media/social-preview.png

Uses Pillow and the SF Pro Display fonts in /Library/Fonts (macOS). The
mascot is static/android-chrome-512x512.png, unchanged.
"""
import sys
from PIL import Image, ImageDraw, ImageFont
root=sys.argv[1]; out=sys.argv[2]
W,H=1280,640; S=64
im=Image.new('RGB',(W,H),'#101A2B')
d=ImageDraw.Draw(im)
# bottom band gradient to #182335
for y in range(H):
    t=max(0,(y-H*0.55)/(H*0.45))
    c=tuple(int(a+(b-a)*t) for a,b in zip((0x10,0x1A,0x2B),(0x18,0x23,0x35)))
    d.line([(0,y),(W,y)],fill=c)
F='/Library/Fonts/SF-Pro-Display-'
big=ImageFont.truetype(F+'Bold.otf',104)
tag=ImageFont.truetype(F+'Semibold.otf',40)
sub=ImageFont.truetype(F+'Regular.otf',28)
foot=ImageFont.truetype(F+'Medium.otf',24)
x=S
d.text((x,150),'OpenTeddy',font=big,fill='#FFF7EF')
d.text((x,285),'Your AI. Your computer. Your skills.',font=tag,fill='#F7A278')
lines=['Local-first AI agent powered by Ollama,','with reusable skills and optional cloud fallback.']
for i,l in enumerate(lines):
    d.text((x,360+i*40),l,font=sub,fill='#C9D2E3')
d.text((x,H-S-24),'openteddy.net   ·   github.com/m31527/OpenTeddy',font=foot,fill='#8C9AB3')
m=Image.open(root+'/static/android-chrome-512x512.png').convert('RGBA')
size=420; m=m.resize((size,size),Image.LANCZOS)
im.paste(m,(W-S-size+10,(H-size)//2-10),m)
im.save(out,optimize=True)
