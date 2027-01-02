"""Build the gallery from the decoded cinema-only master."""
from cut import *
seq=[335,415,501,556]
out=Image.new('RGB',(2406,1010),(11,14,19))
for i,k in enumerate(seq):
    rgb=subprocess.check_output([BIN,'-v','error','-nostdin','-xerror','-ss',str((k-310)/25),'-i',str(HERE/'Switchgear.mp4'),'-frames:v','1','-vf','crop=1920:804:0:138,scale=1200:502:in_color_matrix=bt709:out_range=full:flags=lanczos','-f','rawvideo','-pix_fmt','rgb24','pipe:1'])
    out.paste(Image.frombytes('RGB',(1200,502),rgb),(i%2*1206,i//2*508))
out.save(HERE/'details.jpg',quality=96,subsampling=0)
