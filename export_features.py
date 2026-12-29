import io,json,zipfile
from pathlib import Path
import torch,numpy as np
from PIL import Image
from core.res_unet import ResUnet

model=ResUnet(3)
state=torch.load('weights/best.pt',map_location='cpu',weights_only=True)
model.load_state_dict(state['state_dict'])
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model.to(device).eval()
features={}
def capture(key):
    def hook(module,args,out):
        features[key]=out.detach()
    return hook
for key in ['input_layer','input_skip','residual_conv_1','residual_conv_2','bridge','up_residual_conv1','up_residual_conv2','up_residual_conv3','output_layer']:
    getattr(model,key).register_forward_hook(capture(key))
colors=np.array([[17,30,42],[37,66,82],[49,112,116],[115,167,144],[214,203,137],[255,231,158]])
palette=np.stack([np.interp(np.arange(256),np.linspace(0,255,len(colors)),colors[:,i]) for i in range(3)],axis=1).astype('uint8')
samples={}
def save(z,path,img):
    buf=io.BytesIO()
    img.save(buf,format='PNG',compress_level=3)
    z.writestr(path,buf.getvalue())
with zipfile.ZipFile('horse-feature-assets.zip','w') as z,torch.inference_mode():
    for name in ['horse053','horse064','horse187','horse321','horse126']:
        im=Image.open(f'assets/{name}/input.png').convert('RGB')
        save(z,f'{name}/input.png',im)
        out=model(torch.from_numpy(np.array(im)).permute(2,0,1)[None].to(device).float()/255)
        maps=[features['input_layer']+features['input_skip']]+[features[k] for k in ['residual_conv_1','residual_conv_2','bridge','up_residual_conv1','up_residual_conv2','up_residual_conv3','output_layer']]
        assert torch.equal(out,maps[-1])
        samples[name]=[]
        for s,t in enumerate(maps):
            a=t[0].cpu().numpy()
            C,H,W=a.shape
            assert (C,H,W)==[(64,256,256),(128,128,128),(256,64,64),(512,32,32),(256,64,64),(128,128,128),(64,256,256),(1,256,256)][s]
            stats=[]
            for start in range(0,C,16):
                atlas=Image.new('P',(4*W,4*H) if C>1 else (W,H))
                atlas.putpalette(palette.flatten().tolist())
                for j,plane in enumerate(a[start:start+16]):
                    lo,hi=(float(plane.min()),float(plane.max())) if C>1 else (0.,1.)
                    stats.append([lo,hi])
                    tile=np.round(np.clip((plane-lo)/max(hi-lo,1e-12),0,1)*255).astype('uint8')
                    atlas.paste(Image.fromarray(tile),((j%4)*W,(j//4)*H))
                save(z,f'{name}/{s}-{start//16}.png',atlas)
            samples[name].append(stats)
    z.writestr('samples.js','const samples='+json.dumps(samples,separators=(',',':'))+';')
