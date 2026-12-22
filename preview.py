"""One photo plus a virtual camera path. No network calls or learned weights."""
from io import BytesIO
import json,sys,zipfile
from pathlib import Path
from PIL import Image, ImageOps
import numpy as np

def estimate(image_bytes,route,amount,folder,mode='geometry'):
    from predictor import parallax
    if route not in ('pan','orbit','push','tilt'):raise ValueError('Select a camera path.')
    if not (0.05<=amount<=1.0):raise ValueError('Motion out of range.')
    with Image.open(BytesIO(image_bytes)) as src:
        if src.width*src.height>24000000:raise ValueError('Use a photo smaller than 24 megapixels.')
        original=ImageOps.exif_transpose(src).convert('RGB').resize((128,128),Image.Resampling.BOX)
    first=np.array(original)[:,:,::-1].copy()
    u=np.arange(81)*np.pi/80
    m=np.sin(u)**2*amount
    cam=np.tile(np.eye(4),(81,1,1))
    yaw={'pan':.86,'orbit':.43}.get(route,0)*m
    pitch=.6*m if route=='tilt' else 0*m
    for i,(a,b) in enumerate(zip(yaw,pitch)):
        c,s=np.cos(a),np.sin(a); h,t=np.cos(b),np.sin(b)
        cam[i,:3,:3]=[[c,s*t,s*h],[0,h,-t],[-s,c*t,c*h]]
        if route=='orbit':cam[i,:3,3]=[-s,0,1-c]
        if route=='push':cam[i,2,3]=m[i]*.32
    k=np.tile(np.array([[104.,0,63.5],[0,104.,63.5],[0,0,1.]]),(81,1,1))
    if mode=='rapid':
        from predictor import rapid
        method=rapid.predict
    elif mode=='sprint':
        try:
            from predictor import handheld
        except OSError as exc:
            raise ValueError('Sprint requires the C++ compiler at setup. Choose Five planes for the Python renderer.') from exc
        def method(image,poses,intrinsics):
            return handheld.predict(image,poses,intrinsics,workers=6)
    elif mode=='parallax':
        from benchmark.research.real3 import predict as method
    elif mode=='geometry':
        method=parallax.predict
    else:
        raise ValueError('Unknown projection method.')
    frames=[Image.fromarray(x[:,:,::-1].copy()) for x in method(first,cam,k)]
    folder.mkdir(exist_ok=True,parents=True)
    with zipfile.ZipFile(folder/'frames.zip','w') as archive:
        for i,frame in enumerate(frames):
            b=BytesIO();frame.save(b,format='PNG')
            archive.writestr(f'frames/{i:05}.png',b.getvalue())
        archive.writestr('camera.json',json.dumps({'c2w':cam.tolist(),'K':k.tolist(),'route':route,'method':mode,'fps':20,'assumed_intrinsics':True}))
    frames[0].save(folder/'orbit.webp',save_all=True,append_images=frames[1:],duration=50,lossless=True,loop=0)
