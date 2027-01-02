import bpy,time,math,sys,subprocess
from pathlib import Path
BASE=Path(__file__).resolve().parents[1]
P=BASE.parents[1]/'ASTERIA'/'blender'
def camera_options(s,w=1536,spp=5):
    prefs=bpy.context.preferences.addons['cycles'].preferences
    prefs.compute_device_type='OPTIX'
    prefs.get_devices()
    for d in prefs.devices:d.use=d.type=='OPTIX'
    s.render.engine='CYCLES';sc=s.cycles;sc.device='GPU'
    sc.samples=spp;sc.use_adaptive_sampling=False;sc.use_denoising=True
    sc.denoiser='OPTIX';sc.max_bounces=3;sc.diffuse_bounces=1;sc.glossy_bounces=2;sc.transmission_bounces=3
    sc.use_auto_tile=False;sc.use_animated_seed=False
    sc.volume_bounces=0;sc.volume_max_steps=32;sc.volume_step_rate=4.
    sc.sample_clamp_indirect=2.5
    s.render.resolution_x=w;s.render.resolution_y=round(w*804/1920/2)*2;s.render.resolution_percentage=100
    s.render.image_settings.file_format='PNG';s.render.image_settings.color_mode='RGB';s.render.image_settings.color_depth='8'
    s.render.image_settings.compression=10;s.render.use_persistent_data=True;s.render.use_compositing=False
    s.render.use_motion_blur=False
    s.render.film_transparent=False
    s.render.fps=25
    s.render.pixel_aspect_x=s.render.pixel_aspect_y=1.
    for ob in s.objects:
        if ob.type=='CAMERA':ob.data.dof.use_dof=False
def benchmark():
    for name in ['Receiver','Solitude','Station']:
        bpy.ops.wm.open_mainfile(filepath=str(P/(name+'.blend')))
        s=bpy.context.scene
        camera_options(s,1280,4)
        for i in range(3):
            a=time.perf_counter()
            s.render.filepath=str(BASE/'shot'/('test_'+name+str(i)+'.png'))
            s.camera.data.lens*=.985
            bpy.ops.render.render(write_still=True)
            print(name,i,round(time.perf_counter()-a,3),subprocess.check_output(['nvidia-smi','--query-gpu=memory.used,utilization.gpu','--format=csv,noheader']).decode().strip(),flush=True)
if __name__=='__main__':benchmark()
