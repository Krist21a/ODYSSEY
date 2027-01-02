"""Offline P1.14 checks and optional rebuild in an extracted project copy. No training or hardware."""
from pathlib import Path
import argparse,subprocess,sys,os,shutil
HOME=Path(__file__).resolve().parent
DEF=Path(r'D:\仿真环境\davinci-chole-m0\tools\blender-4.5.18-windows-x64\blender.exe')
def call(*cmd):
    env=os.environ.copy()
    env.update(PYTHONUTF8='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1')
    print('>',*(str(t) for t in cmd),flush=True)
    subprocess.run(cmd,cwd=HOME.parent,check=True,env=env)
def sim(name,*args):call(sys.executable,'-B','-u',HOME/name,*args)
def main():
    p=argparse.ArgumentParser(description='Check the film or reconstruct it from four P1.13 records.')
    p.add_argument('--physics',action='store_true',help='Rerun all policies and the no-force control on CPU.')
    p.add_argument('--render',action='store_true',help='Rebuild plates, editables, sound and movie here. Reuses cached PNG frames by default.')
    p.add_argument('--blender',default=os.environ.get('BLENDER_EXE',shutil.which('blender') or str(DEF)))
    a=p.parse_args()
    def stage(name,*opts):call(a.blender,'-b','--factory-startup','-t','6','--python-exit-code','1','-q','-P',HOME/'stage'/name,'--',*opts)
    if a.render:
        (HOME/'shot').mkdir(exist_ok=True)
        sim('source/extract.py')
        sim('stage/truth.py')
        sim('stage/cameras.py')
    if a.physics or a.render:sim('source/verify.py')
    if a.render:
        stage('orbit.py','--bake')
        stage('cinema.py','--bake')
        for name in ('playback_check.py','rig_baked.py','rig_check.py','rig_mesh.py','rig_clearance.py','rig_dress_check.py','rig_surface.py','contact.py'):
            stage(name)
        stage('rig_shift.py','--audit')
        stage('cinema.py','--frames','309,332,419')
        sim('source/register.py')
        sim('source/raw.py')
        sim('stage/proof.py')
        stage('orbit.py','--full')
        stage('cinema.py','--production')
        sim('post/sound114.py')
        sim('post/cut114.py','--cover','619')
    sim('stage/check_delivery.py')
if __name__=='__main__':main()
