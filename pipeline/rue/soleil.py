"""Image de référence au soleil (Cycles, ciel physique), depuis une vue de data/rue/vues-1932.json : la cible du moteur web.

    python pipeline/rue/soleil.py 2026|1932 <vue> 255 38 64 sortie.jpg   # azimut et hauteur du soleil, échantillons
"""
import bpy,sys,os,json,math,numpy as np
from mathutils import Matrix
ep,vue,saz,sel,smp,sortie=sys.argv[1],sys.argv[2],float(sys.argv[3]),float(sys.argv[4]),int(sys.argv[5]),os.path.abspath(sys.argv[6])
d="build/rue" if ep=="2026" else "build/rue-1932"
V=json.load(open("data/rue/vues-1932.json"))["vues"][vue]
bpy.ops.wm.read_factory_settings(use_empty=True)
for l in ["f1","f2","f3","decor","sol","vehicules"]+(["vegetation"] if ep=="2026" else []):
    bpy.ops.import_scene.gltf(filepath=f"{d}/{l}.glb")
for o in list(bpy.data.objects):
    if o.name.split(".")[0].endswith(("_lod1","_lod2")): o.hide_render=True
sc=bpy.context.scene
a,e=math.radians(V["az"]),math.radians(V["el"])
f=np.array([math.sin(a)*math.cos(e),math.cos(a)*math.cos(e),math.sin(e)]);r=np.array([math.cos(a),-math.sin(a),0]);u=np.cross(r,f)
c=bpy.data.cameras.new("c");c.angle=math.radians(V["fov"]);c.clip_start=.05;c.clip_end=2000
o=bpy.data.objects.new("c",c);o.matrix_world=Matrix([[*map(float,(r[i],u[i],-f[i],V["c"][i]))] for i in range(3)]+[[0,0,0,1]])
sc.collection.objects.link(o);sc.camera=o
w=bpy.data.worlds.new("w");sc.world=w;w.use_nodes=True;n=w.node_tree
k=n.nodes.new("ShaderNodeTexSky");k.sun_elevation=math.radians(sel);k.sun_rotation=math.radians(saz);k.sun_disc=True
n.links.new(k.outputs[0],n.nodes["Background"].inputs[0]);n.nodes["Background"].inputs[1].default_value=.12
sc.render.engine="CYCLES";y=sc.cycles;y.samples=smp;y.use_denoising=True;y.max_bounces=5;y.transparent_max_bounces=12
sc.render.threads_mode="FIXED";sc.render.threads=3
sc.render.resolution_x,sc.render.resolution_y=1280,720
sc.view_settings.view_transform="AgX"
try: sc.view_settings.look="AgX - Medium High Contrast"
except Exception as x: print(x)
sc.render.image_settings.file_format="JPEG";sc.render.filepath=sortie;bpy.ops.render.render(write_still=True)
