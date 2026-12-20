"""Regenerate the offline analysis and the web assets from this photo set."""
import os,sys,subprocess
from pathlib import Path
scripts=Path(__file__).resolve().parent
root=scripts.parents[1]
for path in ['analysis/intermediate','analysis/pieces','analysis/results','docs/assets']:
    (root/path).mkdir(exist_ok=True,parents=True)
commands=[
    'embedded','register','table','detect','fit','inventory','extract','edges','rim','inspect_rim',
    'compare','arrange','box_view 20261220_151333.jpg','box','grid','reference','solve','refine rerun',
    'symmetry','correlate','consensus','extract alternate','correlate alternate','consensus verify',
    'guide','preview assembly','verify','bundle',
    'realign refresh','local_grid','realign refit','inspect_split',
    'print_fit','split_solve','inspect_split split','pose_check',
    'realign adjust','print_fit adjust','pair_fit adjust','split_solve paired adjust',
    'correct','render_fit','split_solve paired adjust render','correct',
    'guide','preview assembly','verify','comparison','bundle',
    'ornament resnapshot','ornament_fit','ornament_score','ornament_solve','ornament_export',
    'ornament_refine','ornament_select','ornament_export','guide','preview assembly',
    'verify','ornament_report','overall','bundle',
    'alignment_base resnapshot','alignment_cost','alignment_solve','alignment_tiles',
    'alignment_color','alignment_test','alignment_render','alignment_export',
    'guide','preview assembly','verify','overall','bundle','alignment_report',
    'corner resnapshot','corner_find','corner_rim','corner_data','corner_match','corner_wave',
    'corner_motifs','corner_loss','corner_solve','corner_refine','corner_strip','corner_loops',
    'corner_eval local0','corner_export','guide','preview assembly','verify','overall',
    'bundle','corner_report'
]
for cmd in commands:
    name,*args=cmd.split()
    print('→',cmd,flush=True)
    subprocess.run([sys.executable,'-u',str(scripts/(name+'.py')),*args],
                   cwd=root,env={**os.environ,'OPENBLAS_NUM_THREADS':'1'},check=True)
