# Build an opt-in embodiment "aloha-agilex-stlvisual": the node only has collision STL meshes (the
# textured .dae visuals are missing and the active URDF arx5_description_state_only.urdf has 0 <visual>
# elements, so the robot is invisible in every rendered image). Each <collision> is copied as a grey
# <visual>. Physics (collision, inertia, joints) is untouched. The original embodiment is not modified.
import copy, re
import xml.etree.ElementTree as ET
from pathlib import Path
emb = Path('assets/embodiments')
src = emb / 'aloha-agilex'
tree = ET.parse(src / 'urdf/arx5_description_state_only.urdf')
root = tree.getroot()
added = 0
for link in root.iter('link'):
    for col in list(link.findall('collision')):
        vis = copy.deepcopy(col)
        vis.tag = 'visual'
        vis.attrib.pop('name', None)
        mat = ET.SubElement(vis, 'material', name='stl_grey')
        ET.SubElement(mat, 'color', rgba='0.35 0.35 0.38 1')
        link.insert(list(link).index(col), vis)
        added += 1
out_urdf = src / 'urdf/arx5_description_stlvisual.urdf'
tree.write(out_urdf, encoding='utf-8', xml_declaration=True)
dst = emb / 'aloha-agilex-stlvisual'
dst.mkdir(exist_ok=True)
cfg = (src / 'config.yml').read_text()
cfg = cfg.replace('urdf_path: "./urdf/arx5_description_state_only.urdf"',
                  'urdf_path: "../aloha-agilex/urdf/arx5_description_stlvisual.urdf"')
cfg = cfg.replace('srdf_path: "./srdf/arx5_description_isaac.srdf"',
                  'srdf_path: "../aloha-agilex/srdf/arx5_description_isaac.srdf"')
assert '../aloha-agilex/urdf/arx5_description_stlvisual.urdf' in cfg and '../aloha-agilex/srdf/' in cfg
(dst / 'config.yml').write_text(cfg)
meshes = sorted(set(m.get('filename') for m in root.iter('mesh')))
print('visuals added', added, 'meshes', meshes)
