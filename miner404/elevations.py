"""Only the final normalization wrapper of an internally generated asset can vary."""
import re
MARKER='const __low = new THREE.Box3().setFromObject(root, true).getSize(new THREE.Vector3());'
BAKE='__bake404(THREE, root);'
def variants(s):
    options={'keep':s}
    at=s.rfind(BAKE)
    begin=s.rfind(MARKER,0,at)
    if begin<0 or at<=begin:return options
    begin+=len(MARKER)
    text=s[begin:at]
    if not text.startswith('\n') or not text.endswith((' ','\n')):return options
    if len(text)>1800:return options
    for line in text.splitlines():
        t=line.strip()
        if t and ('root.rotation.x =' not in t or not t.endswith(';') or t.count(';')!=1 or not t.startswith(('if (','else if (','root.rotation.x ='))):return options
    indent=text.split('\n')[-1]
    if indent.strip():return options
    for i in (0,8,15,22,30):
        extra=f'root.rotation.x = {i} * Math.PI / 180;\n{indent}' if i else ''
        body=s[:begin]+'\n'+indent+extra+s[at:]
        if body!=s:options[str(i)]=body
    return options
