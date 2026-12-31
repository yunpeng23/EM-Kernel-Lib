"""PMC 六面边界掩码投影：n×H=0，激活面切向 H 置零，非原地。

faces 为 0..63 整数位掩码，顺序 (x-,x+,y-,y+,z-,z+)；固定首/末索引平面。
输入 field 形状 (3,nx,ny,nz)，三组件 SoA，float32/float64。
"""
import numpy as np

from .._basic import apply


def _numpy(field, faces):
    mask = int(faces)
    out = field.copy()
    if mask & 1:          # x-: zero H_y, H_z at i=0
        out[1, 0, :, :] = 0
        out[2, 0, :, :] = 0
    if mask & 2:          # x+: zero H_y, H_z at i=nx-1
        out[1, -1, :, :] = 0
        out[2, -1, :, :] = 0
    if mask & 4:          # y-: zero H_x, H_z at j=0
        out[0, :, 0, :] = 0
        out[2, :, 0, :] = 0
    if mask & 8:          # y+: zero H_x, H_z at j=ny-1
        out[0, :, -1, :] = 0
        out[2, :, -1, :] = 0
    if mask & 16:         # z-: zero H_x, H_y at k=0
        out[0, :, :, 0] = 0
        out[1, :, :, 0] = 0
    if mask & 32:         # z+: zero H_x, H_y at k=nz-1
        out[0, :, :, -1] = 0
        out[1, :, :, -1] = 0
    return out


def yee_pmc_boundary_3d(field, faces=63, *, backend=None, implementation='default'):
    if isinstance(faces, (bool, np.bool_)) or not isinstance(faces, (int, np.integer)):
        raise TypeError('faces must be an integer bit mask in 0..63')
    mask = int(faces)
    if not 0 <= mask <= 63:
        raise ValueError('faces must be an integer bit mask in 0..63')
    return apply('fdtd.yee_pmc_boundary_3d', (field,),
                 ((3,),), 3, (3,),
                 dict(faces=mask), _numpy, backend, implementation)
