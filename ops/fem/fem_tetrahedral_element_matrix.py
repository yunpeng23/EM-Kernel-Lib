"""Kᵉᵢⱼ=coefficient·volume·∇Nᵢ·∇Nⱼ，输入物理坐标 P1 形函数梯度、正体积及标量系数，输出每元 4×4 刚度。 不组装全局矩阵，不含矢量边元。"""
import numpy as np

from .._basic import apply


def _numpy(grad, volume, coefficient):
    return np.einsum('ikn,jkn->ijn', grad, grad)*(volume*coefficient)


def fem_tetrahedral_element_matrix(grad, volume, coefficient, *, backend=None, implementation='default'):
    return apply('fem.fem_tetrahedral_element_matrix', (grad, volume, coefficient,),
                 ((4, 3), (), ()), 1, (4, 4),
                 dict(), _numpy, backend, implementation)
