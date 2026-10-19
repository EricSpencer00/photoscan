"""Quantise measured face colours to Minecraft blocks in CIELAB.

The palette holds approximate mean texture colours (vanilla 1.21 textures) of
opaque full blocks that read as building materials, so Chunky renders them.
Colour from photos includes lighting, so values are white-balanced against the
photo set's median façade colour first if requested (``normalise``).
"""
from __future__ import annotations

import numpy as np

PALETTE = {
    'minecraft:stone_bricks': (122, 121, 122), 'minecraft:stone': (126, 126, 126),
    'minecraft:smooth_stone': (159, 159, 159), 'minecraft:andesite': (136, 136, 137),
    'minecraft:polished_andesite': (132, 135, 134), 'minecraft:diorite': (189, 188, 189),
    'minecraft:polished_diorite': (193, 193, 195), 'minecraft:cobblestone': (128, 127, 128),
    'minecraft:deepslate_bricks': (71, 71, 71), 'minecraft:polished_blackstone_bricks': (48, 42, 49),
    'minecraft:sandstone': (216, 203, 155), 'minecraft:smooth_sandstone': (223, 214, 170),
    'minecraft:cut_sandstone': (217, 206, 159), 'minecraft:end_stone_bricks': (218, 224, 162),
    'minecraft:bricks': (150, 97, 83), 'minecraft:mud_bricks': (137, 104, 79),
    'minecraft:granite': (149, 103, 86), 'minecraft:polished_granite': (154, 107, 89),
    'minecraft:terracotta': (152, 94, 68), 'minecraft:white_terracotta': (210, 178, 161),
    'minecraft:light_gray_terracotta': (135, 107, 98), 'minecraft:gray_terracotta': (58, 42, 36),
    'minecraft:brown_terracotta': (77, 51, 36), 'minecraft:yellow_terracotta': (186, 133, 35),
    'minecraft:orange_terracotta': (162, 84, 38), 'minecraft:red_terracotta': (143, 61, 47),
    'minecraft:white_concrete': (207, 213, 214), 'minecraft:light_gray_concrete': (125, 125, 115),
    'minecraft:gray_concrete': (55, 58, 62), 'minecraft:black_concrete': (8, 10, 15),
    'minecraft:brown_concrete': (96, 60, 32), 'minecraft:quartz_block': (236, 230, 223),
    'minecraft:smooth_quartz': (236, 230, 223), 'minecraft:calcite': (223, 224, 220),
    'minecraft:tuff': (108, 109, 103), 'minecraft:tuff_bricks': (98, 104, 96),
    'minecraft:prismarine_bricks': (99, 172, 158), 'minecraft:oxidized_copper': (82, 163, 133),
    'minecraft:copper_block': (192, 107, 79), 'minecraft:iron_block': (220, 220, 220),
    'minecraft:dark_oak_planks': (67, 43, 20), 'minecraft:spruce_planks': (115, 85, 49),
    'minecraft:oak_planks': (162, 131, 79),
}
GLASS = {'minecraft:black_stained_glass': (25, 25, 25), 'minecraft:gray_stained_glass': (76, 76, 76),
         'minecraft:light_blue_stained_glass': (102, 153, 216), 'minecraft:glass': (175, 213, 219)}


def srgb_to_lab(rgb):
    c = np.asarray(rgb, float) / 255
    c = np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)
    m = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    xyz = c @ m.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def quantise(rgb, palette=None, greyscale=None):
    """Nx3 sRGB -> (block names N, CIELAB distance N).

    ``greyscale`` (bool N) marks samples from B&W photos: only lightness is compared,
    so they never invent a hue.
    """
    palette = palette or PALETTE
    names = list(palette)
    lab_p = srgb_to_lab(np.array([palette[k] for k in names]))
    lab = srgb_to_lab(np.atleast_2d(rgb))
    d = np.linalg.norm(lab[:, None, :] - lab_p[None], axis=2)
    if greyscale is not None and np.any(greyscale):
        g = np.asarray(greyscale, bool)
        d[g] = np.abs(lab[g, None, 0] - lab_p[None, :, 0])
    i = d.argmin(1)
    return [names[j] for j in i], d[np.arange(len(i)), i]


def normalise(rgb, reference=(180, 170, 155)):
    """Grey-world style white balance: scale channels so the median matches ``reference``."""
    rgb = np.asarray(rgb, float)
    med = np.median(rgb, axis=0).clip(1)
    return (rgb * (np.asarray(reference) / med)).clip(0, 255)
