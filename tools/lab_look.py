"""A light maple and plaster workroom for the existing dual-robot recording."""
import xml.etree.ElementTree as ET

import numpy as np

from factory_look import compile_textured_model, pickup_surface, surface_textures, xml_values


def decoration(parent, name, pos, size, material, shape='box', **attrs):
    ET.SubElement(parent, 'geom', name=f'lab_{name}', type=shape, pos=xml_values(pos),
                  size=xml_values(size), material=f'lab_{material}', contype='0',
                  conaffinity='0', mass='0', **attrs)


def lab_surfaces():
    textures = dict(surface_textures())

    def tint(source, color, contrast):
        pixels = textures[source].astype(float)
        shade = pixels - np.mean(pixels, axis=(0, 1))
        return np.clip(color + contrast * shade, 0, 255).astype(np.uint8)

    yield 'floor', tint('concrete', [151, 143, 130], .78), '1 1', '.09'
    yield 'plaster', tint('concrete', [187, 184, 174], .37), '.8 .8', '.02'
    yield 'maple', tint('wood', [183, 148, 108], .72), '1 1', '.16'
    yield 'counter', tint('concrete', [199, 192, 179], .31), '2 2', '.15'
    yield 'steel', tint('steel', [134, 139, 138], .68), '2 2', '.30'


def room(world):
    for wall, pos, size in (
        ('back', (0, 4.8, 1.8), (4.65, .08, 1.8)),
        ('front', (0, -3.8, 1.8), (4.65, .08, 1.8)),
        ('left', (-4.65, .5, 1.8), (.08, 4.3, 1.8)),
        ('right', (4.65, .5, 1.8), (.08, 4.3, 1.8)),
    ):
        decoration(world, f'wall_{wall}', pos, size, 'plaster')
        decoration(world, f'skirting_{wall}', (*pos[:2], .07),
                   (size[0] + .018, size[1] + .018, .07), 'trim')

    # Frosted windows frame the room with a restrained, cool daylight color.
    for i, x in enumerate((-2.25, -1.07, .11, 1.29)):
        decoration(world, f'window_frame_{i}', (x, 4.69, 2.33), (.60, .045, .60), 'frame')
        decoration(world, f'window_{i}', (x, 4.636, 2.33), (.566, .014, .563), 'glass')
        decoration(world, f'window_rail_{i}', (x, 4.615, 2.05), (.565, .016, .012), 'frame')
    decoration(world, 'back_sill', (-.48, 4.58, 1.73), (2.39, .125, .024), 'counter')
    for i, y in enumerate((-1.95, -.77, .41, 1.59)):
        decoration(world, f'side_frame_{i}', (4.53, y, 2.27), (.045, .60, .61), 'frame')
        decoration(world, f'side_glass_{i}', (4.475, y, 2.27), (.013, .567, .574), 'glass')
        decoration(world, f'side_rail_{i}', (4.456, y, 1.99), (.015, .565, .012), 'frame')
    decoration(world, 'side_sill', (4.41, -.18, 1.65), (.13, 2.39, .024), 'counter')
    for i, y in enumerate((-.29, .89, 2.07)):
        decoration(world, f'left_frame_{i}', (-4.53, y, 2.31), (.045, .60, .59), 'frame')
        decoration(world, f'left_glass_{i}', (-4.475, y, 2.31), (.013, .567, .554), 'glass')
    decoration(world, 'left_sill', (-4.42, .89, 1.71), (.11, 1.80, .022), 'counter')
    for i, x in enumerate((-2.48, -1.53, -.58)):
        decoration(world, f'front_panel_{i}', (x, -3.684, 1.58), (.45, .028, .56), 'panel')
    decoration(world, 'front_rail', (-1.53, -3.637, 1.015), (1.42, .025, .013), 'counter')

    # Expansion seams give the matte floor a sense of scale without a grid.
    for i, y in enumerate((-2.35, 3.27)):
        decoration(world, f'floor_joint_{i}', (0, y, .0005), (4.52, .004, .0005), 'seam')
    decoration(world, 'floor_joint_side', (2.54, .5, .0005), (.004, 4.15, .0005), 'seam')


def cabinet_bank(world, name, origin, width, side=False):
    origin = np.asarray(origin)

    def part(tag, pos, size, material):
        if side:
            x, y, z = pos
            pos = [y, -x, z]
            size = [size[1], size[0], size[2]]
        decoration(world, f'{name}_{tag}', origin + pos, size, material)

    part('base', (0, 0, .06), (width / 2 - .04, .24, .06), 'frame')
    part('carcass', (0, 0, .46), (width / 2, .258, .38), 'maple')
    part('top', (0, -.012, .865), (width / 2 + .025, .293, .025), 'counter')
    doors = round(width / .48)
    gap = width / doors
    for i in range(doors):
        x = -width / 2 + (i + .5) * gap
        part(f'door_{i}', (x, -.272, .465), (gap / 2 - .005, .014, .347), 'maple')
        part(f'pull_{i}', (x, -.294, .728), (.052, .010, .007), 'steel')


def fixtures(root, world):
    # Small tapered aluminum shades with opal diffusers.
    count = 24
    vertices = []
    for radius, z in ((.21, 0.), (.077, .145)):
        for angle in np.arange(count) * (2 * np.pi / count):
            vertices.extend((radius * np.cos(angle), radius * np.sin(angle), z))
    ET.SubElement(root.find('asset'), 'mesh', name='lab_pendant_shade', vertex=xml_values(vertices))
    for i, (x, y) in enumerate(((-1.34, .20), (.70, .20), (-1.34, 2.75), (.70, 2.75))):
        decoration(world, f'shade_{i}', (x, y, 2.73), (0, 0, 0), 'shade',
                   shape='mesh', mesh='lab_pendant_shade')
        decoration(world, f'stem_{i}', (x, y, 3.18), (.009, .31), 'frame', shape='cylinder')
        decoration(world, f'opals_{i}', (x, y, 2.726), (.186, .007), 'opal', shape='cylinder')


def workcell(world):
    pickup = world.find("./body[@name='tabletop']")
    receiving = world.find("./body[@name='destination_table']")
    tops = [pickup_surface(pickup), receiving.find("./geom[@name='destination_table_geom']")]
    top_names = {geom.get('name') for geom in tops}
    for geom in world.iter('geom'):
        name = geom.get('name', '')
        if name == 'floor':
            material = 'floor'
        elif name in top_names:
            material = 'counter'
        elif name.startswith('rack_level_'):
            material = 'steel'
        elif name.startswith(('rack_post_', 'tabletop_leg_', 'destination_tabletop_leg_', 'tabletop_riser_')):
            material = 'frame'
        else:
            continue
        geom.set('material', f'lab_{material}')
        geom.attrib.pop('rgba', None)
    for table, top in zip((pickup, receiving), tops):
        center = np.fromstring(top.get('pos', '0 0 0'), sep=' ')
        depth, length, thickness = np.fromstring(top.get('size'), sep=' ')
        for side in (-1, 1):
            apron_center = center + [side * (depth - .018), 0, -thickness - .026]
            decoration(table, f"{table.get('name')}_apron_{side}", apron_center,
                       (.013, length - .018, .022), 'maple')


def lighting(root, world):
    for light in world.findall('light'):
        world.remove(light)
    visual = root.find('visual')
    visual.find('headlight').attrib.update(ambient='.39 .38 .36', diffuse='.12 .12 .12',
                                          specular='.05 .05 .05')
    shadow_map = visual.find('map')
    if shadow_map is None:
        shadow_map = ET.SubElement(visual, 'map')
    shadow_map.set('shadowclip', '.30')
    sky = root.find("./asset/texture[@type='skybox']")
    sky.set('rgb1', '.85 .86 .86')
    sky.set('rgb2', '.85 .86 .86')
    for name, position, direction, diffuse, specular, shadow in (
        ('overhead', '-.65 .35 2.59', '-.42 .55 -3.4', '.29 .27 .24', '.21 .20 .18', 'true'),
        ('window_fill', '3.4 1.2 2.8', '-3 -.6 -2.2', '.31 .34 .36', '.17 .20 .22', 'false'),
        ('rear_fill', '.55 -2.7 2.2', '-.55 2.7 -.48', '.25 .26 .26', '.09 .09 .09', 'false'),
        ('room_bounce', '-.9 4 2.6', '.9 -2 -2.6', '.21 .20 .18', '.08 .08 .07', 'false'),
    ):
        ET.SubElement(world, 'light', name=f'lab_{name}', directional='true', pos=position,
                      dir=direction, diffuse=diffuse, specular=specular, castshadow=shadow)


def load_lab_model(scene):
    root = ET.parse(scene).getroot()
    world, assets = root.find('worldbody'), root.find('asset')
    materials = {
        'trim': ('.54 .53 .50 1', '.09', '0'),
        'frame': ('.29 .31 .31 1', '.25', '0'),
        'seam': ('.41 .40 .36 1', '.03', '0'),
        'glass': ('.80 .84 .85 1', '.08', '.36'),
        'panel': ('.73 .74 .70 1', '.08', '.04'),
        'shade': ('.65 .66 .63 1', '.25', '0'),
        'opal': ('.93 .92 .87 1', '0', '.82'),
        'box': ('.42 .47 .44 1', '.13', '0'),
    }
    for name, (rgba, specular, emission) in materials.items():
        ET.SubElement(assets, 'material', name=f'lab_{name}', rgba=rgba, specular=specular,
                      emission=emission, shininess='.3')
    room(world)
    cabinet_bank(world, 'back_storage', (-.66, 4.37, 0), 3.54)
    cabinet_bank(world, 'side_storage', (4.23, .42, 0), 2.93, side=True)
    for name, x, y, size in (
        ('tote_left', -1.82, 4.34, (.14, .12, .09)),
        ('tote_right', .68, 4.27, (.11, .15, .07)),
        ('tote_side', 4.20, -.59, (.12, .15, .09)),
    ):
        decoration(world, name, (x, y, .891 + size[2]), size, 'box')
        decoration(world, f'{name}_lid', (x, y, .89 + 2 * size[2]), (size[0] + .009, size[1] + .009, .009), 'frame')
    fixtures(root, world)
    workcell(world)
    lighting(root, world)
    return compile_textured_model(root, 'lab', lab_surfaces())
