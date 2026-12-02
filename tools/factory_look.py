"""Materials, lights, and set dressing for read-only dual-robot playback."""
from pathlib import Path
import tempfile
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

def write_png(path, pixels):
    import struct
    import zlib
    def chunk(kind, payload):
        checksum = zlib.crc32(kind + payload) & 0xffffffff
        return struct.pack('!I', len(payload)) + kind + payload + struct.pack('!I', checksum)
    height, width, _ = pixels.shape
    scanlines = b''.join(b'\0' + row.tobytes() for row in pixels)
    path.write_bytes(b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('!2I5B', width, height, 8, 2, 0, 0, 0))
                     + chunk(b'IDAT', zlib.compress(scanlines)) + chunk(b'IEND', b''))


def xml_values(values):
    return ' '.join(f'{value:g}' for value in values)


def tile_noise(rng, size, cells):
    grid = rng.normal(size=(cells, cells))
    sample = np.arange(size) * cells / size
    start = sample.astype(int)
    finish = (start + 1) % cells
    blend = sample - start
    blend = blend**2 * (3 - 2 * blend)
    columns = grid[:, start] * (1 - blend) + grid[:, finish] * blend
    return columns[start] * (1 - blend[:, None]) + columns[finish] * blend[:, None]


def surface_textures():
    """Make repeatable matte concrete, wood grain, and finely brushed steel."""
    size = 384
    rng = np.random.default_rng(509)
    y, x = np.mgrid[0:size, 0:size] * (2 * np.pi / size)
    noise = rng.normal(size=(size, size))
    concrete = 2.8 * tile_noise(rng, size, 5) + 2.2 * tile_noise(rng, size, 21) + 2.1 * noise
    grain_y = y + .08 * np.sin(2 * x) + .025 * np.cos(5 * x + 3 * y)
    wood = (4 * np.sin(13 * grain_y) + 3 * np.cos(29 * grain_y + 2 * x)
            + 2 * np.sin(49 * grain_y - x) + 2.1 * noise + 5 * np.sin(4 * y))
    steel = (1.4 * noise + 1.7 * rng.normal(size=(size, 1))
             + 1.8 * np.sin(11 * y) + 1.1 * np.sin(2 * x + 3 * y))
    for name, color, detail in (
        ('concrete', [117, 119, 117], concrete),
        ('wood', [146, 113, 81], wood),
        ('steel', [121, 128, 129], steel),
    ):
        pixels = np.clip(np.asarray(color) + detail[:, :, None], 0, 255).astype(np.uint8)
        yield name, pixels


def box(parent, name, pos, half_size, material):
    ET.SubElement(parent, 'geom', name=f'factory_{name}', type='box', material=f'factory_{material}',
                  pos=xml_values(pos), size=xml_values(half_size), contype='0', conaffinity='0',
                  mass='0')


def pickup_surface(table):
    surface = table.find("./geom[@name='lift_table_surface']")
    return table.find("./geom[@name='lift_table_geom']") if surface is None else surface


def dress_hall(world):
    for suffix, pos, size in (
        ('far', (0, 5.6, 2.3), (5.6, .08, 2.3)),
        ('near', (0, -4.45, 2.3), (5.6, .08, 2.3)),
        ('left', (-5.6, .55, 2.3), (.08, 5.1, 2.3)),
        ('right', (5.6, .55, 2.3), (.08, 5.1, 2.3)),
    ):
        box(world, f'wall_{suffix}', pos, size, 'wall')
        low_pos = (*pos[:2], .63)
        low_size = (size[0] + .02, size[1] + .02, .63)
        box(world, f'wall_base_{suffix}', low_pos, low_size, 'structure')
        box(world, f'wall_trim_{suffix}', (*pos[:2], 1.27), (*low_size[:2], .025), 'trim')

    for x in (-4.65, -2.32, 0., 2.32, 4.65):
        box(world, f'far_column_{x}', (x, 5.43, 2.28), (.075, .105, 2.28), 'structure')
        if x:
            for height in (2.78, 3.34):
                box(world, f'clerestory_{x}_{height}', (x + np.sign(x) * .33, 5.47, height),
                    (.46, .02, .235), 'glass')
            for z in (2.49, 3.06, 3.63):
                box(world, f'window_rail_{x}_{z}', (x + np.sign(x) * .33, 5.41, z),
                    (.49, .034, .022), 'structure')
    box(world, 'loading_door', (.66, 5.45, 1.28), (1.14, .046, 1.27), 'roller')
    for z in np.arange(.18, 2.54, .118):
        box(world, f'door_slats_{z:.3f}', (.66, 5.397, z), (1.12, .010, .012), 'roller_edge')

    for y in (-2.7, -.60, 1.54, 3.68):
        for side in (-1, 1):
            box(world, f'side_column_{side}_{y}', (side * 5.40, y, 2.25), (.11, .075, 2.25), 'structure')
            box(world, f'side_panel_{side}_{y}', (side * 5.49, y + .67, 3.05), (.035, .46, .34), 'glass')
        box(world, f'truss_{y}', (0, y, 3.99), (5.4, .053, .085), 'structure')
        box(world, f'light_housing_{y}', (-.25, y, 3.78), (.86, .076, .043), 'structure')
        box(world, f'diffuser_{y}', (-.25, y, 3.73), (.80, .052, .011), 'diffuser')
    for y in np.arange(-4.02, 5.48, .36):
        for side in (-1, 1):
            box(world, f'wall_rib_{side}_{y:.2f}', (side * 5.514, y, 2.82), (.013, .010, 1.49), 'trim')

    pickup = world.find("./body[@name='tabletop']")
    top = pickup_surface(pickup)
    pickup_edge = float(pickup.get('pos').split()[1]) + float(top.get('pos', '0 0 0').split()[1])
    pickup_edge -= float(top.get('size').split()[1])
    near, far = min(-.79, pickup_edge - .21), 3.29
    for x in (-2.05, 1.72):
        box(world, f'aisle_{x}', (x, (near + far) / 2., .0006), (.022, (far - near) / 2., .0006), 'safety')
    for y in (near, far):
        box(world, f'end_line_{y}', (-.165, y, .0006), (1.86, .022, .0006), 'safety')
    for x in (-3.27, 2.79):
        box(world, f'concrete_joint_{x}', (x, .55, .0003), (.009, 5.0, .0003), 'joint')
    for y in (-2.64, 3.74):
        box(world, f'cross_joint_{y}', (0, y, .0003), (5.5, .009, .0003), 'joint')


def dress_workcell(world):
    pickup = world.find("./body[@name='tabletop']")
    receiving = world.find("./body[@name='destination_table']")
    tops = (pickup_surface(pickup), receiving.find("./geom[@name='destination_table_geom']"))
    tabletop_names = {top.get('name') for top in tops}
    for geom in world.iter('geom'):
        name = geom.get('name', '')
        if name == 'floor':
            material = 'concrete'
        elif name in tabletop_names:
            material = 'wood'
        elif name.startswith('rack_level_'):
            material = 'steel'
        elif name.startswith(('rack_post_', 'tabletop_leg_', 'destination_tabletop_leg_')):
            material = 'structure'
        else:
            continue
        geom.set('material', f'factory_{material}')
        geom.attrib.pop('rgba', None)

    rack = world.find("./body[@name='storage_rack']")
    box(rack, 'rack_front_rail', (0, -.201, 1.021), (.62, .002, .007), 'safety')
    box(rack, 'rack_back_rail', (0, .201, 1.021), (.62, .002, .007), 'safety')
    for level in (.53, 1.78):
        box(rack, f'rack_front_trim_{level}', (0, -.201, level), (.62, .002, .006), 'structure')
        box(rack, f'rack_back_trim_{level}', (0, .201, level), (.62, .002, .006), 'structure')
    for body, top in zip((pickup, receiving), tops):
        body_name = body.get('name')
        center = np.fromstring(top.get('pos', '0 0 0'), sep=' ')
        depth, size, thickness = np.fromstring(top.get('size'), sep=' ')
        for side in (-1, 1):
            apron = center + [side * (depth - .015), 0, -thickness - .033]
            box(body, f'{body_name}_apron_{side}', apron,
                (.012, size - .02, .019), 'structure')


def light_hall(root, world):
    for lamp in world.findall('light'):
        world.remove(lamp)
    visual = root.find('visual')
    headlight = visual.find('headlight')
    headlight.attrib.update(ambient='.22 .22 .22', diffuse='.18 .18 .18', specular='.05 .05 .05')
    shadow_map = visual.find('map')
    if shadow_map is None:
        shadow_map = ET.SubElement(visual, 'map')
    # Concentrate shadow resolution on the workcell within the larger hall.
    shadow_map.set('shadowclip', '.27')
    for name, pos, direction, diffuse, shadow in (
        ('key', '-2.8 -1.7 4.4', '1.0 1.4 -4.8', '.65 .60 .52', 'true'),
        ('fill', '3.2 .5 3.2', '-3 .9 -3', '.34 .40 .43', 'false'),
        ('rim', '.3 4.9 3.8', '-.3 -2.7 -2.8', '.37 .40 .43', 'false'),
    ):
        ET.SubElement(world, 'light', name=f'factory_{name}', pos=pos, dir=direction,
                      directional='true', diffuse=diffuse, castshadow=shadow, specular='.26 .26 .26')


def compile_textured_model(root, prefix, surfaces):
    assets = root.find('asset')
    with tempfile.TemporaryDirectory(prefix=f'dual-{prefix}-materials-') as temp:
        for name, pixels, repeat, specular in surfaces:
            file = Path(temp) / f'{name}.png'
            write_png(file, pixels)
            material = f'{prefix}_{name}'
            ET.SubElement(assets, 'texture', name=material, type='2d', file=str(file))
            ET.SubElement(assets, 'material', name=material, texture=material, rgba='1 1 1 1',
                          texuniform='true', texrepeat=repeat, specular=specular,
                          shininess='.42', reflectance='0')
        return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))


def load_factory_model(scene):
    """Compile a separate render model while retaining the recorded state layout."""
    root = ET.parse(scene).getroot()
    world, assets = root.find('worldbody'), root.find('asset')
    materials = {
        'wall': ('.44 .47 .47 1', '.06', '.18', '.07'),
        'structure': ('.20 .24 .26 1', '.38', '.43', '0'),
        'trim': ('.56 .58 .54 1', '.16', '.30', '0'),
        'roller': ('.30 .35 .36 1', '.12', '.24', '0'),
        'roller_edge': ('.23 .27 .28 1', '.22', '.37', '0'),
        'glass': ('.55 .68 .73 1', '.32', '.50', '.21'),
        'diffuser': ('.89 .91 .91 1', '0', '0', '.74'),
        'safety': ('.64 .43 .12 1', '.10', '.23', '0'),
        'joint': ('.34 .35 .33 1', '.02', '.08', '0'),
    }
    for name, (rgba, specular, shininess, emission) in materials.items():
        ET.SubElement(assets, 'material', name=f'factory_{name}', rgba=rgba,
                      specular=specular, shininess=shininess, emission=emission)
    dress_workcell(world)
    dress_hall(world)
    light_hall(root, world)
    style = {'concrete': ('1 1', '.11'), 'wood': ('2 2', '.19'), 'steel': ('2 2', '.49')}
    return compile_textured_model(root, 'factory', ((name, pixels, *style[name])
                                                    for name, pixels in surface_textures()))
