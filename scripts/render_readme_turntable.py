# Turntable GIF of a Digital Hangar aircraft for the RCAIDE README, drawn with RCAIDE's own plot_3d_vehicle.
# Usage: python scripts/render_readme_turntable.py . 120 docs/source/_static/rcaide_bwb_turntable.gif
import importlib.util
import os
import subprocess
import sys
import tempfile
from copy import deepcopy

import numpy as np

root, n_frames, out = os.path.abspath(sys.argv[1]), int(sys.argv[2]), os.path.abspath(sys.argv[3])

# frames go to a temporary folder, only the GIF is kept
frames_dir = tempfile.mkdtemp()

# the website colors, so the README and the site look the same
NAVY_TOP    = '#16284f'
NAVY_BOTTOM = '#070d1f'
AIRFRAME    = '#c9d6ea'
TANK        = '#f59e2c'
BATTERY     = '#38bdf8'
ENGINE      = '#94a3b8'

# load the hydrogen BWB from the Digital Hangar, running from its own folder
folder = os.path.join(root, 'Digital_Hangar', 'Blended_Wing_Body_Hydrogen')
os.chdir(folder)
sys.path.insert(0, folder)
spec   = importlib.util.spec_from_file_location('BWB_Hydrogen', os.path.join(folder, 'BWB_Hydrogen.py'))
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
vehicle = deepcopy(module.vehicle_setup())

import pyvista as pv
pv.OFF_SCREEN = True
import RCAIDE
p3d = sys.modules['RCAIDE.Library.Plots.Geometry.plot_3d_vehicle']
p = p3d.plot_3d_vehicle(vehicle, save_figure=False, show_figure=False,
                        wing_color=AIRFRAME, fuselage_color=AIRFRAME, nacelle_color=AIRFRAME, cabin_color=AIRFRAME,
                        propulsor_color=ENGINE, fuel_tank_color=TANK, battery_color=BATTERY, systems_color='#334155',
                        cargo_bay_color='#a5b4fc', rotor_color='#e2e8f0', landing_gear_opacity=0.0,
                        wing_opacity=0.25, fuselage_opacity=0.25, cabin_opacity=0.08, nacelle_opacity=0.3,
                        fuel_tank_opacity=0.95, lopa_opacity=0.3, cargo_bay_opacity=0.1, systems_opacity=0.9,
                        propulsor_opacity=0.9)

p.window_size = (900, 560)
p.set_background(NAVY_BOTTOM, top=NAVY_TOP)
p.enable_anti_aliasing('ssaa')
b      = p.bounds
center = np.array([(b[0] + b[1])/2, (b[2] + b[3])/2, (b[4] + b[5])/2])
extent = max(b[1] - b[0], b[3] - b[2], b[5] - b[4])

# one orbit about the vertical axis, 25 deg above the horizon
elevation = np.radians(25)
for i, azimuth in enumerate(np.linspace(0, 2*np.pi, n_frames, endpoint=False)):
    view = np.array([np.cos(azimuth)*np.cos(elevation), np.sin(azimuth)*np.cos(elevation), np.sin(elevation)])
    p.camera.position    = tuple(center + 1.55*extent*view)
    p.camera.focal_point = tuple(center)
    p.camera.up          = (0, 0, 1)
    p.camera.view_angle  = 30
    p.render()
    p.screenshot(os.path.join(frames_dir, 'frame_%03d.png' % i))
print('frames written', n_frames)

# GIF through a palette built from the frames, which keeps the gradient background clean
fps = 20
palette = os.path.join(frames_dir, 'palette.png')
subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', str(fps), '-i', os.path.join(frames_dir, 'frame_%03d.png'),
                '-vf', 'scale=720:-1:flags=lanczos,palettegen=stats_mode=diff', palette], check=True)
subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', str(fps), '-i', os.path.join(frames_dir, 'frame_%03d.png'),
                '-i', palette, '-lavfi', 'scale=720:-1:flags=lanczos[x];[x][1:v]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle',
                '-loop', '0', out], check=True)
print('wrote', out, '%.1f MB' % (os.path.getsize(out)/1e6))
