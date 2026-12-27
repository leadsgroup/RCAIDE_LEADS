<p align="center">
  <img src="https://raw.githubusercontent.com/leadsgroup/RCAIDE_Website/main/assets/img/RCAIDE_Logo_No_Background.png" width="25%">
</p>

<h1 align="center">RCAIDE</h1>

<p align="center">
  <strong>Research Community Aerospace Interdisciplinary Design Environment</strong><br>
  Open-source multidisciplinary design, analysis and optimization of conventional and unconventional aircraft
</p>

<p align="center">
  <a href="https://github.com/leadsgroup/RCAIDE_LEADS/actions/workflows/CI.yml"><img src="https://github.com/leadsgroup/RCAIDE_LEADS/actions/workflows/CI.yml/badge.svg?branch=master" alt="CI"></a>
  <a href="https://github.com/leadsgroup/RCAIDE_LEADS/actions/workflows/sphinx_docs.yml"><img src="https://github.com/leadsgroup/RCAIDE_LEADS/actions/workflows/sphinx_docs.yml/badge.svg" alt="Documentation"></a>
  <a href="https://codecov.io/gh/leadsgroup/RCAIDE_LEADS"><img src="https://codecov.io/gh/leadsgroup/RCAIDE_LEADS/graph/badge.svg?token=WZOFW5EKWJ" alt="codecov"></a>
  <a href="https://pepy.tech/projects/rcaide-leads"><img src="https://static.pepy.tech/badge/rcaide-leads" alt="PyPI downloads"></a>
  <a href="https://github.com/leadsgroup/RCAIDE_LEADS/blob/master/LICENSE"><img src="https://img.shields.io/badge/license-AGPL--3.0-blue.svg" alt="License: AGPL-3.0"></a>
</p>

<p align="center">
  <img src="https://raw.githubusercontent.com/leadsgroup/RCAIDE_LEADS/master/docs/source/_static/rcaide_digital_hangar.gif" width="80%" alt="Aircraft of the RCAIDE Digital Hangar, each on a short turntable">
</p>

RCAIDE (pronounced "arcade") is a Python platform for aircraft design and analysis, from airliners and supersonic transports to eVTOL and hydrogen-powered aircraft. It couples a mission solver with a closed-loop powertrain network, so energy, thermal and mass effects of every component are carried through the whole flight. RCAIDE-LEADS is the fork of RCAIDE developed and maintained by the [Laboratory for Emerging Aircraft Design and Systems (LEADS)](https://www.leadsresearchgroup.com/) at the [University of Illinois Urbana-Champaign](https://aerospace.illinois.edu).

## Installation

RCAIDE runs on Linux, macOS and Windows with Python 3.10 to 3.13. Install it in a virtual environment:

```bash
python -m pip install --upgrade pip    # pip 26 or newer is required
pip install RCAIDE-LEADS
```

An older pip fails with `ModuleNotFoundError: No module named 'RCAIDE.Input_Output'`; upgrading pip fixes it. The [installation guide](https://www.docs.rcaide.leadsresearchgroup.com/install.html) covers installing from source.

The desktop GUI installs in the same environment as RCAIDE:

```bash
pip install RCAIDE-GUI
rcaide-gui
```

The [tutorials](https://docs.rcaide.leadsresearchgroup.com/tutorials.html) walk through complete studies, and the [Digital Hangar](https://github.com/leadsgroup/RCAIDE_LEADS/tree/master/Digital_Hangar) provides 30 ready-to-fly vehicle models.

## Capabilities

| Discipline | What is available |
|---|---|
| **Aerodynamics** | Vortex lattice method with surrogates, AVL interface, airfoil panel method with boundary layer, AERODAS post-stall model, compressibility and drag buildup, SU2 interface |
| **Aerostructures** | Static aerostructural analysis and sizing of wings, and missions flown with the flexible wing (exact coupling or a reduced-order model) |
| **Stability** | Longitudinal and lateral derivatives and dynamic flight modes |
| **Propulsion** | Turbofan, turbojet, turboprop, turboshaft, internal combustion engine, electric rotor (propeller, lift rotor, prop-rotor) and electric ducted fan propulsors, with rotor design and aero-propulsive coupling between rotors and wings |
| **Energy and power** | Fuel, electric, hybrid, fuel cell and hydrogen networks; battery packs and modules; PEM and reformer fuel cells; integral, non-integral, pressurized and cryogenic tanks; motors, generators, pumps, heaters and heat exchangers |
| **Aeroacoustics** | Frequency-domain rotor noise (harmonic and broadband), semi-empirical airframe, jet and turbofan noise, and A-weighted, PNL, EPNL and SEL metrics for Part 36 certification |
| **Emissions** | Emission index method and chemical reactor network |
| **Mission** | 48 segment types for climb, cruise, descent, ground, vertical flight, single-point and untrimmed analysis |
| **Performance** | Payload-range, V-n and load and trim diagrams, takeoff, balanced and landing field lengths, rate of climb, stall speed and constraint analysis |
| **Weights and balance** | Component weight buildup, center of gravity and moments of inertia |
| **Optimization** | Design problems solved with SciPy (SLSQP) or pyOptSparse (IPOPT) |
| **External interfaces** | OpenVSP geometry import and export, AVL, SU2 and GMSH |

## Validation

RCAIDE's methods are validated against experiments and high-fidelity simulation. Against the National Transonic Facility data for the NASA Common Research Model at a Mach number of 0.85, the vortex lattice method and drag buildup reach R² = 0.96 for lift and R² = 0.94 for drag. Validation of weights, stability derivatives, propulsion components and emissions is documented in the [RCAIDE paper](https://doi.org/10.1016/j.ast.2026.112328) and in the [VnV folder](https://github.com/leadsgroup/RCAIDE_LEADS/tree/master/VnV).

## Citing RCAIDE

If you use RCAIDE in your research, please cite:

> Clarke, Matthew A., et al. "RCAIDE: A Multidisciplinary Analysis Toolbox for Aircraft Design and Flight Simulation." *Aerospace Science and Technology* (2026): 112328.

```bibtex
@article{clarke2026rcaide,
  title   = {RCAIDE: A Multidisciplinary Analysis Toolbox for Aircraft Design and Flight Simulation},
  author  = {Clarke, Matthew A. and others},
  journal = {Aerospace Science and Technology},
  volume  = {177},
  pages   = {112328},
  year    = {2026},
  doi     = {10.1016/j.ast.2026.112328}
}
```

## Links

- [Documentation](https://www.docs.rcaide.leadsresearchgroup.com)
- [Tutorials](https://docs.rcaide.leadsresearchgroup.com/tutorials.html)
- [GitHub repository](https://github.com/leadsgroup/RCAIDE_LEADS)
- [Contributing guidelines](https://www.docs.rcaide.leadsresearchgroup.com/contributing.html)
- [Issues](https://github.com/leadsgroup/RCAIDE_LEADS/issues) and [Discussions](https://github.com/leadsgroup/RCAIDE_LEADS/discussions)

RCAIDE is released under the GNU Affero General Public License v3.0.
