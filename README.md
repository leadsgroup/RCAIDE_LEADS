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
  <a href="https://pypi.org/project/RCAIDE-LEADS/"><img src="https://img.shields.io/pypi/v/RCAIDE-LEADS.svg" alt="PyPI version"></a>
  <a href="https://pypi.org/project/RCAIDE-LEADS/"><img src="https://img.shields.io/pypi/pyversions/RCAIDE-LEADS.svg" alt="Python versions"></a>
  <a href="https://pepy.tech/projects/rcaide-leads"><img src="https://static.pepy.tech/badge/rcaide-leads" alt="PyPI downloads"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-AGPL--3.0-blue.svg" alt="License: AGPL-3.0"></a>
</p>

<p align="center">
  <a href="https://www.docs.rcaide.leadsresearchgroup.com/install.html">Install</a> ·
  <a href="https://docs.rcaide.leadsresearchgroup.com/tutorials.html">Tutorials</a> ·
  <a href="https://www.docs.rcaide.leadsresearchgroup.com">Documentation</a> ·
  <a href="#citing-rcaide">Cite</a> ·
  <a href="https://github.com/leadsgroup/RCAIDE_LEADS/issues">Issues</a> ·
  <a href="https://github.com/leadsgroup/RCAIDE_LEADS/discussions">Discussions</a>
</p>

<p align="center">
  <img src="docs/source/_static/rcaide_bwb_turntable.gif" width="80%" alt="Hydrogen blended wing body from the Digital Hangar, drawn with RCAIDE's plot_3d_vehicle">
</p>

---

RCAIDE (pronounced "arcade") is a Python platform for aircraft design and analysis, from airliners and supersonic transports to eVTOL and hydrogen-powered aircraft. It couples a mission solver with a closed-loop powertrain network, so energy, thermal and mass effects of every component are carried through the whole flight. RCAIDE-LEADS is the fork of RCAIDE developed and maintained by the [Laboratory for Emerging Aircraft Design and Systems (LEADS)](https://www.leadsresearchgroup.com/) at the [University of Illinois Urbana-Champaign](https://aerospace.illinois.edu).

<p align="center">
  <a href="https://aerospace.illinois.edu"><img src="https://raw.githubusercontent.com/leadsgroup/RCAIDE_Website/main/assets/img/Illinois_logo_fullcolor_rgb.png" height="70"></a>
  &nbsp;&nbsp;&nbsp;&nbsp;
  <a href="https://www.leadsresearchgroup.com"><img src="https://raw.githubusercontent.com/leadsgroup/RCAIDE_Website/main/assets/img/LEADS_logo_1.png" height="70"></a>
</p>

## Contents

- [Installation](#installation)
- [Capabilities](#capabilities)
- [Digital Hangar](#digital-hangar)
- [How RCAIDE Works](#how-rcaide-works)
- [Validation](#validation)
- [Recent Additions](#recent-additions)
- [Roadmap](#roadmap)
- [Citing RCAIDE](#citing-rcaide)
- [Userbase](#userbase)
- [Contributing](#contributing)

## Installation

RCAIDE runs on Linux, macOS and Windows with Python 3.10 to 3.13. Install it in a virtual environment:

```bash
python -m pip install --upgrade pip    # pip 26 or newer is required
pip install RCAIDE-LEADS
```

An older pip fails with `ModuleNotFoundError: No module named 'RCAIDE.Input_Output'`; upgrading pip fixes it. The [installation guide](https://www.docs.rcaide.leadsresearchgroup.com/install.html) covers installing from source.

**Desktop GUI.** Install the GUI in the same environment as RCAIDE, otherwise it will not start and images will not load:

```bash
pip install RCAIDE-GUI
rcaide-gui
```

**First steps.** The [tutorials](https://docs.rcaide.leadsresearchgroup.com/tutorials.html) walk through complete studies (mission simulation, payload-range, field lengths, V-n diagrams, noise certification and planform optimization), and the [Digital Hangar](#digital-hangar) provides ready-to-fly vehicle models.

## Capabilities

Most disciplines offer several fidelity levels, so a study can start fast and add detail where it matters.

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

## Digital Hangar

The [Digital Hangar](Digital_Hangar/) holds 30 complete vehicle models, from the Cessna 172 and Boeing 787 to the Concorde, the NASA X-57, blended wing bodies and eVTOL configurations, many with OpenVSP and glTF geometry.

<table align="center">
  <tr>
    <td align="center" width="33%">
      <a href="Digital_Hangar/Blended_Wing_Body_Hydrogen/"><img src="Digital_Hangar/Blended_Wing_Body_Hydrogen/BWB_LH2.png" width="100%" alt="Hydrogen blended wing body"/></a><br/>
      <b>Hydrogen blended wing body</b>
    </td>
    <td align="center" width="33%">
      <a href="Digital_Hangar/ATR_72_All_Electric/"><img src="Digital_Hangar/ATR_72_All_Electric/ATR_72_all_electric.png" width="100%" alt="ATR 72 all-electric"/></a><br/>
      <b>ATR 72 all-electric</b>
    </td>
    <td align="center" width="33%">
      <a href="Digital_Hangar/Concorde/"><img src="Digital_Hangar/Concorde/Concorde.png" width="100%" alt="Concorde"/></a><br/>
      <b>Concorde</b>
    </td>
  </tr>
</table>

## How RCAIDE Works

### Code architecture

The package separates the simulation engine (`Framework`) from the physical world (`Library`). New components and methods go in the `Library`, and the `Framework` solves them without changes.

```mermaid
%%{init: {'flowchart': {'curve': 'basis', 'nodeSpacing': 38, 'rankSpacing': 52}}}%%
flowchart TB
    ROOT([RCAIDE-LEADS])

    ROOT --> RCAIDE_PKG[RCAIDE]
    ROOT --> VNV_PKG[VnV]

    RCAIDE_PKG --> FW[Framework]
    RCAIDE_PKG --> LIB[Library]

    FW --> AN[Analyses]
    FW --> CO[Core]
    FW --> EI[External Interfaces]
    FW --> MI[Mission]
    FW --> NE[Networks]
    FW --> OP[Optimization]

    LIB --> AT[Attributes]
    LIB --> CM[Components]
    LIB --> ME[Methods]
    LIB --> PL[Plots]

    VNV_PKG --> VA[Validation]
    VNV_PKG --> VE[Verification]
    VNV_PKG --> VH[Vehicles]

    style ROOT      fill:#0d6dc5,color:#fff,stroke:none
    style RCAIDE_PKG fill:#0284c7,color:#fff,stroke:none
    style VNV_PKG   fill:#0284c7,color:#fff,stroke:none
    style FW        fill:#059669,color:#fff,stroke:none
    style LIB       fill:#b45309,color:#fff,stroke:none
    style AN        fill:#6ee7b7,color:#064e3b,stroke:none
    style CO        fill:#6ee7b7,color:#064e3b,stroke:none
    style EI        fill:#6ee7b7,color:#064e3b,stroke:none
    style MI        fill:#6ee7b7,color:#064e3b,stroke:none
    style NE        fill:#6ee7b7,color:#064e3b,stroke:none
    style OP        fill:#6ee7b7,color:#064e3b,stroke:none
    style AT        fill:#fde68a,color:#78350f,stroke:none
    style CM        fill:#fde68a,color:#78350f,stroke:none
    style ME        fill:#fde68a,color:#78350f,stroke:none
    style PL        fill:#fde68a,color:#78350f,stroke:none
    style VA        fill:#c4b5fd,color:#3b0764,stroke:none
    style VE        fill:#c4b5fd,color:#3b0764,stroke:none
    style VH        fill:#c4b5fd,color:#3b0764,stroke:none
```

- **`Framework`** is the simulation engine. `Core` provides the data container and unit system, `Mission` and `Networks` solve the flight and the energy networks, `Analyses` holds the swappable discipline modules, `Optimization` sets up and solves design problems and `External_Interfaces` connects to OpenVSP, SU2 and GMSH.
- **`Library`** is the physical world. `Components` are the declarative parts (wings, fuselages, motors, batteries, tanks) that make up a `Vehicle`, `Attributes` stores materials and propellants, `Plots` visualizes results, and `Methods` implements the analyses in 12 groups: `Aeroacoustics`, `Aerodynamics`, `Aerostructures`, `Emissions`, `Gas_Dynamics`, `Geodesics`, `Geometry`, `Mass_Properties`, `Performance`, `Powertrain`, `Stability` and `Utilities`.
- **`VnV`** is the test suite. `Verification` checks numerical correctness, `Validation` compares with experimental and reference data, and `Vehicles` holds the test vehicles.

### Computational workflow

A study starts from the `Vehicle()` class, a container for the geometry, mass and propulsion of the aircraft, and follows five steps:

<p align="center">
  <img src="docs/source/_static/Figure_2.png" width="90%" alt="RCAIDE computational workflow">
</p>

1. **Vehicle setup:** geometry, propulsion architecture and mass properties.
2. **Configuration setup:** the configurations flown during the mission, such as takeoff with flaps deflected or descent with spoilers deployed.
3. **Analyses setup:** the disciplines evaluated during the flight, such as aerodynamics, stability, acoustics and emissions.
4. **Mission setup:** the segments and their operating conditions.
5. **Mission evaluation:** preprocessing checks the inputs, initialization assembles them into arrays, iteration solves the force, moment and energy balances, and post-processing runs decoupled analyses such as noise and emissions on the converged flight.

### Powertrain network solver

Many aircraft synthesis tools size the powertrain open-loop and leave out the losses of secondary components such as pumps, heat exchangers and cryogenic tanks. RCAIDE closes the energy balance across the electrical, thermal, mechanical, pneumatic and hydraulic domains at every solver iteration.

<p align="center">
  <img src="docs/source/_static/Figure_3b.png" width="75%" alt="RCAIDE powertrain network solver">
</p>

At each iteration the network solver:

1. computes the forces and moments of each propulsor from its throttle and the energy it consumes,
2. adds the power drawn by non-propulsive components such as pumps, APUs and avionics,
3. computes the energy flow through the distributors (fuel lines, electrical buses, coolant lines),
4. resolves the power across modulators by least squares, so architectures with several sources can be solved,
5. computes the losses in lines and modulators and updates the net power residual, and
6. updates the state of each energy source (fuel mass, battery state of charge, thermal state).

The net power residual goes back either to the mission solver (simpler architectures) or to a nested solver (complex or cryogenic systems).

## Validation

RCAIDE's methods are validated against experiments and high-fidelity simulation. The NASA Common Research Model, tested in the National Transonic Facility at NASA Langley, is the main aerodynamic benchmark.

<p align="center">
  <img src="docs/source/_static/NASA_CRM.jpg" width="50%" alt="NASA Common Research Model in the National Transonic Facility">
</p>

Lift, drag and pitching moment from the vortex lattice method and the drag buildup, compared with the NTF data and USM3D CFD at a Mach number of 0.85:

<p align="center">
  <img src="docs/source/_static/Figure_4a.png" width="30%" alt="Lift coefficient versus angle of attack">
  &nbsp;
  <img src="docs/source/_static/Figure_4b.png" width="30%" alt="Drag coefficient versus angle of attack">
  &nbsp;
  <img src="docs/source/_static/Figure_4c.png" width="30%" alt="Pitching moment coefficient versus angle of attack">
</p>

RCAIDE reaches R² = 0.96 for lift and R² = 0.94 for drag against the measurements, close to CFD at a small fraction of the cost. Validation of weights, stability derivatives, propulsion components and emissions is documented in the [RCAIDE paper](https://doi.org/10.1016/j.ast.2026.112328) and in [VnV](VnV/).

## Recent Additions

Merged into `develop` since August 2026:

- **Energy networks:** network refactor ([#288](https://github.com/leadsgroup/RCAIDE_LEADS/pull/288)), cryogenic tanks with real-gas ullage, para-hydrogen tables and a heater solve ([#292](https://github.com/leadsgroup/RCAIDE_LEADS/pull/292), [#375](https://github.com/leadsgroup/RCAIDE_LEADS/pull/375), [#379](https://github.com/leadsgroup/RCAIDE_LEADS/pull/379)), and inverters in place of speed controllers with components fed from two buses ([#382](https://github.com/leadsgroup/RCAIDE_LEADS/pull/382))
- **Aero-propulsive coupling:** wing-on-rotor and rotor-on-wing interaction ([#312](https://github.com/leadsgroup/RCAIDE_LEADS/pull/312), [#313](https://github.com/leadsgroup/RCAIDE_LEADS/pull/313), [#322](https://github.com/leadsgroup/RCAIDE_LEADS/pull/322))
- **Aerostructures:** static aerostructural analysis and wing sizing, and missions flown with the flexible wing through exact coupling or a reduced-order model ([#362](https://github.com/leadsgroup/RCAIDE_LEADS/pull/362), [#381](https://github.com/leadsgroup/RCAIDE_LEADS/pull/381))
- **Optimization:** design problems on `Design_Problem` and a double-precision vortex lattice ([#377](https://github.com/leadsgroup/RCAIDE_LEADS/pull/377))
- **Aerodynamics and control:** control surface refactor and deflection by rigid rotation about the hinge ([#289](https://github.com/leadsgroup/RCAIDE_LEADS/pull/289), [#302](https://github.com/leadsgroup/RCAIDE_LEADS/pull/302)), Trefftz-plane induced drag ([#376](https://github.com/leadsgroup/RCAIDE_LEADS/pull/376))
- **Solver:** solver robustness, one preallocated buffer per segment and new propulsion surrogates ([#290](https://github.com/leadsgroup/RCAIDE_LEADS/pull/290), [#331](https://github.com/leadsgroup/RCAIDE_LEADS/pull/331), [#295](https://github.com/leadsgroup/RCAIDE_LEADS/pull/295))
- **Noise and cabins:** semi-empirical noise models, Part 36 certification fixes and EASA validation ([#374](https://github.com/leadsgroup/RCAIDE_LEADS/pull/374)), typed cabin exits ([#372](https://github.com/leadsgroup/RCAIDE_LEADS/pull/372))

## Roadmap

<details>
<summary><strong>Planned capabilities</strong> (click to expand)</summary>

**Solver and numerical methods**
- [ ] **Just-in-time compilation and automatic differentiation:** JAX backends with exact gradients through the solvers and optimizers (in progress on the `develop-jax` branch)
- [ ] **Static type checking:** type annotations and array shape validation across the codebase
- [ ] **Time-marching solver:** an ODE integration option for continuous-state problems such as flight control design and hardware co-simulation

**Aerodynamics, structures and rotorcraft**
- [ ] **Aeroelastic stability:** flutter and dynamic aeroelastic analysis on top of the new aerostructures
- [ ] **Rotorcraft:** blade-vortex interaction and a joint rotor-on-rotor solve

**Propulsion and vehicle systems**
- [ ] **Electrochemical battery models:** physics-based electrochemical and thermal models with state-of-health and internal resistance evolution
- [ ] **3D SPI2 integration:** geometry-aware layout and routing of fuel lines, coolant lines and electrical buses with their weight and drag penalties

**Vehicle-level analysis**
- [ ] **6-DOF eVTOL trim:** robust trim for multirotors with independent rotor speeds, tilt angles and blade pitch
- [ ] **Reliability and fault analysis:** component faults and fault trees for safety and certification studies (split power feeds are the first step)

**Artificial intelligence and design automation**
- [ ] **Machine learning:** surrogate models from mission data, generative design and assisted setup and post-processing

**External interfaces**
- [ ] **High-fidelity CFD:** automated meshing, adjoint sensitivities and tighter coupling of SU2 to the mission solver

</details>

## Citing RCAIDE

If you use RCAIDE in your research, please cite:

> Clarke, Matthew A., et al. "RCAIDE: A Multidisciplinary Analysis Toolbox for Aircraft Design and Flight Simulation." *Aerospace Science and Technology* (2026): 112328.

```bibtex
@article{clarke2026rcaide,
  title   = {RCAIDE: A Multidisciplinary Analysis Toolbox for Aircraft Design and Flight Simulation},
  author  = {Clarke, Matthew A. and others},
  journal = {Aerospace Science and Technology},
  pages   = {112328},
  year    = {2026}
}
```

## Userbase

RCAIDE is used across industry, government and academia, including:

- **Industry and government:** NASA, Boeing, AFRL, Embraer, Joby, Vahana, Argonne National Laboratory, Bombardier, Raytheon, BAE and Google
- **Academia:** MIT, Purdue, Embry-Riddle, Carnegie Mellon, Princeton, Virginia Tech, Georgia Tech, Michigan, Stanford, Cranfield, the University of Sydney, TU Delft, IIT, the University of Toronto, Concordia and ISAE

<p align="center">
  <a href="https://pepy.tech/projects/rcaide-leads"><img src="https://static.pepy.tech/badge/rcaide-leads/month" alt="Downloads per month"></a>
  &nbsp;&nbsp;
  <a href="https://pepy.tech/projects/rcaide-leads"><img src="https://static.pepy.tech/badge/rcaide-leads" alt="Total downloads"></a>
</p>

<p align="center">
  <img src="docs/source/_static/rcaide_downloads_over_time.png" width="80%" alt="Cumulative RCAIDE-LEADS PyPI downloads over time">
</p>

<p align="center">
  <img src="docs/source/_static/rcaide_leads_downloads_map.png" width="100%" alt="RCAIDE-LEADS PyPI downloads by country">
</p>

## Contributing

RCAIDE is the main open-source tool of the LEADS group, led by Prof. Matthew Clarke in the Department of Aerospace Engineering at the University of Illinois Urbana-Champaign. The group designs, analyzes and optimizes emerging aircraft, including hybrid-electric, all-electric and hydrogen-powered vehicles.

To add methods, write documentation or fix bugs, read the [contributing guidelines](https://www.docs.rcaide.leadsresearchgroup.com/contributing.html) and open a [pull request](https://github.com/leadsgroup/RCAIDE_LEADS/pulls). Report problems and request features in [Issues](https://github.com/leadsgroup/RCAIDE_LEADS/issues), and ask questions in [Discussions](https://github.com/leadsgroup/RCAIDE_LEADS/discussions).

RCAIDE is released under the [GNU Affero General Public License v3.0](LICENSE).
