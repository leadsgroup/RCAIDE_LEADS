# RCAIDE/Framework/Analyses/Aerostructures/Finite_Element_Analysis.py
#
# Created:  Mar 2026, S. Sharma
# Modified: Jul 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
from RCAIDE.Framework.Core                                         import Data
from RCAIDE.Framework.Analyses                                     import Process
from .Aerostructures                                               import Aerostructures
from RCAIDE.Library.Methods.Aerodynamics.Vortex_Lattice_Method.control_surface_registry import CONTROL_SURFACE_TYPES
from RCAIDE.Library.Methods.Aerostructures.Finite_Element_Analysis import (
    evaluate_surrogate,
    evaluate_no_surrogate,
    evaluate_reduced_order_model,
    build_FEA_surrogates,
    build_static_aeroelastic_model,
    wing_structure_layout,
)

# package imports
import numpy as np

# ----------------------------------------------------------------------------------------------------------------------
#  Finite_Element_Analysis
# ----------------------------------------------------------------------------------------------------------------------
class Finite_Element_Analysis(Aerostructures):
    """Aerostructural analysis of the wings with the vortex lattice method and a beam finite element model of
    each wingbox.

    Settings:
    use_reduced_order_model True: the static aeroelastic model of build_static_aeroelastic_model, built once for
                            each vehicle configuration and solved at each control point with its dynamic pressure,
                            angle of attack, gravity and the fuel in each tank
    use_surrogate           without the reduced-order model, True: trained once over an angle of attack and Mach
                            grid at initialization, then interpolated at each control point; False: the vortex
                            lattice and the beam solved at every control point
    aeroelastic_coupling    'decoupled' or 'coupled' (see Aerostructures)
    reduced_order_model     mach_numbers, angles_of_attack and number_of_stations of the reduced-order model;
                            with mach_numbers None, the subsonic Mach numbers of the aerodynamics training are used.
                            trim_to_mission_lift: solve at the angle of attack at which the deformed main wing
                            carries the mission lift; attitude_load_factor: inertial load factor cos(gamma + alpha)
                            (see evaluate_reduced_order_model). When the mission flies the flexible wing ('coupled'
                            with use_flexible_wing_aerodynamics), the model is solved at the mission's angle of
                            attack and its lift, induced drag and pitching moment increments enter the aerodynamics,
                            so the mission trims the flexible aircraft and trim_to_mission_lift does not apply
    """

    def __defaults__(self):
        self.tag = 'Finite_Element_Analysis'

        # Process
        self.process                      = Process()
        self.process.compute              = Process()
        self.process.compute.structural   = None   # wired in initialize()

        # --- Settings (inherited: discretization=400, load_factor=1.0) ---
        self.settings.use_surrogate                          = True
        self.settings.use_reduced_order_model                = False
        self.settings.reduced_order_model                    = Data()
        self.settings.reduced_order_model.mach_numbers       = None
        self.settings.reduced_order_model.angles_of_attack   = np.linspace(-8.0, 12.0, 6) * np.pi / 180
        self.settings.reduced_order_model.number_of_stations = 16
        self.settings.reduced_order_model.trim_to_mission_lift = True
        self.settings.reduced_order_model.attitude_load_factor = True
        self.static_aeroelastic_model                        = None
        self.structure_layouts                               = None

        # --- Training data (populated by copy_structural_training from VLM) ---
        self.training                     = Data()
        self.training.Mach                = None
        self.training.subsonic            = None
        self.training.supersonic          = None
        self.training.transonic           = None

        # --- Surrogate containers ---
        self.surrogates                   = Data()

        # --- Mach blending thresholds used by evaluate_surrogate ---
        self.hsub_min                     = 0.85
        self.hsub_max                     = 0.95
        self.hsup_min                     = 1.05
        self.hsup_max                     = 1.15

    # ------------------------------------------------------------------------------------------------------------------
    def initialize(self, vehicle, aerodynamics=None):
        """Builds the reduced-order model or the surrogate, as the settings select.

        Args:
            vehicle      : RCAIDE vehicle, with its geometry preprocessed
            aerodynamics : initialized vortex lattice analysis. The surrogate copies the structural data of its
                           training (trained with the aerostructures analysis), and the reduced-order model uses its
                           settings and training Mach numbers.
        """
        # the exact flexible wing re-solves the vortex lattice and the beams at every condition, so neither analysis
        # uses its surrogate
        settings = self.settings
        self.structure_layouts = None
        if settings.aeroelastic_coupling == 'coupled' and settings.use_flexible_wing_aerodynamics and not settings.use_reduced_order_model:
            settings.use_surrogate = False
            if aerodynamics is not None and aerodynamics.settings.use_surrogate:
                aerodynamics.settings.use_surrogate = False
                aerodynamics.initialize(vehicle)

        if self.settings.use_reduced_order_model:
            if aerodynamics is None:
                raise RuntimeError("The reduced-order model needs the vortex lattice analysis: call initialize(vehicle, aerodynamics).")
            rom          = self.settings.reduced_order_model
            mach_numbers = rom.mach_numbers
            if mach_numbers is None:
                mach_numbers = aerodynamics.training.Mach[aerodynamics.training.Mach < 1.0]
            print("\n Building the static aeroelastic reduced-order model ...")
            self.static_aeroelastic_model   = build_static_aeroelastic_model(vehicle, aerodynamics.settings, self.settings, np.sort(mach_numbers),
                                                                             angles_of_attack=rom.angles_of_attack,
                                                                             number_of_stations=rom.number_of_stations)
            self.process.compute.structural = evaluate_reduced_order_model
        elif self.settings.use_surrogate:
            if aerodynamics is not None and self.has_structural_training_data(aerodynamics):
                # Reuse the structural data that train_VLM_surrogates already computed
                self.copy_structural_training(aerodynamics)
                print("\n Aerostructural surrogate data copied from VLM training.")

            else:
                raise RuntimeError(
                    "FEA surrogate requires structural training data. "
                    "Call vlm.initialize(vehicle, fea) before fea.initialize(vehicle, vlm)."
                )

            build_FEA_surrogates(self, vehicle)
            self.process.compute.structural = evaluate_surrogate
        else:
            self.process.compute.structural = evaluate_no_surrogate
            # what fixes the structure of each beam model, so that a compiled segment builds it from the vehicle
            self.structure_layouts          = {wing.tag: wing_structure_layout(vehicle, wing, self.settings.discretization)
                                               for wing in vehicle.wings if not wing.vertical}
        return

    def has_structural_training_data(self, aerodynamics):
        """Return True if the VLM training object already contains FEA deflection data."""
        sub = aerodynamics.training.subsonic
        return (sub is not None
                and hasattr(sub, 'deflection_w')
                and len(sub.deflection_w) > 0)

    def copy_structural_training(self, aerodynamics):
        """Copy structural fields from VLM training into self.training."""
        src_sub = aerodynamics.training.subsonic
        dst_sub                      = Data()
        dst_sub.Mach                 = src_sub.Mach
        dst_sub.deflection_u         = src_sub.deflection_u
        dst_sub.deflection_v         = src_sub.deflection_v
        dst_sub.deflection_w         = src_sub.deflection_w
        dst_sub.elastic_twist        = src_sub.elastic_twist
        dst_sub.rotation_x           = src_sub.rotation_x
        dst_sub.rotation_y           = src_sub.rotation_y
        dst_sub.rotation_z           = src_sub.rotation_z

        # Control-surface structural derivatives, if any were trained.
        for cls, letter, name, channel, flag, deflection_attr in CONTROL_SURFACE_TYPES:
            if getattr(aerodynamics, flag, False):
                for field in ('ddeflection_u_ddelta_', 'ddeflection_v_ddelta_', 'ddeflection_w_ddelta_', 'delastic_twist_ddelta_',
                              'drotation_x_ddelta_', 'drotation_y_ddelta_', 'drotation_z_ddelta_'):
                    key = field + letter
                    if key in src_sub:
                        dst_sub[key] = src_sub[key]

        self.training.angle_of_attack = aerodynamics.training.angle_of_attack
        self.training.Mach            = aerodynamics.training.Mach
        self.training.subsonic        = dst_sub
        self.training.supersonic      = None
        self.training.transonic       = None

    # ------------------------------------------------------------------------------------------------------------------
    def evaluate(self, state, vehicle):
        """Structural response at the control points of a mission segment, with the surrogate or directly.

        Inputs:
        state     mission segment state with its conditions
        vehicle   vehicle

        Outputs:
        results   conditions.aerostructures, one Data per wing tag
        """
        settings = self.settings
        results  = self.process.compute(state, settings, vehicle)
        return results
