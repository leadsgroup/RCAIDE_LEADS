# RCAIDE/Framework/Networks/Network.py 
#
# Created:  Mar 2025, M.Clarke
# Modified: Sep 2026, M.Clarke
#           Dec 2026, S. Sharma

# ----------------------------------------------------------------------------------------------------------------------
#  Imports
# ---------------------------------------------------------------------------------------------------------------------
# RCAIDE Imports
import  RCAIDE 
from RCAIDE.Framework.Mission.Common     import Residuals, Conditions
from RCAIDE.Library.Mission.Common.Unpack_Unknowns.energy import unknowns 
from RCAIDE.Library.Methods.Powertrain.Converters.Motor.compute_motor_performance         import *
from RCAIDE.Library.Methods.Powertrain.Converters.Generator.compute_generator_performance import * 
from RCAIDE.Library.Methods.Powertrain.Converters.Rotor.compute_rotor_to_rotor_interaction import compute_rotor_to_rotor_interaction
from RCAIDE.Library.Methods.Powertrain.Distributors.Common import append_component_power_to_distributors
from RCAIDE.Library.Components import Component

# python imports 
import numpy as np 
import scipy.linalg as sla

# ----------------------------------------------------------------------------------------------------------------------
#  Network
# ---------------------------------------------------------------------------------------------------------------------- 
class Network(Component):
    """
    Generalized Energy Network (powertrain) class capable of creating all derivatives of conventional
    and unconventional powertrains, including hybrid-electric powertrains and all-electric networks.

                                            GENERIC NETWORK
          .........................................:..........................................
          :                        :                                :                        :
    .-------------.         .-------------.                 .-------------.           .-------------.
    | propulsor 1 |         | propulsor 2 |                 | propulsor 2 |           | propulsor 3 |
    '-------------'         '-------------'                 '-------------'           '-------------'
          ||                       ||                              ||                        ||
          ||   .-------------.     ||                              ||  .-------------.       ||
          ||== | converter 1 |====== electric bus / fuel line =========| converter 2 |=======||
               '-------------'                                         '-------------'

    Attributes
    ----------
    tag : str
        Identifier for the network.

    reverse_thrust : bool
        Flag to enable reverse thrust computation. Default is False.

    wing_on_rotor_coupling : bool
        Couples the rotors and the wings in both directions: the rotor slipstream acts on the wing
        vortex lattice and the wing-induced velocity acts at the rotor disc. Default is False.

    rotor_on_rotor_coupling : bool
        Solves the electric rotors together with their mutual wake interaction. Default is False.

    propulsors : Container
        Collection of propulsor components (turbofans, rotors, etc.).

    converters : Container
        Collection of converter components (turboshafts, motors, generators, etc.).

    nacelles : Container
        Collection of nacelle components.

    modulators : Container
        Collection of modulator components.

    distributors : Container
        Collection of distributor components (electrical buses, fuel lines, etc.).

    sources : Container
        Collection of energy source components (fuel tanks, battery packs, etc.).

    systems : Container
        Collection of system components (avionics, environmental controls, etc.).

    Notes
    -----
    The evaluate function is broken into four sections:

    1. **Propulsors** — computes forces and moments from all active propulsors.
    2. **Systems** — computes power consumption from auxiliary systems (avionics,
       environmental controls, hydraulics, etc.).
    3. **Converters** — computes performance of converters on distribution lines
       (turboshafts, motors, pumps, fuel cell stacks, etc.).
    4. **Sources** — computes energy consumption and state updates for storage
       devices (fuel tanks, batteries).

    Propulsor groups can be set to active or inactive to simulate engine-out
    conditions.

    **Power Split Architecture**

    Hybridization is controlled by two ratios set on the mission segment (not the
    network):

    - **phi** (``hybrid_power_split_ratio``) — fraction of propulsive power from
      electrical sources (0 = all fuel, 1 = all electric).
    - **psi** (``battery_fuel_cell_power_split_ratio``) — fraction of electrical
      power from batteries vs. other electrical providers — fuel cells or
      generators (e.g. Turboelectric_Generator) (1 = all battery, 0 = all
      fuel cell/generator).

    ::

        Total Propulsive Power
            |
            |--- (1 - phi) ---> Fuel (combustion) ---> Turbine shaft work
            |
            |--- (phi) -------> Electrical power
                                    |
                                    |--- (psi) ------> Batteries
                                    |
                                    |--- (1 - psi) --> Fuel Cells / Generators

    These ratios are resolved during pre-processing by
    ``RCAIDE.Library.Mission.Common.Pre_Process.energy``, which analyzes the
    network topology and either uses user-specified values from the segment,
    auto-derives defaults for simple topologies, or registers them as
    optimization variables for ambiguous configurations.

    **Definitions**

    'Propulsor Group'
        Any single or group of components that work together to provide thrust.

    See Also
    --------
    RCAIDE.Framework.Mission.Segments.Evaluate
        Where phi and psi are set per mission segment
    RCAIDE.Library.Mission.Common.Pre_Process.energy
        Topology analysis and phi/psi resolution
    RCAIDE.Library.Framework.Networks.Fuel
        Fuel network class
    RCAIDE.Library.Framework.Networks.Fuel_Cell
        Fuel_Cell network class
    RCAIDE.Library.Framework.Networks.Electric
        All-Electric network class
    """

    def __defaults__(self):
        """ This sets the default values for the network to function.
        """
        self.tag                                 = 'network'
        self.reverse_thrust                      = False
        self.wing_on_rotor_coupling              = False
        self.rotor_on_rotor_coupling             = False
        self.propulsors                          = Container()
        self.converters                          = Container()
        self.nacelles                            = Container()
        self.modulators                          = Container()
        self.distributors                        = Container()
        self.sources                             = Container()
        self.systems                             = Container()
         
    def reuses_results(self, propulsor, reference):
        """ True when propulsor can reuse the results, unknowns and residuals of reference, the last propulsor solved on its own """
        return (reference is not None and propulsor.identical_propulsors
                and not (self.wing_on_rotor_coupling or self.rotor_on_rotor_coupling)
                and propulsor.assigned_distributors == reference.assigned_distributors
                and propulsor.distributor_power_fractions == reference.distributor_power_fractions)

    def wing_vortex_distribution(self, state):
        """ VLM mesh whose induced velocities enter the rotor discs when wing_on_rotor_coupling is on, else None """
        return state.context.config.vortex_distribution if self.wing_on_rotor_coupling else None

    def evaluate(network,state,vehicle,ground_operations=False):
        """ Computes the performance of the network.

            Notes
            -----
            * Power balance uses the sign convention: 
              negative = leaving the distributor, positive = feeding the distributor.
        """

        # unpack
        center_of_gravity = vehicle.mass_properties.center_of_gravity
        conditions        = state.conditions
        propulsors        = network.propulsors
        converters        = network.converters  
        distributors      = network.distributors
        sources           = network.sources
        systems           = network.systems

        total_thrust            = 0. * state.ones_row(3)
        total_moment            = 0. * state.ones_row(3)
        total_mdot              = 0. * state.ones_row(1)
        net_chemical_power      = 0. * state.ones_row(1) 
        net_electrical_power    = 0. * state.ones_row(1)
        net_thermal_power       = 0. * state.ones_row(1)
        net_hydraulic_power     = 0. * state.ones_row(1)
 
        # ----------------------------------------------------------
        # Propulsors (off during stationary ground operations, e.g. dormancy and refuel, which run on ground power)
        # ----------------------------------------------------------
        if network.rotor_on_rotor_coupling and not ground_operations:
            # electric rotors are solved together; other propulsors solve their own rotor with the coupling
            rotors = []
            for propulsor in propulsors:
                if propulsor.active and isinstance(propulsor, RCAIDE.Library.Components.Powertrain.Propulsors.Electric_Rotor):
                    propulsor.compute_drive(state,network)
                    rotors.append(propulsor.rotor)
            compute_rotor_to_rotor_interaction(rotors,conditions,network.wing_vortex_distribution(state))
            
        stored_results_flag  = False
        stored_propulsor_tag = None
        for propulsor in propulsors:
            if propulsor.active and not ground_operations:
                reference = propulsors[stored_propulsor_tag] if stored_results_flag else None
                if not network.reuses_results(propulsor, reference):
                    inputs, outputs, stored_results_flag, stored_propulsor_tag = propulsor.compute_performance(state,network,center_of_gravity=center_of_gravity)
                else:
                    inputs, outputs = propulsor.reuse_stored_data(state,network,stored_propulsor_tag=stored_propulsor_tag, center_of_gravity=center_of_gravity)

                propulsor_thrust = outputs.thrust
                propulsor_moment = outputs.moment 
                if propulsor.reverse_thrust == True or network.reverse_thrust == True:
                    propulsor_thrust = propulsor_thrust * -1
                    propulsor_moment = propulsor_moment * -1

                total_thrust           += propulsor_thrust
                total_moment           += propulsor_moment
                total_mdot             += state.conditions.energy.propulsors[propulsor.tag].fuel_mass_flow_rate  
                net_electrical_power   += (outputs.power.electrical - inputs.power.electrical)   
                net_thermal_power      += (outputs.power.thermal - inputs.power.thermal)
                net_hydraulic_power    += (outputs.power.hydraulic - inputs.power.hydraulic)
                net_chemical_power     += (outputs.power.chemical - inputs.power.chemical) 
                     
                for input_power_type in inputs.power.keys():
                    state.conditions.energy.inputs.power[input_power_type] += inputs.power[input_power_type] 

                for output_power_type in outputs.power.keys():
                    state.conditions.energy.outputs.power[output_power_type] += outputs.power[output_power_type] 

                # power and losses on the assigned distributors
                append_component_power_to_distributors(propulsor, state.conditions.energy.propulsors[propulsor.tag], inputs, outputs, state, network)
   
        # ----------------------------------------------------------
        # Systems
        # ----------------------------------------------------------
        stored_results_flag  = False
        for system in systems:
            if system.active: 
                inputs, outputs,_,_= system.compute_performance(state,vehicle)  
                net_electrical_power   += (outputs.power.electrical - inputs.power.electrical)
                net_thermal_power      += (outputs.power.thermal - inputs.power.thermal)
                net_hydraulic_power    += (outputs.power.hydraulic - inputs.power.hydraulic)
                net_chemical_power     += (outputs.power.chemical - inputs.power.chemical) 

                for input_power_type in inputs.power.keys():
                    state.conditions.energy.inputs.power[input_power_type] += inputs.power[input_power_type] 

                for output_power_type in outputs.power.keys():
                    state.conditions.energy.outputs.power[output_power_type] += outputs.power[output_power_type] 

                # power and losses on the assigned distributors
                append_component_power_to_distributors(system, state.conditions.energy.systems[system.tag], inputs, outputs, state, network)
                
        # ----------------------------------------------------------
        # Converters 
        # ----------------------------------------------------------                
        stored_results_flag   = False
        stored_converter_tag  = None
        # converters run in four groups, each needing the results of the groups before it:
        #   1. converters that load a distributor (motors, generators, ...)
        #   2. converters that supply an electrical bus (fuel cells, turboelectric generators); they size their
        #      output to the bus load, so every load must already be on the bus
        #   3. pumps, which move all the fuel drawn from their fuel line, including that of group 2
        #   4. heaters, so their tank solve sees the fuel drawn by every other converter
        loading_converters   = []
        supplying_converters = []
        pumps                = []
        heaters              = []
        for converter in converters:
            if isinstance(converter, RCAIDE.Library.Components.Powertrain.Converters.Heater):
                heaters.append(converter)
            elif isinstance(converter, RCAIDE.Library.Components.Powertrain.Converters.Pump):
                pumps.append(converter)
            elif isinstance(converter, (RCAIDE.Library.Components.Powertrain.Converters.Generic_Fuel_Cell_Stack,
                                        RCAIDE.Library.Components.Powertrain.Converters.Reformer_Fuel_Cell,
                                        RCAIDE.Library.Components.Powertrain.Converters.Turboelectric_Generator)):
                supplying_converters.append(converter)
            else:
                loading_converters.append(converter)

        for converter in loading_converters + supplying_converters + pumps + heaters:
            if converter.active:
                # reuse only a converter of the same type
                same_group = (stored_results_flag == True and
                              type(converter) is type(converters[stored_converter_tag]) and
                              converter.assigned_distributors == converters[stored_converter_tag].assigned_distributors and
                              converter.distributor_power_fractions == converters[stored_converter_tag].distributor_power_fractions)
                if converter.identical_converters == False or not same_group:
                    converter.reverse_mode_computation = True
                    inputs, outputs, stored_results_flag, stored_converter_tag = converter.compute_performance(state,network)
                else:
                    inputs, outputs = converter.reuse_stored_data(state,network,stored_converter_tag=stored_converter_tag)
                total_mdot             += state.conditions.energy.converters[converter.tag].fuel_mass_flow_rate
                externally_powered_now  = ground_operations and converter.externally_powered
                if not externally_powered_now:
                    net_electrical_power   += (outputs.power.electrical - inputs.power.electrical)
                net_thermal_power      += (outputs.power.thermal - inputs.power.thermal)
                net_hydraulic_power    += (outputs.power.hydraulic - inputs.power.hydraulic)
                net_chemical_power     += (outputs.power.chemical - inputs.power.chemical)

                for input_power_type in inputs.power.keys():
                    state.conditions.energy.inputs.power[input_power_type] += inputs.power[input_power_type]

                for output_power_type in outputs.power.keys():
                    state.conditions.energy.outputs.power[output_power_type] += outputs.power[output_power_type]

                # power and losses on the assigned distributors
                if not externally_powered_now:
                    append_component_power_to_distributors(converter, state.conditions.energy.converters[converter.tag], inputs, outputs, state, network)

        # ----------------------------------------------------------
        # Sources 
        # ----------------------------------------------------------
        stored_results_flag  = False
        for source in sources:
            if source.active:
                inputs, outputs, _, _  = source.compute_performance(state,network)
                net_electrical_power   += (outputs.power.electrical - inputs.power.electrical)
                net_thermal_power      += (outputs.power.thermal - inputs.power.thermal)
                net_hydraulic_power    += (outputs.power.hydraulic - inputs.power.hydraulic)
                net_chemical_power     += (outputs.power.chemical - inputs.power.chemical) 
                source_conditions = state.conditions.energy.sources[source.tag]
                if 'refuel_mass_flow_rate' in source_conditions:
                    total_mdot -= source_conditions.refuel_mass_flow_rate
                if 'vent_rate' in source_conditions:
                    total_mdot += source_conditions.vent_rate
                if 'refuel_return_rate' in source_conditions:
                    total_mdot += source_conditions.refuel_return_rate

                if source.assigned_distributors != None:
                    for distributor_tag in source.assigned_distributors[0]:
                        distributor = network.distributors[distributor_tag]
                        state.conditions.energy.distributors[distributor_tag].outputs.power[distributor.domain]   += inputs.power[distributor.domain]
                        state.conditions.energy.distributors[distributor_tag].inputs.power[distributor.domain]    += outputs.power[distributor.domain]


        # ----------------------------------------------------------
        # Distributors
        # ---------------------------------------------------------- 
        for distributor in distributors:
            if distributor.active:
                inputs, outputs         = distributor.compute_performance(state,network)
                net_electrical_power   += (outputs.power.electrical - inputs.power.electrical)
                net_thermal_power      += (outputs.power.thermal - inputs.power.thermal)
                net_hydraulic_power    += (outputs.power.hydraulic - inputs.power.hydraulic)
                net_chemical_power     += (outputs.power.chemical - inputs.power.chemical)

        # Final aggregation for system level performance
        conditions.energy.total_force_vector       = total_thrust
        conditions.energy.total_moment_vector      = total_moment
        conditions.weights.vehicle.mass_rate       = total_mdot
        conditions.energy.net_electrical_power     = net_electrical_power
        conditions.energy.net_thermal_power        = net_thermal_power
        conditions.energy.net_hydraulic_power      = net_hydraulic_power
        conditions.energy.net_chemical_power       = net_chemical_power

        return
     
       
    def append_segment_conditions(self,segment): 
 
        segment.conditions.energy.inputs.power.propulsive[:,0]     = 0.0
        segment.conditions.energy.inputs.power.mechanical[:,0]     = 0.0
        segment.conditions.energy.inputs.power.electrical[:,0]     = 0.0
        segment.conditions.energy.inputs.power.chemical[:,0]       = 0.0
        segment.conditions.energy.inputs.power.pneumatic[:,0]      = 0.0
        segment.conditions.energy.inputs.power.hydraulic[:,0]      = 0.0
        segment.conditions.energy.inputs.power.thermal[:,0]        = 0.0
        segment.conditions.energy.outputs.power.propulsive[:,0]    = 0.0
        segment.conditions.energy.outputs.power.mechanical[:,0]    = 0.0
        segment.conditions.energy.outputs.power.electrical[:,0]    = 0.0
        segment.conditions.energy.outputs.power.chemical[:,0]      = 0.0
        segment.conditions.energy.outputs.power.pneumatic[:,0]     = 0.0
        segment.conditions.energy.outputs.power.hydraulic[:,0]     = 0.0
        segment.conditions.energy.outputs.power.thermal[:,0]       = 0.0 
              
        return 
        
    
    def unpack_unknowns(self,segment):
        """Unpacks the unknowns set in the mission to be available for the mission.
    
        Assumptions: 
                    # See the matching comment in Network.evaluate(): a propulsor
                    # can only be treated as identical to the most recently
                    # unpacked one if they also share the same distributor group.
        
        Source:
        N/A
        
        Inputs: 
            segment   - data structure of mission segment [-]
        
        Outputs: 
        
        Properties Used:
        N/A
        """            
         
        unknowns(segment)
        for network in segment.analyses.vehicle.networks:
            reference = None
            for propulsor in network.propulsors:
                if propulsor.active and not network.reuses_results(propulsor, reference):
                    propulsor.unpack_unknowns(segment)
                    reference = propulsor
            reference_source_distributors = None
            for source in network.sources:
                if source.active:
                    if source.identical_sources == False or reference_source_distributors is None or source.assigned_distributors != reference_source_distributors:
                        source.unpack_unknowns(segment)
                        reference_source_distributors = source.assigned_distributors
            for modulator in network.modulators:
                modulator.unpack_unknowns(segment)
            for distributor in network.distributors:
                distributor.unpack_unknowns(segment) 
            for system in network.systems:
                system.unpack_unknowns(segment) 
        return    
     
    def residuals(self,segment):
        """ This packs the residuals to be sent to the mission solver.
    
           Assumptions:
           None
    
           Source:
           N/A
    
           Inputs:
           state.conditions.energy:
               motor(s).torque                      [N-m]
               rotor(s).torque                      [N-m] 
           residuals soecific to the battery cell   
           
           Outputs:
           residuals specific to battery cell and network
    
           Properties Used: 
           N/A
       """         
        for network in segment.analyses.vehicle.networks:
            reference = None
            for propulsor in network.propulsors:
                if propulsor.active and not network.reuses_results(propulsor, reference):
                    propulsor.pack_residuals(segment)
                    reference = propulsor
            reference_source_distributors = None
            for source in network.sources:
                if source.active:
                    if source.identical_sources == False or reference_source_distributors is None or source.assigned_distributors != reference_source_distributors:
                        source.pack_residuals(segment)
                        reference_source_distributors = source.assigned_distributors
            for modulator in network.modulators:
                modulator.pack_residuals(segment)
            for distributor in network.distributors:
                distributor.pack_residuals(segment) 
            for system in network.systems:
                system.pack_residuals(segment) 
        return
    
# ----------------------------------------------------------------------
#  Component Container
# ---------------------------------------------------------------------- 
class Container(Component.Container):
    """ The Network container class 
    """
    def evaluate(self,state,center_of_gravity):
        """ This is used to evaluate the thrust and moments produced by the network.

            Assumptions:  
                If multiple networks are attached their performances will be summed

            Source:
                None 
        """ 

        self.evaluate(state,center_of_gravity)



# ----------------------------------------------------------------------
#  Handle Linking
# ----------------------------------------------------------------------
Network.Container = Container