# RCAIDE/Framework/Optmizaition/Common/Nexus.py 

# ----------------------------------------------------------------------------------------------------------------- 
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------- 
 
import RCAIDE
from RCAIDE.Framework.Core import Data,  Units
from RCAIDE.Framework.Analyses import Process
from copy import deepcopy

from . import helper_functions as help_fun
import numpy as np

# ----------------------------------------------------------------------------------------------------------------- 
#  Nexus Class
# ----------------------------------------------------------------------------------------------------------------- 
class Nexus(Data):
    """noun (plural same or nexuses)
        -a connection or series of connections linking two or more things
        -a connected group or series: a nexus of ideas.
        -the central and most important point or place
        
        This is the class that makes optimization possible. We put all the data and functions together to make
        your future dreams come true.
         
    """    
    
    def __defaults__(self):
        """This sets the default values.
    
            Assumptions:
            None
    
            Source:
            N/A
    
            Inputs:
            None
    
            Outputs:
            None
    
            Properties Used:
            None
        """          
        self.vehicle_configurations = RCAIDE.Library.Components.Configs.Config.Container()
        self.analyses               = RCAIDE.Framework.Analyses.Analysis.Container()
        self.missions               = None
        self.procedure              = Process()
        self.results                = Data()
        self.summary                = Data()
        self.optimization_problem   = Data()
        self.fidelity_level         = 1
        self.last_inputs            = None
        self.last_fidelity          = None
        self.evaluation_count       = 0
        self.force_evaluate         = False
        self.output_cache           = {}    # x -> (objective, inequality, equality); see cached_outputs
        self.last_requested_x       = None  # last x passed to cached_outputs
        self.hard_bounded_inputs    = False

        opt_prob = self.optimization_problem
        opt_prob.objective     = None
        opt_prob.inputs        = None 
        opt_prob.constraints   = None
        opt_prob.aliases       = None
    
    def evaluate(self,x = None):
        """This function runs the problem you setup in RCAIDE
            If the last time you ran this the inputs were the same, a cache is used.
    
            Assumptions:
            None
    
            Source:
            N/A
    
            Inputs:
            x       [vector]
    
            Outputs:
            None
    
            Properties Used:
            None
        """          
        
        self.unpack_inputs(x)
        
        # Check if last call was the same
        if np.all(self.optimization_problem.inputs==self.last_inputs) \
           and self.last_fidelity == self.fidelity_level \
           and self.force_evaluate == False:
            pass
        else:
            self._really_evaluate()
        
    
    def _really_evaluate(self):
        """Tricky little function you're not supposed to use. Doesn't check if the last inputs were already run.
            This steps through like a process through the nexus, and stores the results.
    
            Assumptions:
            Doesn't set values!
    
            Source:
            N/A
    
            Inputs:
            None
    
            Outputs:
            None
    
            Properties Used:
            None
        """          
        
        nexus = self
        
        self.evaluation_count += 1
        
        for key,step in nexus.procedure.items():
            if hasattr(step,'evaluate'):
                self = step.evaluate(nexus)
            else:
                nexus = step(nexus)
            self = nexus
                
        # Store to cache
        self.last_inputs   = deepcopy(self.optimization_problem.inputs)
        self.last_fidelity = self.fidelity_level
          
    
    def objective(self,x = None):
        """Retrieve the objective value for your function
    
            Assumptions:
            N/A
    
            Source:
            N/A
    
            Inputs:
            x       [vector]
    
            Outputs:
            scaled_objective [float]
    
            Properties Used:
            None
        """           
        if x is not None and not self.force_evaluate:
            return self.cached_outputs(x)[0]
    
        self.evaluate(x)
        
        objective   = self.optimization_problem.objective
    
        objective_value  = self.output_values(objective)  
        scaled_objective = help_fun.scale_obj_values(objective,objective_value)
        
        return scaled_objective.astype(np.double) 
    
    def inequality_constraint(self,x = None):
        """Retrieve the inequality constraint values for your function
    
            Assumptions:
            N/A
    
            Source:
            N/A
    
            Inputs:
            x                  [vector]
    
            Outputs:
            scaled_constraints [vector]
    
            Properties Used:
            None
            """           
        if x is not None and not self.force_evaluate:
            return self.cached_outputs(x)[1]
        
        self.evaluate(x)
        
        constraints = self.optimization_problem.constraints 
        
        # Setup constraints  
        indices = []
        for ii in range(0,len(constraints)):
            if constraints[ii][1]==('='):
                indices.append(ii)        
        iqconstraints = np.delete(constraints,indices,axis=0)
    
        if len(iqconstraints) == 0:
            constraint_evaluations = []
        else:

            # get constaint values 
            constraint_values = self.output_values(iqconstraints)          
            
            # scale bounds 
            scaled_bnd_constraints  = help_fun.scale_const_bnds(iqconstraints)
            
            # scale constaits 
            scaled_constraints = help_fun.scale_const_values(iqconstraints,constraint_values)
            
            # determine difference between bounds and constaints 
            constraint_evaluations = scaled_constraints  - scaled_bnd_constraints
            
            # coorect constaints based on sign 
            constraint_evaluations[iqconstraints[:,1]=='<'] = -constraint_evaluations[iqconstraints[:,1]=='<']
            
        return constraint_evaluations       
    
    def equality_constraint(self,x = None):
        """Retrieve the equality constraint values for your function
    
            Assumptions:
            N/A
    
            Source:
            N/A
    
            Inputs:
            x                  [vector]
    
            Outputs:
            scaled_constraints [vector]
    
            Properties Used:
            None
        """         
        if x is not None and not self.force_evaluate:
            return self.cached_outputs(x)[2]
    
        self.evaluate(x)

        constraints = self.optimization_problem.constraints
        
        # Setup constraints  
        indices = []
        for ii in range(0,len(constraints)):
            if constraints[ii][1]=='>':
                indices.append(ii)
            elif constraints[ii][1]=='<':
                indices.append(ii)
        eqconstraints = np.delete(constraints,indices,axis=0)
    
        if len(eqconstraints) == 0:
            scaled_constraints = []
        else:
            constraint_values  = self.output_values(eqconstraints)
            scaled_constraints = help_fun.scale_const_values(eqconstraints,constraint_values) - help_fun.scale_const_bnds(eqconstraints)

        return scaled_constraints   
        
    def cached_outputs(self,x):
        """Objective, inequality and equality constraint values at x, evaluating the model once per distinct x.
        Optimizers finite-difference the objective and the constraints in separate sweeps over the same points;
        this lets the second sweep reuse the first instead of re-running the model.

            Inputs:
            x       [vector]

            Outputs:
            (scaled_objective, inequality constraints, equality constraints)
        """
        self.last_requested_x = np.array(x,dtype=float)
        key = (self.last_requested_x.tobytes(), self.fidelity_level)
        if key not in self.output_cache:
            self.evaluate(x)
            self.output_cache[key] = (self.objective(), self.inequality_constraint(), self.equality_constraint())
            if len(self.output_cache) > 512:
                self.output_cache.pop(next(iter(self.output_cache)))
        return self.output_cache[key]

    def all_constraints(self,x = None):
        """Returns both the inequality and equality constraint values for your function
    
            Assumptions:
            N/A
    
            Source:
            N/A
    
            Inputs:
            x                  [vector]
    
            Outputs:
            scaled_constraints [vector]
    
            Properties Used:
            None
        """         
        
        self.evaluate(x)
        
        constraints = self.optimization_problem.constraints
    
        constraint_values  = self.output_values(constraints) 
        scaled_constraints = help_fun.scale_const_values(constraints,constraint_values) 

        return scaled_constraints     
    
    
    def unpack_inputs(self,x = None):
        """Put's the values of the problem in the right place.
    
            Assumptions:
            N/A
    
            Source:
            N/A
    
            Inputs:
            x                  [vector]
    
            Outputs:
            None
    
            Properties Used:
            None
        """                 
         
        # Scale the inputs if given
        inputs = self.optimization_problem.inputs
        if x is not None:
            inputs = help_fun.scale_input_values(inputs,x)
            
        # Limit the values to the edges
        if self.hard_bounded_inputs:
            inputs = help_fun.limit_input_values(inputs)        
            
        # Convert units
        converted_values = help_fun.convert_values(inputs)

        # Set the dictionary
        self.set_inputs(inputs,converted_values)

    def set_inputs(self,inputs,converted_values):
        """Writes converted input values to the locations their aliases name; problems that hold their inputs
        elsewhere override this."""
        help_fun.set_values(self,inputs,converted_values,self.optimization_problem.aliases)

    def output_values(self,outputs):
        """Values of the named objectives or constraints, read through their aliases; problems that hold their
        outputs elsewhere override this."""
        return help_fun.get_values(self,outputs,self.optimization_problem.aliases)

    
    def constraints_individual(self,x = None):
        """Put's the values of the problem in the right place.
    
            Assumptions:
            N/A
    
            Source:
            N/A
    
            Inputs:
            x                  [vector]
    
            Outputs:
            None
    
            Properties Used:
            None
        """           
        pass     

    def finite_difference(self,x,diff_interval=1e-8):
        """Finite difference gradients and jacobians of the problem.
    
            Assumptions:
            N/A
    
            Source:
            N/A
    
            Inputs:
            x                  [vector]
            diff_interval      [float]
    
            Outputs:
            grad_obj           [vector]
            jac_con            [array]
    
            Properties Used:
            None
        """           
        
        obj = self.objective(x)
        con = self.all_constraints(x)
        
        inpu  = self.optimization_problem.inputs
        const = self.optimization_problem.constraints
        
        inplen = len(inpu)
        conlen = len(const)
        
        grad_obj = np.zeros(inplen)
        jac_con  = np.zeros((inplen,conlen))
        
        con2 = (con*np.ones_like(jac_con))
        
        for ii in range(0,inplen):
            newx     = np.asarray(x)*1.0
            newx[ii] = newx[ii] + diff_interval
            
            grad_obj[ii]  = self.objective(newx)[0]
            jac_con[ii,:] = self.all_constraints(newx)
        
        grad_obj = (grad_obj - obj)/diff_interval
        
        jac_con = (jac_con - con2).T/diff_interval
        
        grad_obj = grad_obj.astype(float)
        jac_con  = jac_con.astype(float)
        
        return grad_obj, jac_con
    
    
    def translate(self,x = None):
        """Make a pretty table view of the problem with objective and constraints at the current inputs
    
            Assumptions:
            N/A
    
            Source:
            N/A
    
            Inputs:
            x                  [vector]
    
            Outputs:
            inpu               [array]
            const_table        [array]
    
            Properties Used:
            None
        """         
        
        # Run the problem just in case
        self.evaluate(x)
        
        # Pull out the inputs and print them
        inpu       = self.optimization_problem.inputs
        print('Design Variable Table:\n')
        print(inpu)
        
        # Print the objective value
        obj         = self.optimization_problem.objective
        obj_val     = self.objective(x)
        obj_scale   = help_fun.unscale_const_values(obj,obj_val)
        obj_table   = np.array(obj)
        obj_table   = np.insert(obj_table,1,obj_scale)
        
        print('\nObjective Table:\n')
        print(obj_table)
        
        # Pull out the constraints
        const       = self.optimization_problem.constraints
        const_vals  = self.all_constraints(x)
        const_scale = help_fun.unscale_const_values(const,const_vals)
        
        # Make a new table
        const_table = np.array(const)
        const_table = np.insert(const_table,1,const_scale,axis=1)

        print('\nConstraint Table:\n')
        print(const_table)
        
        return inpu,const_table                             
       