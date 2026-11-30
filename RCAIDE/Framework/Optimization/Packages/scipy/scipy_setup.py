# scipy_setup.py
# 
# Created:  Aug 2015, E. Botero 
# Modified: Feb 2017, M. Vegh
#           Mar 2020, E. Botero
#           Jul 2020, M. Clarke
#           May 2021, E. Botero 

# ----------------------------------------------------------------------
#  Imports
# ----------------------------------------------------------------------

# rcaide imports
import numpy as np
import scipy as sp
from RCAIDE.Framework.Optimization.Packages.particle_swarm import particle_swarm_optimization 
from scipy.optimize import NonlinearConstraint
from RCAIDE.Framework.Optimization.Common import helper_functions as help_fun

# ----------------------------------------------------------------------
#  Something that should become a class at some point
# ---------------------------------------------------------------------- 
def SciPy_Solve(problem,solver='SLSQP', sense_step = 1.4901161193847656e-08, iter =200, tolerance = 1e-6, pop_size =  10 , prob_seed = None,
                objective_gradient = None, equality_jacobian = None, inequality_jacobian = None ):  
    """ This converts your RCAIDE Nexus problem into a SciPy optimization problem and solves it
        SciPy has many algorithms, they can be switched out by using the solver input. 

        Assumptions:
        1.4901161193847656e-08 is SLSQP default FD step in scipy

        Source:
        N/A

        Inputs:
        problem                   [nexus()]
        solver                    [str]
        sense_step                [float]
        objective_gradient        [function of the scaled inputs, SLSQP only; finite differences if None]
        equality_jacobian         [function of the scaled inputs, SLSQP only; finite differences if None]
        inequality_jacobian       [function of the scaled inputs, SLSQP only; finite differences if None]

        Outputs:
        outputs                   [list]

        Properties Used:
        None
    """
    
    problem.output_cache     = {}  # never reuse values from an earlier solve of this problem
    problem.last_requested_x = None
    inp = problem.optimization_problem.inputs
    obj = problem.optimization_problem.objective
    con = problem.optimization_problem.constraints
    
    # Have the optimizer call the wrapper
    wrapper = lambda x:SciPy_Problem(problem,x)    
    
    # Set inputsq
    nam  = inp[:,0] # Names
    ini  = inp[:,1] # Initials
    bndl = inp[:,2] # Bounds
    bndu = inp[:,3] # Bounds
    scl  = inp[:,4] # Scale
    
    x   = ini/scl
    bnds = np.zeros((len(inp),2))
    lb   = np.zeros(len(inp))
    ub   = np.zeros(len(inp))
    de_bnds = []    
    
    for ii in range(0,len(inp)):
        # Scaled bounds
        bnds[ii] = (bndl[ii]/scl[ii]),(bndu[ii]/scl[ii])  
        lb[ii]   = bndl[ii]/scl[ii]
        ub[ii]   = bndu[ii]/scl[ii]
        de_bnds.append((bndl[ii]/scl[ii],bndu[ii]/scl[ii]))  
     
    # Finalize problem statement and run
    if solver=='SLSQP':
        outputs = sp.optimize.fmin_slsqp(wrapper,x,f_eqcons=problem.equality_constraint,f_ieqcons=problem.inequality_constraint,bounds=bnds,\
                                         fprime=objective_gradient,fprime_eqcons=equality_jacobian,fprime_ieqcons=inequality_jacobian,\
                                         iter=iter, epsilon = sense_step, acc  = tolerance, full_output=True,  iprint=0)
    elif solver == 'differential_evolution':
        # Define constraints as a tuple of nonlinear constraints 
        scaled_constraints = []
        for ii in range(0,len(con)):
            de_constraint  = con[[ii]] 
            def fun(x):
                problem.evaluate(x)
                constraint_val = problem.output_values(de_constraint)
                return np.atleast_1d(constraint_val)
            
            bound  = help_fun.scale_const_bnds(con)
            if con[ii][1]=='=':
                print('Nonlinear constraints for scipy differential evoultion optimization has '
                      'the general inequality form. Consider rewriting equality constraint as two '
                      'separate inequality constraints')
            
            if con[ii][1]=='>':
                nlc = NonlinearConstraint(fun,bound[ii], np.inf) 
                
            elif con[ii][1]=='<':
                nlc = NonlinearConstraint(fun, -np.inf,bound[ii])
                
            scaled_constraints.append(nlc) 
            
        diff_evo_cons = tuple(scaled_constraints)    
        
        outputs = sp.optimize.differential_evolution(wrapper, bounds= de_bnds, strategy='best1bin', maxiter=1000, popsize = pop_size, \
                                                     tol=0.01, mutation=(0.5, 1), recombination=0.7, seed=prob_seed, callback=None,\
                                                     disp=False, polish=True, init='latinhypercube', atol=0, updating='immediate',\
                                                     workers=1,constraints=diff_evo_cons)
        
    elif solver == 'particle_swarm_optimization':
        outputs = particle_swarm_optimization(wrapper, lb, ub, f_ieqcons=problem.inequality_constraint, kwargs={}, swarmsize=pop_size ,\
                                              omega=0.5, phip=0.5, phig=0.5, maxiter=1000, minstep=1e-4, minfunc=1e-4, debug=False)
    else: 
        raise ValueError(
            f"Unsupported mission_solver.method '{solver}'. Supported values "
            f"are 'SLSQP', 'differential_evolution', 'particle_swarm_optimization'."
        )

    # leave the model at the last point the optimizer requested, as without the output cache
    if problem.last_requested_x is not None:
        problem.evaluate(problem.last_requested_x)

    return outputs
 
def SciPy_Problem(problem,x):
    """ This wrapper runs the RCAIDE problem and is called by the Scipy solver.
        Prints the inputs (x) as well as the objective value

        Assumptions:
        None

        Source:
        N/A

        Inputs:
        problem   [nexus()]
        x         [array]

        Outputs:
        obj       [float]

        Properties Used:
        None
    """      
    
    print('Inputs')
    print(x)        
    obj   = problem.objective(x)
    print('Obj')
    print(obj)

    
    return obj

