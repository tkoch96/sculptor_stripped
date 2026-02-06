# SCULPTOR Code

This codebase is a minimal, anonymized implementation of SCULPTOR and other basic ingress traffic engineering approaches.

## Key commands

To conduct a basic demo of SCULPTOR, run 'python sculptor_advertisements_v3.py small'. Other sizes are medium and large.

Most of the scripts must be run on a specific port. The port is the port that the leader script communicates on to direct the worker scripts. Calling two different evaluations at the same time on the same port will confuse the workers and likely ruin all the simulations. Hence, it's very important that, if you're running many evaluations at once, you use *different* ports. The default port is set in constants.py

Only the emulated (non-advertising) parts of SCULPTOR are in this directory, as conducting experiments on the Internet requires registering an experiment with the PEERING testbed.

## Stripped?

This is a stripped-down version of SCULPTOR and other basic approaches. Not here is any code used to generate plots for the paper (under submission), nor is any code to work with real measurements. This version uses completely emulated measurements, (which are not used in the paper). Using actual measurement data would require sharing data, which is outside the scope of a submission.

That being said, the core SCULPTOR algorithm is completely specified and would remain essentially unchanged between this and a final version of the paper.

## Setup
These instructions are a WIP

0. Get an environment. To run the largest sizes in a day, it generally helps to have 50+ CPUs. I would use a python virtual environment for python package management.
1. Install all the python packages via 'pip install -r requirements.txt'
2. Replace the deployment_setup emulations with actual measurements from your deployment/setting.
3. Get a gurobi license and configure it on your machine. A simple way of configuring the license is to place it in the home directory. We use a WSL student license: https://www.gurobi.com/academia/academic-program-and-licenses/
4. Create empty directories called cache, data, logs, and runs.
5. In *worker_comms.py*, add your python path to 'paths'. You can run 'which python' to get your python path.

### Algorithms
Contain the implementations of each of the key algorithms we're comparing. "sculptor_advertisements_v3.py" contains SCULPTOR, "painter.py" contains unicast and PAINTER, and "anyopt.py" contains AnyOpt.

Also here is:

*optimal_adv_wrapper.py* which wraps each of the solutions and contains a lot of generic helpful scripts like learning from measurements and so on.

*path_distribution_computer.py*: In SCULPTOR, we have to evaluate the objective lots of times whether this be for exploration or gradient descent. This script/class is a worker bee for computing that objective. 

*solve_lp_assignment.py*: Interfaces with Gurobi to solve traffic allocations. I.e., for eah given objective specified by "generic_objective.py", this file implements a way of calling Gurobi with the appropriate constraints etc... that map user traffic onto available routes so as to optimize that objective. 



### Generic Helper/Config Scripts
This is what most of the scripts here fall under, and each has their own purpose. Highlighting the key ones here.

*constants.py*: contains things that we expect to be held constant 

*deployment_setup.py* : Emulates deployments, routing preferences, loads latencies, etc.

*helpers.py*: Miscellaneous functions. Any generic utilities

*worker_comms.py*: Starts up / tears down sockets/processes related to communicating with worker bees.


## Specific Demos / Control Flows / Evaluations

### Objective Functions

Adding a new objective function consists of (a) defining the name of the objective function and (b) implementing that objective function in *solve_lp_assignment.py*. 

Let's say our new objective function is "cool_objective". To implement this objective function, we add a function called *solve_cool_objective* that takes 3 arguments:
1. an instance of sculptor_advertisements_v3:Sculptor_Advertisement_Solver (sas). sas provides us the properties of the deployment such as the user groups and their traffic volumes. 
2. routed_through_ingress which is a dictionary mapping prefixes -> user indices -> path. The interpretation of this object is that it is one possible realization of how all the users route to the different prefixes. For the most part, this object should be passed to solve_lp_assignment:get_paths_by_ug which returns a list of all <UG, popp> pairs and a dictionary mapping users to all their available paths.
3. objective function name string

In addition to this new function, update the function mapping in generic_lp_functions. You may also be interested in updating 'get_obj_fn', although that is not necessary.


Given these arguments, *solve_cool_objective* should return a dictionary of results containing:
1. objective: the final objective function value
2. solved: the status from the gurobi solver
3. paths_by_ug: a dictionary mapping users to a list of (poppi, vol_pct) where poppi is a path the user takes and vol_pct is the percent of that users traffic volume allocated to a path. All vol_pcts for a given user should add to 1.
4. other results

The other results usually involve the "solution", i.e., how traffic should be allocated to paths. For example, this might be a user_group, prefix -> volume amount mapping or something similar. You can use the other functions in this file as examples.


















