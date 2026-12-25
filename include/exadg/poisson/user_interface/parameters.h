/*  ______________________________________________________________________
 *
 *  ExaDG - High-Order Discontinuous Galerkin for the Exa-Scale
 *
 *  Copyright (C) 2021 by the ExaDG authors
 *
 *  This program is free software: you can redistribute it and/or modify
 *  it under the terms of the GNU General Public License as published by
 *  the Free Software Foundation, either version 3 of the License, or
 *  (at your option) any later version.
 *
 *  This program is distributed in the hope that it will be useful,
 *  but WITHOUT ANY WARRANTY; without even the implied warranty of
 *  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 *  GNU General Public License for more details.
 *
 *  You should have received a copy of the GNU General Public License
 *  along with this program. If not, see <https://www.gnu.org/licenses/>.
 *  ______________________________________________________________________
 */

#ifndef EXADG_POISSON_USER_INTERFACE_PARAMETERS_H_
#define EXADG_POISSON_USER_INTERFACE_PARAMETERS_H_

// ExaDG
#include <exadg/grid/grid_data.h>
#include <exadg/operators/enum_types.h>
#include <exadg/poisson/user_interface/enum_types.h>
#include <exadg/solvers_and_preconditioners/multigrid/multigrid_parameters.h>
#include <exadg/solvers_and_preconditioners/solvers/solver_data.h>
#include <exadg/utilities/device.h>
#include <exadg/utilities/print_functions.h>

namespace ExaDG
{
namespace Poisson
{
class Parameters
{
public:
  // standard constructor that initializes parameters with default values
  Parameters();

  void
  check() const;

  bool
  involves_h_multigrid() const;

  void
  print(dealii::ConditionalOStream const & pcout, std::string const & name) const;

private:
  void
  print_parameters_mathematical_model(dealii::ConditionalOStream const & pcout) const;

  void
  print_parameters_spatial_discretization(dealii::ConditionalOStream const & pcout) const;

  void
  print_parameters_solver(dealii::ConditionalOStream const & pcout) const;

  void
  print_parameters_numerical_parameters(dealii::ConditionalOStream const & pcout) const;

public:
  /**************************************************************************************/
  /*                                                                                    */
  /*                                 MATHEMATICAL MODEL                                 */
  /*                                                                                    */
  /**************************************************************************************/

  // if the right-hand side f is unequal zero, set right_hand_side = true
  bool right_hand_side;

  /**************************************************************************************/
  /*                                                                                    */
  /*                              SPATIAL DISCRETIZATION                                */
  /*                                                                                    */
  /**************************************************************************************/

  // Grid data
  GridData grid;

  // Mapping
  unsigned int mapping_degree;

  // mapping degree for coarser grids in h-multigrid
  unsigned int mapping_degree_coarse_grids;

  // type of spatial discretization approach
  SpatialDiscretization spatial_discretization;

  // polynomial degree of shape functions
  unsigned int degree;

  // Symmetric interior penalty Galerkin (SIPG) discretization
  // interior penalty parameter scaling factor: default value is 1.0
  double IP_factor;

  // Use a matrix-based implementation of linear(ized) operators. Note that this parameter only
  // decides about the implementation of the operator in the Krylov solver. This parameter does not
  // affect matrix-based vs. matrix-free implementations within multigrid.
  bool use_matrix_based_operator;

  // this parameter is only relevant if `use_matrix_based_operator == true`
  SparseMatrixType sparse_matrix_type;


  /**************************************************************************************/
  /*                                                                                    */
  /*                                       SOLVER                                       */
  /*                                                                                    */
  /**************************************************************************************/

  // solver data
  SolverData solver_data;
  bool       compute_performance_metrics;

  // description: see enum declaration
  Preconditioner preconditioner;

  // description: see declaration of MultigridData
  MultigridData multigrid_data;

  // Device used by the Krylov solver. The setup and the right-hand side are always computed on the
  // CPU.
  Device device;

  // Device used to apply the preconditioner, only relevant for `device == Device::GPU`. For
  // continuous elements on hypercubes, the multigrid preconditioner on the GPU is a geometric
  // multigrid method with global coarsening and a constant polynomial degree, i.e. it does not
  // consider the parameter `multigrid_data.type`, unless AMG is used as coarse grid solver.
  Device preconditioner_device;

  // Maximum number of MPI ranks that share a GPU by using it only through one of them. The other
  // ranks accelerate the parts of the code that run on the CPU, e.g. the setup.
  //
  //   0: all ranks that are assigned to the same GPU
  //   1: every rank uses its GPU directly, which needs more memory on the GPU and is slower if
  //      several ranks are assigned to the same GPU
  //
  // This parameter is only relevant for `use_continuous_hypercube_solver_device()`. In all other
  // cases, every rank uses its GPU directly.
  unsigned int n_ranks_per_device;

  // Continuous elements on hypercubes use a solver with its own multigrid method on the device. All
  // other elements, and algebraic multigrid on the device, use the same method as on the CPU.
  bool
  use_continuous_hypercube_solver_device() const
  {
    return device == Device::GPU and spatial_discretization == SpatialDiscretization::CG and
           grid.element_type == ElementType::Hypercube and not(uses_amg_device());
  }

  // Algebraic multigrid on the device as preconditioner or coarse grid solver
  bool
  uses_amg_device() const
  {
    auto const & coarse_problem = multigrid_data.coarse_problem;

    bool const uses_amg =
      preconditioner == Preconditioner::AMG or
      (preconditioner == Preconditioner::Multigrid and
       (coarse_problem.solver == MultigridCoarseGridSolver::AMG or
        ((coarse_problem.solver == MultigridCoarseGridSolver::CG or
          coarse_problem.solver == MultigridCoarseGridSolver::GMRES) and
         coarse_problem.preconditioner == MultigridCoarseGridPreconditioner::AMG)));

    return device == Device::GPU and preconditioner_device == Device::GPU and uses_amg;
  }

  // maximum polynomial degree on hypercubes for `device == Device::GPU`
  static unsigned int constexpr max_degree_device = 6;

  // maximum polynomial degree for `device == Device::GPU`
  static unsigned int
  get_max_degree_device(ElementType const element_type)
  {
    return element_type == ElementType::Hypercube ? max_degree_device : 3;
  }

  /**************************************************************************************/
  /*                                                                                    */
  /*                                NUMERICAL PARAMETERS                                */
  /*                                                                                    */
  /**************************************************************************************/

  // By default, the matrix-free implementation performs separate loops over all cells,
  // interior faces, and boundary faces. For a certain type of operations, however, it
  // is necessary to perform the face-loop as a loop over all faces of a cell with an
  // outer loop over all cells, e.g., preconditioners operating on the level of
  // individual cells (for example block Jacobi). With this parameter, the loop structure
  // can be changed to such an algorithm (cell_based_face_loops).
  bool use_cell_based_face_loops;
};

} // namespace Poisson
} // namespace ExaDG

#endif /* EXADG_POISSON_USER_INTERFACE_PARAMETERS_H_ */
