/*  ______________________________________________________________________
 *
 *  ExaDG - High-Order Discontinuous Galerkin for the Exa-Scale
 *
 *  Copyright (C) 2026 by the ExaDG authors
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

#ifndef EXADG_POISSON_DEVICE_SOLVER_H_
#define EXADG_POISSON_DEVICE_SOLVER_H_

// deal.II
#include <deal.II/fe/component_mask.h>
#include <deal.II/lac/affine_constraints.h>
#include <deal.II/lac/la_parallel_vector.h>
#include <deal.II/matrix_free/matrix_free.h>

// ExaDG
#include <exadg/grid/grid_utilities.h>
#include <exadg/poisson/user_interface/parameters.h>
#include <exadg/solvers_and_preconditioners/preconditioners/preconditioner_base.h>
#include <exadg/solvers_and_preconditioners/solvers/iterative_solvers_dealii_wrapper.h>

namespace ExaDG
{
namespace Poisson
{
/**
 * Creates a conjugate gradient solver that runs on the device (GPU) for the Poisson equation
 * discretized by continuous elements on hypercubes. The vectors passed to `solve()` are stored on
 * the CPU and copied internally. If deal.II is not compiled for a GPU, Kokkos runs the same code on
 * the CPU without vectorization, which is only useful for tests.
 *
 * The geometry is copied from @p matrix_free, which needs gradients and JxW values on the cells for the
 * given indices.
 *
 * If @p preconditioner_host is a null pointer, the preconditioner is applied on the device as well
 * (Preconditioner::None, PointJacobi, or Multigrid). Otherwise, @p preconditioner_host is applied on
 * the CPU, i.e. one vector is copied in each direction in every iteration.
 */
template<int dim, int n_components, typename Number>
std::shared_ptr<Krylov::SolverBase<dealii::LinearAlgebra::distributed::Vector<Number>>>
create_device_solver(dealii::MatrixFree<dim, Number> const &   matrix_free,
                     unsigned int const                        dof_index,
                     unsigned int const                        quad_index,
                     dealii::AffineConstraints<Number> const & affine_constraints,
                     std::map<dealii::types::boundary_id, dealii::ComponentMask> const &
                       map_boundary_id_to_component_mask,
                     GridUtilities::PeriodicFacePairs<dim> const & periodic_face_pairs,
                     Parameters const &                            param,
                     std::shared_ptr<PreconditionerBase<Number>>   preconditioner_host = nullptr);

} // namespace Poisson
} // namespace ExaDG

#endif /* EXADG_POISSON_DEVICE_SOLVER_H_ */
