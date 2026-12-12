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

#ifndef EXADG_FLUID_STRUCTURE_INTERACTION_SINGLE_FIELD_SOLVERS_STRUCTURE_H_
#define EXADG_FLUID_STRUCTURE_INTERACTION_SINGLE_FIELD_SOLVERS_STRUCTURE_H_

// ExaDG
#include <exadg/fluid_structure_interaction/user_interface/application_base.h>
#include <exadg/structure/spatial_discretization/operator.h>
#include <exadg/structure/time_integration/time_int_gen_alpha.h>

namespace ExaDG
{
namespace FSI
{
template<int dim, typename Number>
class SolverStructure
{
public:
  using VectorType = dealii::LinearAlgebra::distributed::Vector<Number>;

  void
  setup(std::shared_ptr<StructureFSI::ApplicationBase<dim, Number>> application,
        MPI_Comm const                                              mpi_comm,
        bool const                                                  is_test,
        double const &                                              robin_parameter_in,
        VectorType *                                                extra_restart_vector = nullptr);

  void
  set_fsi_robin_parameters(std::set<dealii::types::boundary_id> const & boundary_IDs,
                           double const &                               robin_parameter) const;

  // grid and mapping
  std::shared_ptr<Grid<dim>>            grid;
  std::shared_ptr<dealii::Mapping<dim>> mapping;

  std::shared_ptr<MultigridMappings<dim, Number>> multigrid_mappings;

  // matrix-free
  std::shared_ptr<MatrixFreeData<dim, Number>>     matrix_free_data;
  std::shared_ptr<dealii::MatrixFree<dim, Number>> matrix_free;

  // spatial discretization
  std::shared_ptr<Structure::Operator<dim, Number>> pde_operator;

  // temporal discretization
  std::shared_ptr<Structure::TimeIntGenAlpha<dim, Number>> time_integrator;

  // postprocessor
  std::shared_ptr<Structure::PostProcessor<dim, Number>> postprocessor;
};

template<int dim, typename Number>
void
SolverStructure<dim, Number>::setup(
  std::shared_ptr<StructureFSI::ApplicationBase<dim, Number>> application,
  MPI_Comm const                                              mpi_comm,
  bool const                                                  is_test,
  double const &                                              robin_parameter_in,
  VectorType *                                                extra_restart_vector)
{
  // setup application
  application->setup(grid, mapping, multigrid_mappings);

  // initialize postprocessor, i.e., get user parameters
  postprocessor = application->create_postprocessor();
  bool const setup_scalar_postprocessing_field =
    postprocessor->requires_scalar_postprocessing_field();
  bool const setup_vector_postprocessing_field =
    postprocessor->requires_vector_postprocessing_field();

  // setup spatial operator
  pde_operator =
    std::make_shared<Structure::Operator<dim, Number>>(grid,
                                                       mapping,
                                                       multigrid_mappings,
                                                       application->get_boundary_descriptor(),
                                                       application->get_field_functions(),
                                                       application->get_material_descriptor(),
                                                       application->get_parameters(),
                                                       "elasticity",
                                                       setup_scalar_postprocessing_field,
                                                       setup_vector_postprocessing_field,
                                                       mpi_comm);

  // initialize matrix_free
  matrix_free_data = std::make_shared<MatrixFreeData<dim, Number>>();
  matrix_free_data->append(pde_operator);

  matrix_free = std::make_shared<dealii::MatrixFree<dim, Number>>();
  matrix_free->reinit(*mapping,
                      matrix_free_data->get_dof_handler_vector(),
                      matrix_free_data->get_constraint_vector(),
                      matrix_free_data->get_quadrature_vector(),
                      matrix_free_data->data);

  pde_operator->setup(matrix_free, matrix_free_data);

  // set up postprocessor
  postprocessor->setup(*pde_operator, application->get_parameters().restarted_simulation);

  // initialize time integrator
  time_integrator = std::make_shared<Structure::TimeIntGenAlpha<dim, Number>>(
    pde_operator, postprocessor, application->get_parameters(), mpi_comm, is_test);

  if(extra_restart_vector != nullptr)
  {
    pde_operator->initialize_dof_vector(*extra_restart_vector);
    time_integrator->register_additional_restart_vector(extra_restart_vector);
  }

  time_integrator->setup(application->get_parameters().restarted_simulation);

  // Robin parameters need to be set *before* solver setup
  set_fsi_robin_parameters(application->get_boundary_descriptor()->neumann_cached_bc,
                           robin_parameter_in);
}

template<int dim, typename Number>
void
SolverStructure<dim, Number>::set_fsi_robin_parameters(
  std::set<dealii::types::boundary_id> const & boundary_IDs,
  double const &                               robin_parameter) const
{
  pde_operator->set_fsi_robin_parameters(boundary_IDs, robin_parameter);
}

} // namespace FSI
} // namespace ExaDG

#endif /* EXADG_FLUID_STRUCTURE_INTERACTION_SINGLE_FIELD_SOLVERS_STRUCTURE_H_ */
