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

/*
 * Compares the momentum operator with the grad-div augmentation on the device with the one on the
 * CPU: the operator, the vertex patches with VertexPatchSolver::Woodbury, and the solutions of the
 * coupled solver.
 */

// ExaDG
#include "incompressible_navier_stokes.h"

#include <exadg/incompressible_navier_stokes/device/augmented_momentum_operator.h>
#include <exadg/solvers_and_preconditioners/portable/patch_preconditioner.h>
#include <exadg/solvers_and_preconditioners/preconditioners/schwarz_preconditioner.h>

namespace ExaDG
{
namespace
{
using namespace IncNS;

template<int dim, typename Number>
void
test_patches(std::string const &          name,
             Configuration                config,
             VertexPatchLUPrecision const lu_precision,
             double const                 tolerance,
             dealii::ConditionalOStream & pcout,
             bool const                   move_mesh = false)
{
  typedef dealii::LinearAlgebra::distributed::Vector<Number> VectorType;

  std::shared_ptr<ApplicationTest<dim, Number>>   application;
  std::shared_ptr<Grid<dim>>                      grid;
  std::shared_ptr<dealii::Mapping<dim>>           mapping;
  std::shared_ptr<MultigridMappings<dim, Number>> multigrid_mappings;
  std::shared_ptr<OperatorTest<dim, Number>>      pde_operator;
  {
    Silence const silence;
    application = create_application<dim, Number>(config, Device::CPU);
    application->setup(grid, mapping, multigrid_mappings);
    pde_operator =
      std::make_shared<OperatorTest<dim, Number>>(grid,
                                                  mapping,
                                                  multigrid_mappings,
                                                  application->get_boundary_descriptor(),
                                                  application->get_field_functions(),
                                                  application->get_parameters(),
                                                  "fluid",
                                                  MPI_COMM_WORLD);
    pde_operator->setup();
  }

  std::shared_ptr<dealii::Mapping<dim>> mapping_undeformed;
  GridUtilities::create_mapping(mapping_undeformed,
                                config.element_type,
                                application->get_parameters().mapping_degree);

  // the blocks of the augmentation need the faces of all neighbors
  MatrixFreeData<dim, Number> matrix_free_data;
  pde_operator->fill_matrix_free_data(matrix_free_data);
  matrix_free_data.data.hold_all_faces_to_owned_cells = true;
  dealii::MatrixFree<dim, Number> matrix_free;
  matrix_free.reinit(*mapping,
                     matrix_free_data.get_dof_handler_vector(),
                     matrix_free_data.get_constraint_vector(),
                     matrix_free_data.get_quadrature_vector(),
                     matrix_free_data.data);

  AugmentedMomentumOperatorData<dim> data;
  data.dof_index_pressure = pde_operator->get_dof_index_pressure();
  // The CPU uses the gradient operator instead of B^T, which are only equal if the integrals over
  // curved cells are exact.
  data.quad_index_velocity = pde_operator->get_quad_index_velocity_overintegration();
  data.quad_index_pressure = pde_operator->get_quad_index_pressure();
  data.gamma               = 2.0;
  data.use_variable_viscosity_weighting =
    application->get_parameters().viscosity_is_variable() ? true : false;
  data.inverse_mass_parameters = application->get_parameters().inverse_mass_operator;
  data.divergence_data.bc      = pde_operator->momentum_operator.get_data().bc;
  data.gradient_data.bc        = application->get_boundary_descriptor()->pressure;

  AugmentedMomentumOperator<dim, Number> host;
  host.initialize(matrix_free,
                  pde_operator->get_constraint_u(),
                  pde_operator->momentum_operator.get_data(),
                  data,
                  *mapping);

  auto const fill_random = [](VectorType & vector) {
    std::mt19937 generator(dealii::Utilities::MPI::this_mpi_process(MPI_COMM_WORLD));
    std::uniform_real_distribution<Number> distribution(-1.0, 1.0);
    for(unsigned int i = 0; i < vector.locally_owned_size(); ++i)
      vector.local_element(i) = distribution(generator);
  };

  VectorType velocity, src, dst, result;
  for(auto * vector : {&velocity, &src, &dst, &result})
    host.initialize_dof_vector(*vector);
  fill_random(velocity);
  fill_random(src);

  auto const update = [&](double const scaling_factor_mass) {
    velocity *= Number(2.0);
    host.set_scaling_factor_mass_operator(scaling_factor_mass);
    if(data.use_variable_viscosity_weighting)
      host.update_viscosity(velocity);
    if(host.get_data().convective_problem)
      host.set_velocity_ptr(velocity);
  };
  update(1.0);

  auto const device = create_augmented_momentum_operator_device<dim, Number>(host);

  Portable::VectorDevice<Number> src_device, dst_device;
  device->initialize_dof_vector(src_device);
  device->initialize_dof_vector(dst_device);
  device->get_group_partitioner().copy_to_device(src_device, src);

  auto const compare_operators = [&](std::string const & description) {
    device->update_if_needed();
    device->vmult(dst_device, src_device);
    device->get_group_partitioner().copy_to_host(result, dst_device);
    host.vmult(dst, src);
    print_result(name + description,
                 relative_difference(dst, result),
                 std::is_same_v<Number, double> ? 1.0e-12 : 1.0e-4,
                 pcout);
  };
  compare_operators(", operator");

  // the mappings have to exist as long as they are used by matrix_free
  std::vector<std::shared_ptr<DeformedMappingFunction<dim, Number>>> moved_mappings;

  auto const move = [&]() {
    moved_mappings.push_back(std::make_shared<DeformedMappingFunction<dim, Number>>(
      mapping_undeformed,
      application->get_parameters().mapping_degree,
      *grid->triangulation,
      std::make_shared<Displacement<dim>>(),
      0.05 * (moved_mappings.size() + 1)));
    matrix_free.update_mapping(*moved_mappings.back()->get_mapping());
    host.update_after_grid_motion();
  };

  for(auto const & [combination, name_combination] :
      {std::make_pair(VertexPatchCombination::Additive, "additive"),
       std::make_pair(VertexPatchCombination::Multiplicative, "multiplicative")})
  {
    VertexPatchData patch_data;
    patch_data.solver       = VertexPatchSolver::Woodbury;
    patch_data.combination  = combination;
    patch_data.lu_precision = lu_precision;

    SchwarzPreconditioner<AugmentedMomentumOperator<dim, Number>, double> patches_host(
      host, true, Schwarz::PatchType::Vertex, patch_data, "    patches on the CPU");
    auto const patches_device = Portable::create_patch_preconditioner<dim, Number>(
      device, matrix_free, host.get_dof_index(), PreconditionerSmoother::VertexPatch, patch_data);
    patches_device->update();

    double     difference         = 0.0;
    auto const compute_difference = [&]() {
      patches_host.vmult(dst, src);
      patches_device->vmult(dst_device, src_device);
      device->get_group_partitioner().copy_to_host(result, dst_device);
      difference = std::max(difference, relative_difference(dst, result));
    };

    compute_difference();
    if(move_mesh)
      move();
    update(150.0);
    device->set_update_needed(move_mesh);
    if(move_mesh)
      compare_operators(", operator after moving the mesh");
    device->update_if_needed();
    patches_host.update();
    patches_device->update();
    compute_difference();

    print_result(name + ", " + name_combination + " patches", difference, tolerance, pcout);
  }
}

template<int dim>
void
test(dealii::ConditionalOStream & pcout)
{
  Configuration config;
  config.degree        = 2;
  config.periodic      = false;
  config.hanging_nodes = false;

  std::string const name_dim = std::to_string(dim) + "D, ";

  auto const test_all_patches = [&](std::string const & name) {
    test_patches<dim, double>(name_dim + name, config, VertexPatchLUPrecision::Auto, 1.0e-9, pcout);
    test_patches<dim, float>(
      name_dim + name + ", float", config, VertexPatchLUPrecision::Auto, 1.0e-4, pcout);
    test_patches<dim, float>(
      name_dim + name + ", float only", config, VertexPatchLUPrecision::Float, 1.0e-3, pcout);
  };
  test_all_patches("hypercubes");

  config.element_type = ElementType::Simplex;
  test_all_patches("simplices");
  config.variable_viscosity = true;
  test_all_patches("simplices, variable viscosity");
  config.element_type = ElementType::Mixed;
  test_all_patches("mixed mesh, variable viscosity");

  // moving mesh
  config.variable_viscosity = false;
  config.element_type       = ElementType::Hypercube;
  test_patches<dim, double>(name_dim + "moving mesh, hypercubes",
                            config,
                            VertexPatchLUPrecision::Auto,
                            1.0e-9,
                            pcout,
                            true /* move_mesh */);
  config.variable_viscosity = true;
  config.element_type       = ElementType::Mixed;
  test_patches<dim, double>(name_dim + "moving mesh, mixed mesh, variable viscosity",
                            config,
                            VertexPatchLUPrecision::Auto,
                            1.0e-9,
                            pcout,
                            true /* move_mesh */);

  // solver
  config.temporal_discretization      = TemporalDiscretization::BDFCoupledSolution;
  config.treatment_of_convective_term = TreatmentOfConvectiveTerm::Implicit;
  config.multigrid_operator_type      = MultigridOperatorType::ReactionConvectionDiffusion;
  config.preconditioner_momentum      = MomentumPreconditioner::Multigrid;
  config.smoother_momentum            = MultigridSmoother::GMRES;
  config.preconditioner_smoother      = PreconditionerSmoother::VertexPatch;
  config.grad_div_coefficient         = 1.0;
  test_solve<dim>(
    name_dim + "coupled solver, mixed mesh", config, config, Device::GPU, pcout, 1.0e-8);
  if(dim == 2)
  {
    config.element_type = ElementType::Simplex;
    test_solve<dim>(
      name_dim + "coupled solver, simplices", config, config, Device::GPU, pcout, 1.0e-8);
  }
  else
  {
    config.variable_viscosity = false;
    config.element_type       = ElementType::Hypercube;
    test_solve<dim>(
      name_dim + "coupled solver, hypercubes", config, config, Device::GPU, pcout, 1.0e-8);
  }
  config.moving_mesh = true;
  test_solve<dim>(
    name_dim + "coupled solver, moving mesh", config, config, Device::GPU, pcout, 1.0e-8);

  // geometric transfer between discontinuous elements
  config.moving_mesh                  = false;
  config.periodic                     = false;
  config.grad_div_transfer_correction = GradDivTransferCorrection::BothTransfers;
  test_solve<dim>(
    name_dim + "coupled solver, corrected transfer", config, config, Device::GPU, pcout, 1.0e-8);
}

} // namespace
} // namespace ExaDG

int
main(int argc, char ** argv)
{
  dealii::Utilities::MPI::MPI_InitFinalize mpi(argc, argv, 1);

  dealii::ConditionalOStream pcout(std::cout,
                                   dealii::Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0);

  try
  {
    ExaDG::test<2>(pcout);
    ExaDG::test<3>(pcout);
  }
  catch(std::exception const & exception)
  {
    std::cerr << exception.what() << std::endl;
    return 1;
  }

  return 0;
}
