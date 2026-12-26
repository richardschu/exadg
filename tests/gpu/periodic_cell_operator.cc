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

// Compares scalar and vector-valued operators on the GPU with the same operators evaluated by
// dealii::FEEvaluation on the CPU, on curved meshes with periodic boundaries and hanging nodes. The
// GPU implementation has to stop if the refinement is not the same on both sides of a periodic
// boundary.

// deal.II
#include <deal.II/base/conditional_ostream.h>
#include <deal.II/base/mpi.h>
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/distributed/tria.h>
#include <deal.II/dofs/dof_handler.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_system.h>
#include <deal.II/fe/mapping_q.h>
#include <deal.II/matrix_free/fe_evaluation.h>
#include <deal.II/matrix_free/matrix_free.h>
#include <deal.II/matrix_free/tools.h>

// ExaDG
#include <exadg/matrix_free/portable/cell_operator.h>
#include <exadg/operators/constraints.h>

#include "periodic_mesh.h"

using namespace ExaDG;

// (v, u) + (grad(v), grad(u))
struct HelmholtzKernel
{
  static constexpr dealii::EvaluationFlags::EvaluationFlags evaluate =
    dealii::EvaluationFlags::values | dealii::EvaluationFlags::gradients;
  static constexpr dealii::EvaluationFlags::EvaluationFlags integrate = evaluate;

  template<typename Integrator>
  DEAL_II_HOST_DEVICE void
  operator()(Integrator & integrator, int const q) const
  {
    integrator.submit_value(integrator.get_value(q), q);
    integrator.submit_gradient(integrator.get_gradient(q), q);
  }
};

template<int dim, int degree, int n_components, typename Number>
void
test(unsigned int const    n_subdivisions,
     unsigned int const    n_refine_global,
     LocalRefinement const local_refinement)
{
  MPI_Comm const             mpi_comm = MPI_COMM_WORLD;
  dealii::ConditionalOStream pcout(std::cout,
                                   dealii::Utilities::MPI::this_mpi_process(mpi_comm) == 0);

  typedef dealii::FEEvaluation<dim, degree, degree + 1, n_components, Number>        IntegratorHost;
  typedef Portable::CellOperator<dim, degree, n_components, Number, HelmholtzKernel> DeviceOperator;

  pcout << dim << "D, degree " << degree << ", " << n_components << " component(s), "
        << (std::is_same_v<Number, double> ? "double" : "float") << ", " << n_subdivisions
        << " coarse cell(s) per direction, "
        << (local_refinement == LocalRefinement::None      ? "no hanging nodes" :
            local_refinement == LocalRefinement::Symmetric ? "hanging nodes" :
                                                             "asymmetric refinement")
        << ":" << std::endl;

  dealii::parallel::distributed::Triangulation<dim> triangulation(
    mpi_comm, dealii::Triangulation<dim>::limit_level_difference_at_vertices);
  GridUtilities::PeriodicFacePairs<dim> periodic_face_pairs;
  create_periodic_mesh(
    triangulation, periodic_face_pairs, n_subdivisions, n_refine_global, local_refinement);

  dealii::MappingQ<dim> const mapping(2);
  dealii::FESystem<dim> const fe_system{dealii::FE_Q<dim>{degree}, n_components};
  dealii::DoFHandler<dim>     dof_handler(triangulation);
  if constexpr(n_components == 1)
    dof_handler.distribute_dofs(dealii::FE_Q<dim>(degree));
  else
    dof_handler.distribute_dofs(fe_system);

  dealii::AffineConstraints<Number> constraints;
  add_hanging_node_and_periodicity_constraints(constraints, periodic_face_pairs, dof_handler);
  // only the last component on one of the boundaries
  std::vector<bool> mask(n_components, false);
  mask.back() = true;
  add_homogeneous_dirichlet_constraints(constraints,
                                        dof_handler,
                                        {{2 * (dim - 1), dealii::ComponentMask()},
                                         {2 * (dim - 1) + 1, dealii::ComponentMask(mask)}});
  constraints.close();

  dealii::QGauss<1> const quadrature(degree + 1);

  DeviceOperator device_operator;
  try
  {
    device_operator.initialize(mapping, dof_handler, constraints, quadrature);
  }
  catch(dealii::ExcMessage const & exception)
  {
    bool const expected =
      local_refinement == LocalRefinement::Asymmetric and
      std::string(exception.what()).find("different refinement on both sides") != std::string::npos;
    pcout << (expected ? "  stopped as expected" : exception.what()) << std::endl;
    return;
  }
  device_operator.calculate_inverse_diagonal();

  // CPU
  dealii::MatrixFree<dim, Number>                          matrix_free;
  typename dealii::MatrixFree<dim, Number>::AdditionalData additional_data;
  additional_data.mapping_update_flags =
    dealii::update_values | dealii::update_gradients | dealii::update_JxW_values;
  matrix_free.reinit(mapping, dof_handler, constraints, quadrature, additional_data);

  auto const cell_operation = [&](IntegratorHost & integrator) {
    integrator.evaluate(HelmholtzKernel::evaluate);
    for(unsigned int q = 0; q < integrator.n_q_points; ++q)
    {
      integrator.submit_value(integrator.get_value(q), q);
      integrator.submit_gradient(integrator.get_gradient(q), q);
    }
    integrator.integrate(HelmholtzKernel::integrate);
  };

  Portable::VectorHost<Number> src, dst_reference, diagonal_reference;
  matrix_free.initialize_dof_vector(src);
  matrix_free.initialize_dof_vector(dst_reference);
  matrix_free.initialize_dof_vector(diagonal_reference);
  for(auto const i : src.locally_owned_elements())
    src(i) = std::sin(0.37 * i);

  matrix_free.template cell_loop<Portable::VectorHost<Number>, Portable::VectorHost<Number>>(
    [&](auto const & data, auto & dst, auto const & src_loop, auto const & range) {
      IntegratorHost integrator(data);
      for(unsigned int cell = range.first; cell < range.second; ++cell)
      {
        integrator.reinit(cell);
        integrator.read_dof_values(src_loop);
        cell_operation(integrator);
        integrator.distribute_local_to_global(dst);
      }
    },
    dst_reference,
    src,
    true);
  dealii::MatrixFreeTools::compute_diagonal<dim,
                                            degree,
                                            degree + 1,
                                            n_components,
                                            Number,
                                            dealii::VectorizedArray<Number>>(matrix_free,
                                                                             diagonal_reference,
                                                                             cell_operation);
  for(unsigned int const i : matrix_free.get_constrained_dofs())
  {
    dst_reference.local_element(i)      = src.local_element(i);
    diagonal_reference.local_element(i) = 1.0;
  }

  // GPU
  Portable::VectorDevice<Number> src_device, dst_device;
  device_operator.initialize_dof_vector(src_device);
  device_operator.initialize_dof_vector(dst_device);
  device_operator.get_group_partitioner().copy_to_device(src_device, src);
  device_operator.vmult(dst_device, src_device);

  Portable::VectorHost<Number> dst(src), diagonal(src);
  device_operator.get_group_partitioner().copy_to_host(dst, dst_device);
  device_operator.get_group_partitioner().copy_to_host(
    diagonal, device_operator.get_inverse_diagonal()->get_vector());
  for(unsigned int i = 0; i < diagonal.locally_owned_size(); ++i)
    diagonal.local_element(i) = Number(1.0) / diagonal.local_element(i);

  double const tolerance = std::is_same_v<Number, double> ? 1.e-12 : 1.e-5;

  auto const check = [&](std::string const &                  name,
                         Portable::VectorHost<Number> &       vector,
                         Portable::VectorHost<Number> const & reference) {
    double const norm = reference.l2_norm();
    vector -= reference;
    double const error = vector.l2_norm() / norm;
    pcout << "  " << name << (error < tolerance ? " ok" : " WRONG") << std::endl;
    if(not(error < tolerance))
      pcout << "    error " << error << std::endl;
  };

  check("operator", dst, dst_reference);
  // deal.II neglects the coupling between both sides of a periodic boundary in the same cell. The
  // diagonal is only used for preconditioning.
  if(n_subdivisions > 1 or n_refine_global > 0)
    check("diagonal", diagonal, diagonal_reference);
}

int
main(int argc, char ** argv)
{
  dealii::Utilities::MPI::MPI_InitFinalize mpi(argc, argv, 1);

  // the message is checked by the test
  dealii::deal_II_exceptions::disable_abort_on_exception();

  test<2, 1, 1, double>(2, 2, LocalRefinement::None);
  test<2, 4, 1, double>(3, 1, LocalRefinement::Symmetric);
  test<2, 3, 2, double>(2, 2, LocalRefinement::Symmetric);
  test<3, 2, 1, double>(2, 1, LocalRefinement::Symmetric);
  test<3, 3, 1, float>(2, 1, LocalRefinement::Symmetric);
  test<3, 1, 3, double>(2, 1, LocalRefinement::Symmetric);
  test<3, 2, 3, double>(3, 0, LocalRefinement::Symmetric);
  test<3, 3, 3, float>(2, 1, LocalRefinement::None);

  // both sides of the periodic boundary belong to the same cell
  test<2, 3, 1, double>(1, 0, LocalRefinement::None);
  test<3, 2, 3, double>(1, 0, LocalRefinement::None);

  test<2, 2, 1, double>(2, 1, LocalRefinement::Asymmetric);
  test<3, 2, 3, double>(2, 1, LocalRefinement::Asymmetric);

  return 0;
}
