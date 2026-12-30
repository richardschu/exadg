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

// Compares operators defined by a kernel on the device (GPU, or CPU if deal.II is not compiled for
// a GPU) with the same operators evaluated by dealii::FEEvaluation on the CPU, on a curved,
// adaptively refined mesh: a scalar operator with values, gradients and a variable coefficient, and
// a vector-valued operator with symmetric gradients and divergence. The latter is also tested with
// a vanishing normal component on the curved boundary, which couples the components.

// deal.II
#include <deal.II/base/conditional_ostream.h>
#include <deal.II/base/mpi.h>
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/distributed/tria.h>
#include <deal.II/dofs/dof_tools.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_system.h>
#include <deal.II/fe/mapping_q.h>
#include <deal.II/fe/mapping_q_cache.h>
#include <deal.II/grid/grid_generator.h>
#include <deal.II/matrix_free/fe_evaluation.h>
#include <deal.II/matrix_free/matrix_free.h>
#include <deal.II/matrix_free/tools.h>
#include <deal.II/numerics/vector_tools_constraints.h>

// ExaDG
#include <exadg/matrix_free/portable/cell_operator.h>

using namespace ExaDG;

typedef dealii::EvaluationFlags::EvaluationFlags Flags;

// (v, u) + (grad(v), k grad(u)) with a coefficient that depends on the quadrature point only (it is
// not smooth, since the order of the cells is different on the CPU)
struct HelmholtzKernel
{
  static constexpr Flags evaluate =
    dealii::EvaluationFlags::values | dealii::EvaluationFlags::gradients;
  static constexpr Flags integrate = evaluate;

  Kokkos::View<double *, dealii::MemorySpace::Default::kokkos_space> coefficient;

  template<typename Integrator>
  DEAL_II_HOST_DEVICE void
  operator()(Integrator & integrator, int const q) const
  {
    auto const value    = integrator.get_value(q);
    auto const gradient = integrator.get_gradient(q);

    typedef std::remove_cv_t<decltype(value)> Number;
    Number const k = coefficient(Portable::get_quadrature_point(integrator, q).q);

    integrator.submit_value(value, q);
    integrator.submit_gradient(k * gradient, q);
  }
};

// (sym_grad(v), sym_grad(u)) + (div(v), div(u))
struct ElasticityKernel
{
  static constexpr Flags evaluate  = dealii::EvaluationFlags::gradients;
  static constexpr Flags integrate = dealii::EvaluationFlags::gradients;

  template<typename Integrator>
  DEAL_II_HOST_DEVICE void
  operator()(Integrator & integrator, int const q) const
  {
    auto       stress     = integrator.get_symmetric_gradient(q);
    auto const divergence = trace(stress);
    for(int d = 0; d < Integrator::dimension; ++d)
      stress[d][d] += divergence;
    integrator.submit_symmetric_gradient(stress, q);
  }
};

template<int dim, int degree, int n_q_points_1d, int n_components, typename Number>
void
test(bool const constrain_normal_component_only = false)
{
  MPI_Comm const             mpi_comm = MPI_COMM_WORLD;
  dealii::ConditionalOStream pcout(std::cout,
                                   dealii::Utilities::MPI::this_mpi_process(mpi_comm) == 0);

  typedef std::conditional_t<n_components == 1, HelmholtzKernel, ElasticityKernel> Kernel;
  typedef dealii::FEEvaluation<dim, degree, n_q_points_1d, n_components, Number>   IntegratorHost;

  dealii::parallel::distributed::Triangulation<dim> triangulation(mpi_comm);
  dealii::GridGenerator::hyper_ball(triangulation);
  triangulation.refine_global(dim == 2 ? 2 : 1);
  for(auto const & cell : triangulation.active_cell_iterators())
    if(cell->is_locally_owned() and cell->center()[0] > 0.3)
      cell->set_refine_flag();
  triangulation.execute_coarsening_and_refinement();

  dealii::MappingQ<dim> const mapping(degree);
  dealii::FESystem<dim> const fe_system{dealii::FE_Q<dim>{degree}, n_components};
  dealii::DoFHandler<dim>     dof_handler(triangulation);
  if constexpr(n_components == 1)
    dof_handler.distribute_dofs(dealii::FE_Q<dim>(degree));
  else
    dof_handler.distribute_dofs(fe_system);

  dealii::AffineConstraints<Number> constraints(
    dof_handler.locally_owned_dofs(), dealii::DoFTools::extract_locally_relevant_dofs(dof_handler));
  dealii::DoFTools::make_hanging_node_constraints(dof_handler, constraints);
  dealii::AffineConstraints<Number> constraints_all_components(constraints);
  dealii::DoFTools::make_zero_boundary_constraints(dof_handler, 0, constraints_all_components);
  constraints_all_components.close();
  if(constrain_normal_component_only)
    dealii::VectorTools::compute_no_normal_flux_constraints(
      dof_handler, 0 /* first_vector_component */, {0} /* boundary ID */, constraints, mapping);
  else
    dealii::DoFTools::make_zero_boundary_constraints(dof_handler, 0, constraints);
  constraints.close();

  dealii::QGauss<1> const quadrature(n_q_points_1d);

  // CPU
  dealii::MatrixFree<dim, Number>                          matrix_free;
  typename dealii::MatrixFree<dim, Number>::AdditionalData additional_data;
  additional_data.mapping_update_flags =
    dealii::update_values | dealii::update_gradients | dealii::update_JxW_values;
  matrix_free.reinit(mapping, dof_handler, constraints, quadrature, additional_data);

  auto const coefficient = [](unsigned int const q) { return 1.0 + 0.1 * (q % 7); };

  auto const cell_operation = [&](IntegratorHost & integrator) {
    integrator.evaluate(Kernel::evaluate);
    for(unsigned int q = 0; q < integrator.n_q_points; ++q)
    {
      if constexpr(n_components == 1)
      {
        integrator.submit_value(integrator.get_value(q), q);
        integrator.submit_gradient(dealii::make_vectorized_array<Number>(Number(coefficient(q))) *
                                     integrator.get_gradient(q),
                                   q);
      }
      else
      {
        auto       stress     = integrator.get_symmetric_gradient(q);
        auto const divergence = trace(stress);
        for(unsigned int d = 0; d < dim; ++d)
          stress[d][d] += divergence;
        integrator.submit_symmetric_gradient(stress, q);
      }
    }
    integrator.integrate(Kernel::integrate);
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
                                            n_q_points_1d,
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

  // device
  Kernel kernel;
  if constexpr(n_components == 1)
  {
    unsigned int const n_q_points = dealii::Utilities::pow(n_q_points_1d, dim);
    kernel.coefficient            = decltype(kernel.coefficient)("coefficient", n_q_points);
    auto const coefficient_host   = Kokkos::create_mirror_view(kernel.coefficient);
    for(unsigned int q = 0; q < n_q_points; ++q)
      coefficient_host(q) = coefficient(q);
    Kokkos::deep_copy(kernel.coefficient, coefficient_host);
  }

  Portable::CellOperator<dim, degree, n_components, Number, Kernel, n_q_points_1d> device_operator;
  device_operator.initialize(mapping, dof_handler, constraints, quadrature, kernel);
  device_operator.calculate_inverse_diagonal();

  Portable::VectorDevice<Number> src_device, dst_device;
  device_operator.initialize_dof_vector(src_device);
  device_operator.initialize_dof_vector(dst_device);
  device_operator.get_group_partitioner().copy_to_device(src_device, src);
  device_operator.vmult(dst_device, src_device);

  Portable::VectorHost<Number> dst(src), diagonal(src);
  device_operator.get_group_partitioner().copy_to_host(dst, dst_device);
  device_operator.get_group_partitioner().copy_to_host(
    diagonal, device_operator.get_inverse_diagonal()->get_vector());

  double tolerance = std::is_same_v<Number, double> ? 1.e-12 : 1.e-5;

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

  pcout << dim << "D, degree " << degree << ", " << n_q_points_1d << " points, " << n_components
        << " component(s), " << (std::is_same_v<Number, double> ? "double" : "float")
        << (constrain_normal_component_only ? ", normal component constrained" : "") << ":"
        << std::endl;
  check("operator", dst, dst_reference);
  for(unsigned int i = 0; i < diagonal.locally_owned_size(); ++i)
    diagonal.local_element(i) = Number(1.0) / diagonal.local_element(i);
  check("diagonal", diagonal, diagonal_reference);

  if(constrain_normal_component_only)
  {
    // The operator does not change the source vector.
    Portable::VectorHost<Number> src_copy(src);
    device_operator.get_group_partitioner().copy_to_host(src_copy, src_device);
    check("source vector", src_copy, src);

    // change the constraints
    device_operator.initialize(matrix_free, constraints_all_components, 0, 0, kernel);
    device_operator.reinit_constraints(matrix_free, constraints);
    device_operator.vmult(dst_device, src_device);
    device_operator.get_group_partitioner().copy_to_host(dst, dst_device);
    check("operator, new constraints", dst, dst_reference);
  }

  // Geometry copied from a CPU object with another number type. The mesh of the first setup is
  // stretched, i.e. the result is only correct if the geometry is updated.
  typedef std::conditional_t<std::is_same_v<Number, double>, float, double> NumberOther;

  dealii::AffineConstraints<NumberOther> constraints_other;
  constraints_other.copy_from(constraints);
  typename dealii::MatrixFree<dim, NumberOther>::AdditionalData additional_data_other;
  additional_data_other.mapping_update_flags = additional_data.mapping_update_flags;

  dealii::MappingQCache<dim> mapping_stretched(degree);
  mapping_stretched.initialize(
    mapping,
    triangulation,
    [](auto const &, dealii::Point<dim> const & p) { return dealii::Point<dim>(0.1 * p); },
    true);

  dealii::MatrixFree<dim, NumberOther> matrix_free_other;
  matrix_free_other.reinit(
    mapping_stretched, dof_handler, constraints_other, quadrature, additional_data_other);
  device_operator.initialize(matrix_free_other, constraints, 0, 0, kernel);
  matrix_free_other.update_mapping(mapping);
  device_operator.update_geometry(matrix_free_other);
  device_operator.vmult(dst_device, src_device);
  device_operator.get_group_partitioner().copy_to_host(dst, dst_device);

  // the geometry has the lower accuracy of both number types
  tolerance = 1.e-5;
  check("operator, updated geometry of other number type", dst, dst_reference);
}

int
main(int argc, char ** argv)
{
  dealii::Utilities::MPI::MPI_InitFinalize mpi(argc, argv, 1);

  test<2, 1, 2, 1, double>();
  test<2, 4, 5, 1, double>();
  test<2, 3, 4, 2, double>();
  test<3, 2, 3, 1, double>();
  test<3, 2, 4, 1, double>(); // more quadrature points
  test<3, 3, 4, 1, float>();
  test<3, 2, 3, 3, double>();
  test<3, 3, 4, 3, float>();

  test<2, 2, 3, 2, double>(true);
  test<3, 1, 2, 3, double>(true);
  test<3, 2, 3, 3, double>(true);
  test<3, 3, 4, 3, float>(true);

  return 0;
}
