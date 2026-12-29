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

// Penalty term of an immersed obstacle. For all types of cells and non-affine
// cells, we check that
//  - the bilinear form of the seed points is equal to the sum over the points
//    computed with the shape functions, for few points per cell (evaluation in
//    the points) and many points per cell (matrix),
//  - the right-hand side is the bilinear form with the velocity of the
//    obstacle,
//  - the force is the sum of the forces in the points,
//  - the matrix of a cell yields the bilinear form,
//  - seed points in the quadrature points are equal to a mask,
//  - the inverse of the mass matrix plus the scaled bilinear form is correct,
//    and
//  - points on faces are considered once.

// deal.II
#include <deal.II/base/conditional_ostream.h>
#include <deal.II/base/mpi.h>
#include <deal.II/grid/grid_tools.h>
#include <deal.II/numerics/vector_tools_evaluate.h>

// ExaDG
#include <exadg/grid/grid_utilities.h>
#include <exadg/grid/hyper_rectangle.h>
#include <exadg/incompressible_navier_stokes/spatial_discretization/operators/immersed_obstacle_inverse_mass.h>
#include <exadg/incompressible_navier_stokes/spatial_discretization/operators/immersed_obstacle_kernel.h>
#include <exadg/matrix_free/integrators_mixed.h>
#include <exadg/matrix_free/matrix_free_data.h>
#include <exadg/operators/finite_element.h>
#include <exadg/operators/quadrature.h>

using namespace ExaDG;

template<int dim>
class Points : public IncNS::ImmersedObstacle<dim>
{
public:
  IncNS::ImmersedObstaclePoints<dim> points;

  IncNS::ImmersedObstacleType
  get_type() const final
  {
    return IncNS::ImmersedObstacleType::SeedPoints;
  }

  IncNS::ImmersedObstaclePoints<dim>
  get_points(double const) const final
  {
    return points;
  }

  void
  add(dealii::Point<dim> const & p, double const coefficient)
  {
    points.positions.push_back(p);
    points.coefficients.push_back(coefficient);
    points.volumes.push_back(1.0);
    points.velocities.push_back(get_velocity(p));
  }

  static dealii::Tensor<1, dim>
  get_velocity(dealii::Point<dim> const & p)
  {
    dealii::Tensor<1, dim> velocity;
    for(unsigned int d = 0; d < dim; ++d)
      velocity[d] = std::sin(p[(d + 1) % dim]) + d;
    return velocity;
  }
};

template<int dim>
class Mask : public IncNS::ImmersedObstacle<dim>
{
public:
  static double
  get_sigma(dealii::Point<dim> const & p)
  {
    return p[0] > 0.4 ? 1.0 + p[1] : 0.0;
  }

  IncNS::ImmersedObstacleType
  get_type() const final
  {
    return IncNS::ImmersedObstacleType::Mask;
  }

  double
  get_coefficient(dealii::Point<dim> const & p, double const) const final
  {
    return get_sigma(p);
  }

  dealii::Tensor<1, dim>
  get_velocity(dealii::Point<dim> const & p, double const) const final
  {
    return Points<dim>::get_velocity(p);
  }
};

template<typename VectorType>
void
fill(VectorType & vector, double const factor)
{
  for(auto const i : vector.locally_owned_elements())
    vector(i) = std::sin(1.0 + factor * i);
}

template<int dim, typename Number>
void
test(ElementType const element_type, unsigned int const degree, MPI_Comm const & mpi_comm)
{
  using VectorType = dealii::LinearAlgebra::distributed::Vector<Number>;
  using Kernel     = IncNS::Operators::ImmersedObstacleKernel<dim, Number>;

  unsigned int const         rank = dealii::Utilities::MPI::this_mpi_process(mpi_comm);
  dealii::ConditionalOStream pcout(std::cout, rank == 0);

  double const tolerance = std::is_same_v<Number, double> ? 1.e-11 : 1.e-4;

  auto const check = [&](std::string const & name, double const a, double const b) {
    double const error = std::abs(a - b) / std::abs(b);
    if(error < tolerance)
      pcout << "    " << name << ": OK" << std::endl;
    else
      pcout << "    " << name << ": FAIL, " << a << " instead of " << b << std::endl;
  };

  GridData grid_data;
  grid_data.element_type       = element_type;
  grid_data.triangulation_type = element_type == ElementType::Hypercube ?
                                   TriangulationType::Distributed :
                                   TriangulationType::FullyDistributed;
  grid_data.n_refine_global    = 1;

  Grid<dim> grid;
  GridUtilities::create_triangulation<dim>(
    grid,
    mpi_comm,
    grid_data,
    [&](
      dealii::Triangulation<dim> & tria,
      std::vector<
        dealii::GridTools::PeriodicFacePair<typename dealii::Triangulation<dim>::cell_iterator>> &,
      unsigned int const global_refinements,
      std::vector<unsigned int> const &) {
      dealii::Point<dim> p1, p2;
      for(unsigned int d = 0; d < dim; ++d)
        p2[d] = 1.0;
      std::vector<unsigned int> repetitions(dim, 2);
      if(element_type == ElementType::Mixed)
        repetitions[dim - 1] = 4;
      create_subdivided_hyper_rectangle(tria, repetitions, p1, p2, element_type, true);
      tria.refine_global(element_type == ElementType::Mixed and dim == 3 ? 0 : global_refinements);

      dealii::GridTools::transform(
        [](dealii::Point<dim> const & p) {
          dealii::Point<dim> q = p;
          q[0] *= 1.0 + 0.3 * p[1];
          return q;
        },
        tria);
    },
    {});

  std::shared_ptr<dealii::Mapping<dim>> mapping;
  GridUtilities::create_mapping(mapping, element_type, 1);

  auto const fe = create_finite_element<dim>(element_type, true, dim, degree);

  dealii::DoFHandler<dim> dof_handler(*grid.triangulation);
  distribute_dofs(dof_handler, *fe);

  pcout << "  dim = " << dim << ", " << dealii::Utilities::to_string(sizeof(Number) * 8)
        << " bit, element type = " << static_cast<int>(element_type) << ", degree = " << degree
        << std::endl;

  dealii::AffineConstraints<Number> constraints;
  constraints.close();

  auto const quadrature = create_quadrature<dim>(element_type, degree + 1);

  MatrixFreeData<dim, Number> matrix_free_data;
  matrix_free_data.append_mapping_flags(Kernel::get_mapping_flags());
  matrix_free_data.insert_dof_handler(&dof_handler, "dof");
  matrix_free_data.insert_constraint(&constraints, "dof");
  matrix_free_data.insert_quadrature(*quadrature, "quad");

  dealii::MatrixFree<dim, Number> matrix_free;
  matrix_free.reinit(*mapping,
                     matrix_free_data.get_dof_handler_vector(),
                     matrix_free_data.get_constraint_vector(),
                     matrix_free_data.get_quadrature_vector(),
                     matrix_free_data.data);

  VectorType u, v, dst, reference;
  matrix_free.initialize_dof_vector(u);
  matrix_free.initialize_dof_vector(v);
  matrix_free.initialize_dof_vector(dst);
  matrix_free.initialize_dof_vector(reference);
  fill(u, 1.7);
  fill(v, 0.3);

  // points in the interior of the cells, provided by a process that does in general not own them
  for(unsigned int const n_points : {2, 40})
  {
    auto obstacle = std::make_shared<Points<dim>>();
    for(auto const & cell : grid.triangulation->active_cell_iterators())
    {
      if(not cell->is_locally_owned() or cell->center()[0] < 0.4)
        continue;

      dealii::Point<dim> const center = cell->reference_cell().barycenter();
      for(unsigned int i = 0; i < n_points; ++i)
      {
        dealii::Point<dim> p = center;
        for(unsigned int d = 0; d < dim; ++d)
          p[d] += 0.1 * std::sin(1.0 + 3.7 * i + 1.3 * d);
        obstacle->add(mapping->transform_unit_to_real_cell(cell, p), 1.0 + 0.1 * i);
      }
    }

    auto const all_points =
      dealii::Utilities::MPI::all_gather(mpi_comm, obstacle->points.positions);
    auto const all_coefficients =
      dealii::Utilities::MPI::all_gather(mpi_comm, obstacle->points.coefficients);
    unsigned int const source = (rank + 1) % dealii::Utilities::MPI::n_mpi_processes(mpi_comm);
    obstacle->points          = IncNS::ImmersedObstaclePoints<dim>();
    for(unsigned int i = 0; i < all_points[source].size(); ++i)
      obstacle->add(all_points[source][i], all_coefficients[source][i]);

    Kernel kernel;
    kernel.reinit(matrix_free, 0, 0, obstacle);

    dst = 0.0;
    kernel.apply_add(dst, u);
    double const value = v * dst;

    dst = 0.0;
    kernel.rhs_add(dst);
    double const value_rhs = v * dst;

    dealii::Tensor<1, dim> const force = kernel.calculate_force(u);

    auto const &                                       points = obstacle->points;
    dealii::Utilities::MPI::RemotePointEvaluation<dim> rpe;
    u.update_ghost_values();
    v.update_ghost_values();
    auto const u_points =
      dealii::VectorTools::point_values<dim>(*mapping, dof_handler, u, points.positions, rpe);
    auto const v_points = dealii::VectorTools::point_values<dim>(rpe, dof_handler, v);
    u.zero_out_ghost_values();
    v.zero_out_ghost_values();

    std::vector<double> sum(3, 0.0);
    for(unsigned int p = 0; p < u_points.size(); ++p)
    {
      for(unsigned int d = 0; d < dim; ++d)
      {
        sum[0] += points.coefficients[p] * u_points[p][d] * v_points[p][d];
        sum[1] += points.coefficients[p] * points.velocities[p][d] * v_points[p][d];
      }
      sum[2] += points.coefficients[p] * (u_points[p][dim - 1] - points.velocities[p][dim - 1]);
    }
    dealii::Utilities::MPI::sum(sum, mpi_comm, sum);

    std::string const suffix = " (" + std::to_string(n_points) + " points per cell)";
    check("bilinear form" + suffix, value, sum[0]);
    check("right-hand side" + suffix, value_rhs, sum[1]);
    check("force" + suffix, force[dim - 1], sum[2]);

    // matrices of the cells
    double                                sum_matrix = 0.0;
    CellIntegratorMixed<dim, dim, Number> integrator_u(matrix_free, 0, 0);
    CellIntegratorMixed<dim, dim, Number> integrator_v(matrix_free, 0, 0);
    for(unsigned int cell = 0; cell < matrix_free.n_cell_batches(); ++cell)
    {
      if(not kernel.is_covered(cell))
        continue;
      integrator_u.reinit(cell);
      integrator_v.reinit(cell);
      integrator_u.gather_evaluate(u, dealii::EvaluationFlags::values);
      integrator_v.gather_evaluate(v, dealii::EvaluationFlags::values);
      for(unsigned int lane = 0; lane < matrix_free.n_active_entries_per_cell_batch(cell); ++lane)
      {
        auto const matrix = kernel.get_matrix(cell, lane);
        for(unsigned int q = 0; q < matrix.m(); ++q)
          for(unsigned int r = 0; r < matrix.n(); ++r)
            for(unsigned int d = 0; d < dim; ++d)
              sum_matrix += integrator_v.get_value(q)[d][lane] * matrix(q, r) *
                            integrator_u.get_value(r)[d][lane];
      }
    }
    check("matrices" + suffix, dealii::Utilities::MPI::sum(sum_matrix, mpi_comm), sum[0]);
  }

  // seed points in the quadrature points
  {
    auto                                  points = std::make_shared<Points<dim>>();
    CellIntegratorMixed<dim, dim, Number> integrator(matrix_free, 0, 0);
    for(unsigned int cell = 0; cell < matrix_free.n_cell_batches(); ++cell)
    {
      integrator.reinit(cell);
      for(unsigned int q = 0; q < integrator.get().n_q_points; ++q)
        for(unsigned int lane = 0; lane < matrix_free.n_active_entries_per_cell_batch(cell); ++lane)
        {
          dealii::Point<dim> p;
          for(unsigned int d = 0; d < dim; ++d)
            p[d] = integrator.quadrature_point(q)[d][lane];
          double const sigma = Mask<dim>::get_sigma(p);
          if(sigma > 0.0)
            points->add(p, sigma * integrator.get().JxW(q)[lane]);
        }
    }

    std::array<double, 2> values, values_rhs;
    for(unsigned int i = 0; i < 2; ++i)
    {
      std::shared_ptr<IncNS::ImmersedObstacle<dim> const> obstacle = points;
      if(i == 1)
        obstacle = std::make_shared<Mask<dim>>();
      Kernel kernel;
      kernel.reinit(matrix_free, 0, 0, obstacle);
      dst = 0.0;
      kernel.apply_add(dst, u);
      values[i] = v * dst;
      dst       = 0.0;
      kernel.rhs_add(dst);
      values_rhs[i] = v * dst;
    }
    check("mask, bilinear form", values[0], values[1]);
    check("mask, right-hand side", values_rhs[0], values_rhs[1]);
  }

  // inverse of the mass matrix plus the bilinear form divided by alpha
  {
    MassOperatorData<dim, Number>  mass_data;
    MassOperator<dim, dim, Number> mass_operator;
    mass_operator.initialize(matrix_free, constraints, mass_data);

    InverseMassOperatorData<Number> inverse_mass_data;
    if(element_type != ElementType::Hypercube)
      inverse_mass_data.parameters.implementation_type = InverseMassType::BlockMatrices;
    InverseMassOperator<dim, dim, Number> inverse_mass_operator;
    inverse_mass_operator.initialize(matrix_free, inverse_mass_data);

    auto kernel = std::make_shared<Kernel>();
    kernel->reinit(matrix_free, 0, 0, std::make_shared<Mask<dim>>());

    typename IncNS::ImmersedObstacleInverseMass<dim, Number>::Data data;
    // compare with the global solver
    std::array<VectorType, 2> solutions;
    double const              alpha = 0.1;
    for(unsigned int i = 0; i < 2; ++i)
    {
      data.space_is_l2_conforming = i == 0;
      data.solver_data =
        SolverData(1000, 1.e-20, std::is_same_v<Number, double> ? 1.e-13 : 1.e-6, LinearSolver::CG);
      IncNS::ImmersedObstacleInverseMass<dim, Number> inverse(
        matrix_free, mass_operator, inverse_mass_operator, kernel, data);
      inverse.set_scaling_factor_mass(alpha);
      inverse.update();
      solutions[i].reinit(u);
      inverse.vmult(solutions[i], u);

      mass_operator.vmult(dst, solutions[i]);
      kernel->apply_add(dst, solutions[i], 1.0 / alpha);
      dst -= u;
      check(i == 0 ? "inverse, cell matrices" : "inverse, global solver",
            1.0 + dst.l2_norm() / u.l2_norm(),
            1.0);
    }
  }

  // points on vertices and faces
  {
    auto points = std::make_shared<Points<dim>>();
    if(rank == 0)
    {
      for(double const y : {0.0, 0.25, 0.5, 0.6, 1.0})
      {
        dealii::Point<dim> p;
        for(unsigned int d = 0; d < dim; ++d)
          p[d] = 0.5;
        p[1] = y;
        p[0] *= 1.0 + 0.3 * p[1];
        points->add(p, 1.0);
      }
    }
    Kernel kernel;
    kernel.reinit(matrix_free, 0, 0, points);
    // sum of the coefficients
    dst                                = 0.0;
    dealii::Tensor<1, dim> const force = kernel.calculate_force(dst);
    double                       sum   = 0.0;
    for(auto const & velocity : points->points.velocities)
      sum -= velocity[dim - 1];
    check("points on faces", force[dim - 1], dealii::Utilities::MPI::sum(sum, mpi_comm));
  }
}

int
main(int argc, char ** argv)
{
  dealii::Utilities::MPI::MPI_InitFinalize mpi(argc, argv, 1);

  try
  {
    for(ElementType const type : {ElementType::Hypercube, ElementType::Simplex, ElementType::Mixed})
    {
      test<2, double>(type, 2, MPI_COMM_WORLD);
      test<3, double>(type, 2, MPI_COMM_WORLD);
    }
    test<2, double>(ElementType::Hypercube, 3, MPI_COMM_WORLD);
    test<2, float>(ElementType::Hypercube, 3, MPI_COMM_WORLD);
  }
  catch(std::exception const & exc)
  {
    std::cerr << exc.what() << std::endl;
    return 1;
  }
  return 0;
}
