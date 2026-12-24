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

// Compares the conjugate gradient solver on the device (GPU, or CPU if deal.II is not compiled for
// a GPU) with a solver on the CPU: Poisson equation with continuous elements on a curved,
// adaptively refined mesh, with all preconditioners of the device solver and one applied on the
// CPU.

// deal.II
#include <deal.II/base/mpi.h>
#include <deal.II/distributed/tria.h>
#include <deal.II/dofs/dof_tools.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/mapping_q.h>
#include <deal.II/grid/grid_generator.h>
#include <deal.II/lac/solver_cg.h>
#include <deal.II/matrix_free/operators.h>
#include <deal.II/numerics/vector_tools.h>

// ExaDG
#include <exadg/poisson/device/solver.h>

using namespace ExaDG;

template<typename Number>
using VectorHost = dealii::LinearAlgebra::distributed::Vector<Number>;

template<typename Number>
class HostJacobi : public PreconditionerBase<Number>
{
public:
  HostJacobi(VectorHost<Number> const & inverse_diagonal) : inverse_diagonal(inverse_diagonal)
  {
  }

  void
  vmult(VectorHost<Number> & dst, VectorHost<Number> const & src) const final
  {
    dst = src;
    dst.scale(inverse_diagonal);
  }

  void
  update() final
  {
  }

private:
  VectorHost<Number> const & inverse_diagonal;
};

template<int dim, int degree, typename Number>
void
test()
{
  MPI_Comm const             mpi_comm = MPI_COMM_WORLD;
  dealii::ConditionalOStream pcout(std::cout,
                                   dealii::Utilities::MPI::this_mpi_process(mpi_comm) == 0);

  dealii::parallel::distributed::Triangulation<dim> triangulation(mpi_comm);
  dealii::GridGenerator::hyper_ball(triangulation);
  triangulation.refine_global(dim == 2 ? 3 : 1);
  for(auto const & cell : triangulation.active_cell_iterators())
    if(cell->is_locally_owned() and cell->center()[0] > 0.3)
      cell->set_refine_flag();
  triangulation.execute_coarsening_and_refinement();

  dealii::MappingQ<dim> const mapping(degree);
  dealii::FE_Q<dim> const     fe(degree);
  dealii::DoFHandler<dim>     dof_handler(triangulation);
  dof_handler.distribute_dofs(fe);

  dealii::AffineConstraints<Number> constraints(
    dof_handler.locally_owned_dofs(), dealii::DoFTools::extract_locally_relevant_dofs(dof_handler));
  dealii::DoFTools::make_hanging_node_constraints(dof_handler, constraints);
  dealii::DoFTools::make_zero_boundary_constraints(dof_handler, 0, constraints);
  constraints.close();

  // reference solution on the CPU
  auto matrix_free = std::make_shared<dealii::MatrixFree<dim, Number>>();
  typename dealii::MatrixFree<dim, Number>::AdditionalData additional_data;
  additional_data.mapping_update_flags = dealii::update_gradients | dealii::update_JxW_values;
  matrix_free->reinit(
    mapping, dof_handler, constraints, dealii::QGauss<1>(degree + 1), additional_data);

  dealii::MatrixFreeOperators::LaplaceOperator<dim, degree, degree + 1, 1, VectorHost<Number>>
    laplace_operator;
  laplace_operator.initialize(matrix_free);
  laplace_operator.compute_diagonal();

  VectorHost<Number> rhs, solution_reference;
  matrix_free->initialize_dof_vector(rhs);
  matrix_free->initialize_dof_vector(solution_reference);
  // constrained entries are zero
  dealii::VectorTools::create_right_hand_side(mapping,
                                              dof_handler,
                                              dealii::QGauss<dim>(degree + 1),
                                              dealii::Functions::ConstantFunction<dim, Number>(1.0),
                                              rhs,
                                              constraints);

  double const tolerance = std::is_same_v<Number, double> ? 1.e-12 : 1.e-5;

  dealii::ReductionControl             solver_control(1e4, 1.e-20, tolerance);
  dealii::SolverCG<VectorHost<Number>> solver_cg(solver_control);
  VectorHost<Number> const &           inverse_diagonal =
    laplace_operator.get_matrix_diagonal_inverse()->get_vector();
  solver_cg.solve(laplace_operator,
                  solution_reference,
                  rhs,
                  *laplace_operator.get_matrix_diagonal_inverse());

  pcout << dim << "D, degree " << degree << ", "
        << (std::is_same_v<Number, double> ? "double" : "float") << ":" << std::endl;

  auto const run = [&](Poisson::Preconditioner const               preconditioner,
                       std::shared_ptr<PreconditionerBase<Number>> preconditioner_host,
                       std::string const &                         name) {
    Poisson::Parameters param;
    param.degree                      = degree;
    param.mapping_degree_coarse_grids = degree;
    param.solver_data                 = SolverData(1e4, 1.e-20, tolerance, LinearSolver::CG);
    param.preconditioner              = preconditioner;

    auto const solver =
      Poisson::create_device_solver<dim, 1, Number>(*matrix_free,
                                                    0,
                                                    0,
                                                    constraints,
                                                    {{0, dealii::ComponentMask()}},
                                                    {},
                                                    param,
                                                    preconditioner_host);

    VectorHost<Number> solution(rhs);
    solution                        = 0.0;
    unsigned int const n_iterations = solver->solve(solution, rhs);

    solution -= solution_reference;
    double const error = solution.l2_norm() / solution_reference.l2_norm();

    // The number of iterations of point Jacobi has to be the same as on the CPU except for
    // round-off.
    bool const iterations_ok =
      preconditioner == Poisson::Preconditioner::PointJacobi ?
        std::abs(int(n_iterations) - int(solver_control.last_step())) <= 2 :
      preconditioner == Poisson::Preconditioner::Multigrid ? n_iterations <= 15 :
                                                             true;

    pcout << "  " << name << ": solution " << (error < 1.e2 * tolerance ? "ok" : "WRONG")
          << ", iterations " << (iterations_ok ? "ok" : "WRONG") << std::endl;
    if(error >= 1.e2 * tolerance or not(iterations_ok))
      pcout << "    error " << error << ", iterations " << n_iterations << ", reference "
            << solver_control.last_step() << std::endl;
  };

  run(Poisson::Preconditioner::None, nullptr, "None");
  run(Poisson::Preconditioner::PointJacobi, nullptr, "PointJacobi");
  run(Poisson::Preconditioner::PointJacobi,
      std::make_shared<HostJacobi<Number>>(inverse_diagonal),
      "PointJacobi on the CPU");
  run(Poisson::Preconditioner::Multigrid, nullptr, "Multigrid");
}

int
main(int argc, char ** argv)
{
  dealii::Utilities::MPI::MPI_InitFinalize mpi(argc, argv, 1);

  test<2, 1, double>();
  test<2, 3, double>();
  test<2, 6, double>();
  test<2, 2, float>();
  test<3, 2, double>();
  test<3, 4, double>();
  test<3, 3, float>();

  return 0;
}
