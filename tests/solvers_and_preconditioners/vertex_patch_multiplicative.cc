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
 * Multiplicative combinations of the vertex patches (VertexPatchCombination)
 * and downwind ordering (VertexPatchOrdering):
 * - the residual vanishes on the patches of the last color,
 * - the matrix-free patch solvers give the same result as the direct solver,
 * - SymmetricMultiplicative is symmetric for the Laplace operator, and
 *   Multiplicative is not (negative control),
 * - iteration counts of CG (Laplace) and GMRES (convection-diffusion), where
 *   the opposite order (upwind) is the negative control for the downwind order,
 * - the order is recomputed in update() if the velocity changes,
 * - velocity at the vertices obtained from the momentum operator.
 */

#include "vertex_patch_test_utilities.h"

#include <deal.II/lac/solver_cg.h>
#include <deal.II/lac/solver_gmres.h>
#include <deal.II/numerics/vector_tools.h>

#include <exadg/operators/evaluate_at_vertices.h>
#include <exadg/solvers_and_preconditioners/preconditioners/vertex_patch_preconditioner.h>
#include <exadg/utilities/enum_utilities.h>

using namespace ExaDG;
using namespace ExaDG::VertexPatchTest;

typedef dealii::LinearAlgebra::distributed::Vector<double> VectorType;
typedef VertexPatchCombination                             Combination;
typedef VertexPatchOrdering                                Ordering;

unsigned int const invalid = dealii::numbers::invalid_unsigned_int;

/*
 * Convection-diffusion operator with transport velocity `sign` times the
 * velocity of the convective term for the ordering of the patches.
 */
template<int dim>
class ConvectionDiffusionOperator : public ConvDiff::CombinedOperator<dim, double>
{
public:
  std::vector<dealii::Tensor<1, dim>>
  get_transport_velocity_at_vertices() const final
  {
    std::vector<dealii::Tensor<1, dim>> velocity =
      ConvDiff::CombinedOperator<dim, double>::get_transport_velocity_at_vertices();
    for(auto & v : velocity)
      v *= sign;
    return velocity;
  }

  double sign = 1.0;
};

/*
 * Right-hand side A u with a function u, which does not depend on the
 * partitioning.
 */
template<int dim, typename Operator>
VectorType
create_rhs(Setup<dim, double> const & setup, Operator const & op)
{
  dealii::ScalarFunctionFromFunctionObject<dim> const function([](dealii::Point<dim> const & p) {
    double value = 1.0;
    for(unsigned int d = 0; d < dim; ++d)
      value *= std::sin(5.0 * p[d] + 1.0 + d) + std::cos(13.0 * p[d] * p[d]);
    return value;
  });

  VectorType u, rhs;
  op.initialize_dof_vector(u);
  op.initialize_dof_vector(rhs);
  dealii::VectorTools::interpolate(*setup.mapping, setup.dof_handler, function, u);
  op.vmult(rhs, u);
  return rhs;
}

template<typename Solver, typename Operator, typename Preconditioner>
unsigned int
solve(Operator const & op, VectorType const & rhs, Preconditioner const & preconditioner)
{
  VectorType x;
  op.initialize_dof_vector(x);

  dealii::ReductionControl control(200, 1.e-30, 1.e-6, false, false);

  typename Solver::AdditionalData additional_data;
  if constexpr(std::is_same_v<Solver, dealii::SolverGMRES<VectorType>>)
  {
    additional_data.right_preconditioning = true;
    additional_data.max_basis_size        = 100;
  }

  try
  {
    Solver solver(control, additional_data);
    solver.solve(op, x, rhs, preconditioner);
  }
  catch(dealii::SolverControl::NoConvergence const &)
  {
  }
  return control.last_step();
}

VertexPatchData
get_data(Combination const combination, Ordering const ordering = Ordering::Hash)
{
  VertexPatchData data;
  data.combination = combination;
  data.ordering    = ordering;
  return data;
}

template<typename VectorType>
double
relative_difference(VectorType const & a, VectorType const & b)
{
  VectorType diff = a;
  diff -= b;
  return diff.l2_norm() / b.l2_norm();
}

/*
 * Largest entry of src - A dst on the patches of the last color relative to
 * the largest entry of src.
 */
template<int dim, typename Operator>
double
residual_last_color(Setup<dim, double> const & setup,
                    Operator const &           op,
                    VectorType const &         dst,
                    VectorType const &         src)
{
  Schwarz::PatchLayout<dim, double> layout;
  layout.reinit(setup.matrix_free, op.get_dof_index(), Schwarz::PatchType::Vertex);

  Schwarz::PatchColoring<dim> coloring;
  coloring.reinit(layout);
  coloring.compute_colors();

  VectorType residual = src;
  op.vmult(residual, dst);
  residual.sadd(-1.0, 1.0, src);

  double max_residual = 0.0;
  for(unsigned int i = 0; i < layout.cell_patch.size(); ++i)
    if(layout.is_cell_valid(i / layout.n_copies) and
       coloring.get_colors()[layout.cell_patch[i]] == coloring.get_n_colors() - 1)
      for(unsigned int j = 0; j < layout.dofs_per_cell; ++j)
        max_residual = std::max(max_residual,
                                std::abs(residual.local_element(
                                  layout.cell_dof_start[i / layout.n_copies] + j)));

  return dealii::Utilities::MPI::max(max_residual, MPI_COMM_WORLD) / src.linfty_norm();
}

/*
 * Compares the matrix-free patch solvers with the direct solver.
 */
template<typename Operator>
void
check_patch_solvers(Operator const &                       op,
                    Combination const                      combination,
                    std::vector<VertexPatchSolver> const & solvers,
                    VectorType const &                     src,
                    dealii::ConditionalOStream const &     pcout)
{
  VectorType dst = src, reference = src;

  VertexPatchPreconditioner<Operator> direct(op, true, get_data(combination));
  direct.vmult(reference, src);

  for(auto const solver : solvers)
  {
    VertexPatchData data    = get_data(combination);
    data.solver             = solver;
    data.solver_data        = SolverData(200, 1.e-14, 1.e-12);
    data.multigrid.n_cycles = 60;

    VertexPatchPreconditioner<Operator> matrix_free(op, true, data);
    matrix_free.vmult(dst, src);
    pcout << "  " << Utilities::enum_to_string(combination) << ", "
          << Utilities::enum_to_string(solver) << ": "
          << check(relative_difference(dst, reference), 1e-7) << std::endl;
  }
}

template<int dim>
void
test_laplace(MeshType const     mesh_type,
             unsigned int const n_refinements,
             unsigned int const degree,
             ElementType const  element_type = ElementType::Hypercube)
{
  dealii::ConditionalOStream pcout(std::cout,
                                   dealii::Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0);

  Setup<dim, double> setup(mesh_type, n_refinements, degree, 1, invalid, false, element_type);
  pcout << "Laplace, " << to_string(mesh_type) << ", " << setup.describe() << std::endl;

  auto const op = create_laplace_operator<dim, double, 1>(setup);
  typedef Poisson::LaplaceOperator<dim, double, 1> Operator;

  VectorType x, y, Bx, By;
  for(auto * vector : {&x, &y, &Bx, &By})
    op->initialize_dof_vector(*vector);
  unsigned int const rank = dealii::Utilities::MPI::this_mpi_process(MPI_COMM_WORLD);
  fill_random(x, 2 * rank);
  fill_random(y, 2 * rank + 1);

  for(auto const combination : {Combination::Multiplicative, Combination::SymmetricMultiplicative})
  {
    VertexPatchPreconditioner<Operator> preconditioner(*op, true, get_data(combination));
    preconditioner.vmult(Bx, x);
    preconditioner.vmult(By, y);

    bool const is_symmetric = std::abs(Bx * y - x * By) < 1e-10 * Bx.l2_norm() * y.l2_norm();
    pcout << "  " << Utilities::enum_to_string(combination) << ": "
          << (is_symmetric ? "symmetric" : "not symmetric") << std::endl;

    if(combination == Combination::Multiplicative)
      pcout << "  Residual of last color: "
            << check(residual_last_color<dim>(setup, *op, Bx, x), 1e-11) << std::endl;
  }

  check_patch_solvers(*op,
                      Combination::SymmetricMultiplicative,
                      {VertexPatchSolver::CG, VertexPatchSolver::Multigrid},
                      x,
                      pcout);

  VectorType const rhs = create_rhs(setup, *op);
  for(auto const combination : {Combination::Additive, Combination::SymmetricMultiplicative})
  {
    VertexPatchPreconditioner<Operator> preconditioner(*op, true, get_data(combination));
    unsigned int const iterations = solve<dealii::SolverCG<VectorType>>(*op, rhs, preconditioner);
    pcout << "  CG, " << Utilities::enum_to_string(combination) << ": " << iterations
          << " iterations" << std::endl;
  }
  pcout << std::endl;
}

template<int dim>
void
test_convection_diffusion(MeshType const     mesh_type,
                          unsigned int const n_refinements,
                          unsigned int const degree,
                          ElementType const  element_type = ElementType::Hypercube)
{
  dealii::ConditionalOStream pcout(std::cout,
                                   dealii::Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0);

  Setup<dim, double> setup(mesh_type, n_refinements, degree, 1, invalid, false, element_type);
  pcout << "Convection-diffusion, " << to_string(mesh_type) << ", " << setup.describe()
        << std::endl;

  typedef ConvectionDiffusionOperator<dim> Operator;

  for(double const diffusivity : {1.0, 1.e-2, 1.e-4, 1.e-6})
  {
    auto const op = create_convection_diffusion_operator<dim, double, Operator>(setup,
                                                                                OperatorBaseData(),
                                                                                diffusivity);
    pcout << " Diffusivity " << diffusivity << std::endl;

    VectorType const rhs = create_rhs(setup, *op);

    if(diffusivity == 1.e-2)
      check_patch_solvers(*op, Combination::Multiplicative, {VertexPatchSolver::GMRES}, rhs, pcout);

    auto const print = [&](std::string const & name, auto const & preconditioner) {
      pcout << "  GMRES, " << name << ": "
            << solve<dealii::SolverGMRES<VectorType>>(*op, rhs, preconditioner) << " iterations"
            << std::endl;
    };

    for(auto const combination :
        {Combination::Additive, Combination::Multiplicative, Combination::SymmetricMultiplicative})
    {
      VertexPatchPreconditioner<Operator> preconditioner(*op, true, get_data(combination));
      print(Utilities::enum_to_string(combination), preconditioner);
    }

    VertexPatchData const data = get_data(Combination::Multiplicative, Ordering::Downwind);
    {
      VertexPatchPreconditioner<Operator> preconditioner(*op, true, data);
      print("Multiplicative, downwind", preconditioner);

      VectorType dst = rhs, reference = rhs;
      preconditioner.vmult(reference, rhs);

      // the order changes with the velocity
      op->sign = -1.0;
      preconditioner.update();
      print("Multiplicative, upwind", preconditioner);

      op->sign = 1.0;
      preconditioner.update();
      preconditioner.vmult(dst, rhs);
      pcout << "  Update of the order: " << check(relative_difference(dst, reference), 1e-12)
            << std::endl;
    }
  }
  pcout << std::endl;
}

/*
 * Velocity at the vertices for a linear velocity, which is represented exactly.
 */
template<int dim>
void
test_momentum_velocity(ElementType const element_type, unsigned int const level = invalid)
{
  dealii::ConditionalOStream pcout(std::cout,
                                   dealii::Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0);

  Setup<dim, double> setup(MeshType::Deformed, 1, 2, dim, level, false, element_type);

  IncNS::MomentumOperatorData<dim> data;
  data.dof_index          = 0;
  data.quad_index         = 0;
  data.convective_problem = true;
  data.bc                 = std::make_shared<IncNS::BoundaryDescriptorU<dim>>();

  IncNS::MomentumOperator<dim, double> op;
  op.initialize(setup.matrix_free, setup.constraints, data, *setup.mapping);

  dealii::VectorFunctionFromTensorFunctionObject<dim> const function(
    [](dealii::Point<dim> const & p) {
      dealii::Tensor<1, dim> value;
      for(unsigned int d = 0; d < dim; ++d)
        value[d] = 1.0 + d + p[d] - 2.0 * p[(d + 1) % dim];
      return value;
    });

  VectorType velocity;
  op.initialize_dof_vector(velocity);
  dealii::VectorTools::interpolate(
    *setup.mapping, setup.dof_handler, function, velocity, dealii::ComponentMask(), level);
  op.set_velocity_copy(velocity);

  auto const values    = op.get_transport_velocity_at_vertices();
  auto const reference = evaluate_at_vertices(setup.matrix_free, 0, function);

  double error = 0.0;
  for(unsigned int i = 0; i < values.size(); ++i)
    error = std::max(error, (values[i] - reference[i]).norm());

  pcout << "Velocity of the momentum operator, " << setup.describe() << ": "
        << check(dealii::Utilities::MPI::max(error, MPI_COMM_WORLD), 1e-12) << std::endl;
}

int
main(int argc, char * argv[])
{
  try
  {
    dealii::Utilities::MPI::MPI_InitFinalize mpi_initialization(argc, argv, 1);

    test_momentum_velocity<2>(ElementType::Hypercube);
    test_momentum_velocity<3>(ElementType::Hypercube);
    test_momentum_velocity<2>(ElementType::Hypercube, 0);
    test_momentum_velocity<2>(ElementType::Simplex);
    test_momentum_velocity<3>(ElementType::Simplex);

    test_laplace<2>(MeshType::Cartesian, 2, 3);
    test_laplace<2>(MeshType::Deformed, 2, 2);
    test_laplace<3>(MeshType::Deformed, 1, 1);
    test_laplace<2>(MeshType::Deformed, 1, 2, ElementType::Simplex);

    test_convection_diffusion<2>(MeshType::Cartesian, 3, 2);
    test_convection_diffusion<2>(MeshType::Deformed, 2, 3);
    test_convection_diffusion<3>(MeshType::Cartesian, 1, 1);
    test_convection_diffusion<2>(MeshType::Deformed, 1, 2, ElementType::Simplex);
  }
  catch(std::exception & exc)
  {
    std::cerr << "Exception on processing: " << std::endl << exc.what() << std::endl;
    return 1;
  }

  return 0;
}
