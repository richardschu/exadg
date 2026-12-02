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
 * Every matrix-free Krylov variant of the vertex patch preconditioner with
 * a tight tolerance gives the result of the dense LU patch solves
 * (VertexPatchSolver::Direct): two right-hand sides, and for the
 * convection-diffusion operator a third one after a change of the operator
 * and update(). For a fixed number of patch multigrid cycles, the test
 * prints the remaining difference to the LU result, i.e., the convergence
 * of the cycles. Double and float. The destructor of each preconditioner
 * prints the patch iterations. For double operators, the dense LU patch
 * solves in float give the double result up to float accuracy.
 *
 * Simplices: face loops instead of cell based loops, so the patch
 * preconditioner BlockJacobi (matrix-based block diagonal) runs in serial
 * only; the patch multigrid method is not implemented for simplices, the
 * test checks that it throws.
 */

// C/C++
#include <cctype>

#include "vertex_patch_test_utilities.h"

#include <exadg/solvers_and_preconditioners/preconditioners/vertex_patch_preconditioner.h>

using namespace ExaDG;
using namespace ExaDG::VertexPatchTest;

std::string
name(VertexPatchSolver const solver)
{
  std::vector<std::string> const names = {"Direct", "CG", "GMRES", "Multigrid"};
  return names[static_cast<unsigned int>(solver)];
}

std::string
name(VertexPatchSolverPreconditioner const preconditioner)
{
  std::vector<std::string> const names = {"None", "PointJacobi", "BlockJacobi", "Multigrid"};
  return names[static_cast<unsigned int>(preconditioner)];
}

std::string
name(VertexPatchCoarseSolver const coarse_solver)
{
  std::vector<std::string> const names = {"Direct", "CG", "GMRES"};
  return names[static_cast<unsigned int>(coarse_solver)];
}

struct Variant
{
  std::string     name;
  VertexPatchData data;
  bool            fixed_cycles = false;
};

std::vector<Variant>
create_variants(bool const symmetric, bool const is_double)
{
  double const       rel_tol  = is_double ? 1e-10 : 1e-5;
  unsigned int const n_cycles = is_double ? 30 : 12;

  std::vector<Variant> variants;

  auto const add_krylov = [&](VertexPatchSolver const               solver,
                              VertexPatchSolverPreconditioner const preconditioner) {
    Variant variant;
    variant.name                = name(solver) + " + " + name(preconditioner);
    variant.data.solver         = solver;
    variant.data.preconditioner = preconditioner;
    variant.data.solver_data    = SolverData(300, 1e-30, rel_tol);
    variants.push_back(variant);
  };

  if(symmetric)
  {
    add_krylov(VertexPatchSolver::CG, VertexPatchSolverPreconditioner::None);
    add_krylov(VertexPatchSolver::CG, VertexPatchSolverPreconditioner::PointJacobi);
    add_krylov(VertexPatchSolver::CG, VertexPatchSolverPreconditioner::BlockJacobi);
    add_krylov(VertexPatchSolver::CG, VertexPatchSolverPreconditioner::Multigrid);
  }
  add_krylov(VertexPatchSolver::GMRES, VertexPatchSolverPreconditioner::None);
  add_krylov(VertexPatchSolver::GMRES, VertexPatchSolverPreconditioner::PointJacobi);
  add_krylov(VertexPatchSolver::GMRES, VertexPatchSolverPreconditioner::BlockJacobi);
  add_krylov(VertexPatchSolver::GMRES, VertexPatchSolverPreconditioner::Multigrid);

  std::vector<VertexPatchCoarseSolver> coarse_solvers = {VertexPatchCoarseSolver::Direct,
                                                         VertexPatchCoarseSolver::GMRES};
  if(symmetric)
    coarse_solvers.push_back(VertexPatchCoarseSolver::CG);

  for(auto const coarse_solver : coarse_solvers)
  {
    Variant variant;
    variant.name = "Multigrid x " + std::to_string(n_cycles) + ", coarse " + name(coarse_solver);
    variant.data.solver                       = VertexPatchSolver::Multigrid;
    variant.data.multigrid.n_cycles           = n_cycles;
    variant.data.multigrid.coarse_solver      = coarse_solver;
    variant.data.multigrid.coarse_solver_data = SolverData(100, 1e-30, rel_tol);
    variant.fixed_cycles                      = true;
    variants.push_back(variant);
  }

  return variants;
}

template<typename Operator, typename VectorType>
double
relative_difference(VectorType const & a, VectorType const & b)
{
  VectorType diff = a;
  diff -= b;
  return diff.linfty_norm() / b.linfty_norm();
}

/*
 * `change_operator(factor)` scales the mass term of the operator; an empty
 * function skips the check after update().
 */
template<typename Operator>
void
check_variants(Operator &                          op,
               std::string const &                 name,
               bool const                          symmetric,
               std::function<void(double)> const & change_operator,
               bool const                          is_simplex,
               dealii::ConditionalOStream const &  pcout)
{
  typedef typename Operator::value_type                      Number;
  typedef dealii::LinearAlgebra::distributed::Vector<Number> VectorType;

  bool const   is_double = std::is_same_v<Number, double>;
  double const tolerance = is_double ? 1e-6 : 1e-2;
  unsigned int rank      = dealii::Utilities::MPI::this_mpi_process(MPI_COMM_WORLD);

  pcout << "  " << name << " (" << (is_double ? "double" : "float") << ")" << std::endl;

  VectorType src_1, src_2, reference_1, reference_2, reference_3, dst;
  op.initialize_dof_vector(src_1);
  op.initialize_dof_vector(src_2);
  op.initialize_dof_vector(reference_1);
  op.initialize_dof_vector(reference_2);
  op.initialize_dof_vector(reference_3);
  op.initialize_dof_vector(dst);
  fill_random(src_1, 3 * rank + 1);
  fill_random(src_2, 5 * rank + 2);

  VertexPatchPreconditioner<Operator> direct(op, true, VertexPatchData());
  direct.vmult(reference_1, src_1);
  direct.vmult(reference_2, src_2);
  if(change_operator)
  {
    change_operator(5.0);
    direct.update();
    direct.vmult(reference_3, src_1);
    change_operator(1.0);
  }

  bool const is_serial = dealii::Utilities::MPI::n_mpi_processes(MPI_COMM_WORLD) == 1;

  for(auto const & variant : create_variants(symmetric, is_double))
  {
    if(is_simplex and not is_serial and
       variant.data.preconditioner == VertexPatchSolverPreconditioner::BlockJacobi)
    {
      pcout << "    " << std::left << std::setw(36) << variant.name
            << " skipped (block Jacobi with face loops: serial only)" << std::endl;
      continue;
    }

    bool const uses_multigrid =
      variant.data.solver == VertexPatchSolver::Multigrid or
      variant.data.preconditioner == VertexPatchSolverPreconditioner::Multigrid;
    if(is_simplex and uses_multigrid)
    {
      std::string result = "does not throw";
      try
      {
        VertexPatchPreconditioner<Operator> preconditioner(op, true, variant.data);
      }
      catch(std::exception const & exception)
      {
        // deal.II breaks the lines of the message, so compare without spaces
        auto const remove_spaces = [](std::string text) {
          text.erase(std::remove_if(text.begin(),
                                    text.end(),
                                    [](unsigned char const c) { return std::isspace(c); }),
                     text.end());
          return text;
        };
        bool const expected =
          remove_spaces(exception.what())
            .find(remove_spaces("is only implemented for hypercube cells")) != std::string::npos;
        result = expected ? "throws (not implemented for simplices)" : "throws another exception";
      }
      pcout << "    " << std::left << std::setw(36) << variant.name << " " << result << std::endl;
      continue;
    }

    VertexPatchPreconditioner<Operator> preconditioner(op, true, variant.data);

    preconditioner.vmult(dst, src_1);
    double error = relative_difference<Operator>(dst, reference_1);
    preconditioner.vmult(dst, src_2);
    error = std::max(error, relative_difference<Operator>(dst, reference_2));
    if(change_operator)
    {
      change_operator(5.0);
      preconditioner.update();
      preconditioner.vmult(dst, src_1);
      error = std::max(error, relative_difference<Operator>(dst, reference_3));
      change_operator(1.0);
    }

    error = dealii::Utilities::MPI::max(error, MPI_COMM_WORLD);
    pcout << "    " << std::left << std::setw(36) << variant.name << " ";
    if(variant.fixed_cycles)
      pcout << "difference " << std::scientific << std::setprecision(1) << error
            << std::defaultfloat << std::setprecision(6) << std::endl;
    else
      pcout << check(error, tolerance) << std::endl;
  }

  if(is_double)
  {
    SchwarzPreconditioner<Operator, float> direct_float(
      op, true, Schwarz::PatchType::Vertex, VertexPatchData(), "Vertex patch solver (float LU)");

    direct_float.vmult(dst, src_1);
    double error = relative_difference<Operator>(dst, reference_1);
    direct_float.vmult(dst, src_2);
    error = std::max(error, relative_difference<Operator>(dst, reference_2));
    if(change_operator)
    {
      change_operator(5.0);
      direct_float.update();
      direct_float.vmult(dst, src_1);
      error = std::max(error, relative_difference<Operator>(dst, reference_3));
      change_operator(1.0);
    }

    error = dealii::Utilities::MPI::max(error, MPI_COMM_WORLD);
    pcout << "    " << std::left << std::setw(36) << "Direct, float LU"
          << " " << check(error, 1e-4) << std::endl;
  }
}

template<int dim, typename Number>
void
test(MeshType const     mesh_type,
     unsigned int const n_refinements,
     unsigned int const degree,
     ElementType const  element_type = ElementType::Hypercube)
{
  dealii::ConditionalOStream pcout(std::cout,
                                   dealii::Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0);

  // cell based loops (hypercubes only): the matrix-based block Jacobi
  // preconditioner of the patch problems needs them in parallel
  bool const is_simplex = (element_type == ElementType::Simplex);

  Setup<dim, Number> setup(mesh_type,
                           n_refinements,
                           degree,
                           1,
                           dealii::numbers::invalid_unsigned_int,
                           not is_simplex,
                           element_type);
  pcout << to_string(mesh_type) << ": " << setup.describe() << std::endl;

  OperatorBaseData data;
  data.use_cell_based_face_loops = not is_simplex;

  auto laplace = create_laplace_operator<dim, Number, 1>(setup, data);
  check_variants(*laplace, "Laplace", true, std::function<void(double)>(), is_simplex, pcout);

  auto convection_diffusion = create_convection_diffusion_operator<dim, Number>(setup, data);
  check_variants(
    *convection_diffusion,
    "ConvectionDiffusion",
    false,
    [&](double const factor) { convection_diffusion->set_scaling_factor_mass_operator(factor); },
    is_simplex,
    pcout);

  pcout << std::endl;
}

int
main(int argc, char * argv[])
{
  try
  {
    dealii::Utilities::MPI::MPI_InitFinalize mpi_initialization(argc, argv, 1);

    test<2, double>(MeshType::Deformed, 1, 3);
    test<2, float>(MeshType::Deformed, 1, 3);
    test<3, double>(MeshType::Cartesian, 1, 2);
    test<3, float>(MeshType::Cartesian, 1, 2);

    test<2, double>(MeshType::Deformed, 1, 3, ElementType::Simplex);
    test<2, float>(MeshType::Deformed, 1, 3, ElementType::Simplex);
    test<3, double>(MeshType::NonStandardOrientation, 1, 2, ElementType::Simplex);
    test<3, float>(MeshType::NonStandardOrientation, 1, 2, ElementType::Simplex);
  }
  catch(std::exception & exc)
  {
    std::cerr << std::endl
              << std::endl
              << "----------------------------------------------------" << std::endl;
    std::cerr << "Exception on processing: " << std::endl
              << exc.what() << std::endl
              << "Aborting!" << std::endl
              << "----------------------------------------------------" << std::endl;
    return 1;
  }
  catch(...)
  {
    std::cerr << std::endl
              << std::endl
              << "----------------------------------------------------" << std::endl;
    std::cerr << "Unknown exception!" << std::endl
              << "Aborting!" << std::endl
              << "----------------------------------------------------" << std::endl;
    return 1;
  }

  return 0;
}
