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
 * Elementwise CG and GMRES solvers with one problem per SIMD lane: eight
 * symmetric positive definite problems of different conditioning (they need
 * different numbers of iterations) solved one by one with scalars and in
 * batches of the SIMD width. The batched solutions satisfy the tolerance in
 * every lane and agree with the scalar solutions. The output does not
 * depend on the SIMD width.
 */

// C/C++
#include <cmath>
#include <iomanip>
#include <iostream>
#include <vector>

// deal.II
#include <deal.II/base/aligned_vector.h>
#include <deal.II/base/vectorization.h>

// ExaDG
#include <exadg/solvers_and_preconditioners/preconditioners/elementwise_preconditioners.h>
#include <exadg/solvers_and_preconditioners/solvers/elementwise_krylov_solvers.h>

using namespace ExaDG;

unsigned int const size      = 60;
unsigned int const n_systems = 8;

/*
 * Tridiagonal matrix (-1, 2 + shift, -1) with a scaled diagonal, i.e. a
 * condition number that depends on the system.
 */
double
entry(unsigned int const system, unsigned int const i, unsigned int const j)
{
  double const shift = std::pow(10.0, -double(system) / 2.0);
  if(i == j)
    return (2.0 + shift) * (1.0 + 0.1 * i);
  if(i + 1 == j or j + 1 == i)
    return -1.0;
  return 0.0;
}

double
rhs_entry(unsigned int const system, unsigned int const i)
{
  return std::sin(1.0 + i + 0.3 * system);
}

/*
 * Matrix of the problems in the lanes [first_system, first_system + width),
 * counts the matrix-vector products.
 */
template<typename value_type>
class Matrix
{
public:
  Matrix(unsigned int const first_system) : first_system(first_system), n_vmult(0)
  {
  }

  void
  vmult(value_type * dst, value_type const * src) const
  {
    ++n_vmult;
    for(unsigned int i = 0; i < size; ++i)
    {
      dst[i] = value_type();
      for(unsigned int j = 0; j < size; ++j)
      {
        value_type a;
        for(unsigned int v = 0; v < n_lanes(); ++v)
          set_lane(a, v, entry(std::min(first_system + v, n_systems - 1), i, j));
        dst[i] += a * src[j];
      }
    }
  }

  static unsigned int
  n_lanes()
  {
    if constexpr(std::is_arithmetic_v<value_type>)
      return 1;
    else
      return value_type::size();
  }

  static void
  set_lane(value_type & a, unsigned int const v, double const value)
  {
    if constexpr(std::is_arithmetic_v<value_type>)
      a = value;
    else
      a[v] = value;
  }

  static double
  get_lane(value_type const & a, unsigned int const v)
  {
    if constexpr(std::is_arithmetic_v<value_type>)
      return a;
    else
      return a[v];
  }

  unsigned int const   first_system;
  mutable unsigned int n_vmult;
};

/*
 * Solves all systems in batches of the SIMD width of `value_type` and
 * returns the solutions and the numbers of matrix-vector products of the
 * batch of each system.
 */
template<typename value_type, typename Solver>
std::vector<std::vector<double>>
solve_all(double const rel_tol, std::vector<unsigned int> & n_vmult)
{
  typedef Matrix<value_type> MatrixType;

  SolverData const solver_data(1000, 1e-30, rel_tol, LinearSolver::Undefined, 100);
  Elementwise::PreconditionerIdentity<value_type> preconditioner(size);

  std::vector<std::vector<double>> solutions(n_systems, std::vector<double>(size));
  n_vmult.resize(n_systems);

  for(unsigned int first = 0; first < n_systems; first += MatrixType::n_lanes())
  {
    MatrixType matrix(first);
    Solver     solver(size, solver_data);

    dealii::AlignedVector<value_type> x(size), b(size);
    for(unsigned int i = 0; i < size; ++i)
      for(unsigned int v = 0; v < MatrixType::n_lanes(); ++v)
        MatrixType::set_lane(b[i], v, rhs_entry(std::min(first + v, n_systems - 1), i));

    solver.solve(&matrix, x.begin(), b.begin(), &preconditioner);

    for(unsigned int v = 0; v < MatrixType::n_lanes() and first + v < n_systems; ++v)
    {
      for(unsigned int i = 0; i < size; ++i)
        solutions[first + v][i] = MatrixType::get_lane(x[i], v);
      n_vmult[first + v] = matrix.n_vmult;
    }
  }

  return solutions;
}

double
relative_residual(unsigned int const system, std::vector<double> const & x)
{
  double norm_r = 0.0, norm_b = 0.0;
  for(unsigned int i = 0; i < size; ++i)
  {
    double r = rhs_entry(system, i);
    for(unsigned int j = 0; j < size; ++j)
      r -= entry(system, i, j) * x[j];
    norm_r += r * r;
    norm_b += rhs_entry(system, i) * rhs_entry(system, i);
  }
  return std::sqrt(norm_r / norm_b);
}

template<typename Number, template<typename, typename, typename> class Solver>
void
test(std::string const & name, double const rel_tol, double const tolerance)
{
  typedef dealii::VectorizedArray<Number>                                             vectorized;
  typedef Solver<Number, Matrix<Number>, Elementwise::PreconditionerIdentity<Number>> ScalarSolver;
  typedef Solver<vectorized, Matrix<vectorized>, Elementwise::PreconditionerIdentity<vectorized>>
    VectorizedSolver;

  std::cout << name << ", relative tolerance " << rel_tol << std::endl;

  std::vector<unsigned int> n_vmult_scalar, n_vmult_vectorized;
  auto const                scalar = solve_all<Number, ScalarSolver>(rel_tol, n_vmult_scalar);
  auto const                vectorized_solutions =
    solve_all<vectorized, VectorizedSolver>(rel_tol, n_vmult_vectorized);

  for(unsigned int s = 0; s < n_systems; ++s)
  {
    double max_difference = 0.0, max_value = 0.0;
    for(unsigned int i = 0; i < size; ++i)
    {
      max_difference =
        std::max(max_difference, std::abs(vectorized_solutions[s][i] - scalar[s][i]));
      max_value = std::max(max_value, std::abs(scalar[s][i]));
    }

    bool const scalar_ok     = relative_residual(s, scalar[s]) < 10.0 * rel_tol;
    bool const vectorized_ok = relative_residual(s, vectorized_solutions[s]) < 10.0 * rel_tol;
    bool const same          = max_difference / max_value < tolerance;

    std::cout << "  system " << s << ": scalar matrix-vector products " << std::setw(3)
              << n_vmult_scalar[s] << ", residual scalar " << (scalar_ok ? "ok" : "too large")
              << ", residual batched " << (vectorized_ok ? "ok" : "too large")
              << ", batched = scalar " << (same ? "yes" : "no") << std::endl;
  }
  std::cout << std::endl;
}

int
main()
{
  test<double, Elementwise::SolverCG>("CG (double)", 1e-8, 1e-6);
  test<float, Elementwise::SolverCG>("CG (float)", 1e-4, 1e-2);
  test<double, Elementwise::SolverGMRES>("GMRES (double)", 1e-8, 1e-6);
  test<float, Elementwise::SolverGMRES>("GMRES (float)", 1e-4, 1e-2);

  return 0;
}
