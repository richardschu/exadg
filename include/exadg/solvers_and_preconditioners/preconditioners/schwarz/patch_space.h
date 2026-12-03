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

#ifndef EXADG_SOLVERS_AND_PRECONDITIONERS_PRECONDITIONERS_SCHWARZ_PATCH_SPACE_H_
#define EXADG_SOLVERS_AND_PRECONDITIONERS_PRECONDITIONERS_SCHWARZ_PATCH_SPACE_H_

// C/C++
#include <functional>
#include <memory>
#include <vector>

// deal.II
#include <deal.II/lac/la_parallel_block_vector.h>
#include <deal.II/lac/la_parallel_vector.h>

// ExaDG
#include <exadg/solvers_and_preconditioners/preconditioners/schwarz/patch_layout.h>
#include <exadg/solvers_and_preconditioners/solvers/batched_krylov_solvers.h>

namespace ExaDG
{
namespace Schwarz
{
template<typename Number>
inline dealii::LinearAlgebra::distributed::Vector<Number> &
get_block(dealii::LinearAlgebra::distributed::BlockVector<Number> & vector, unsigned int const b)
{
  return vector.block(b);
}

template<typename Number>
inline dealii::LinearAlgebra::distributed::Vector<Number> const &
get_block(dealii::LinearAlgebra::distributed::BlockVector<Number> const & vector,
          unsigned int const                                              b)
{
  return vector.block(b);
}

template<typename Number>
inline dealii::LinearAlgebra::distributed::Vector<Number> &
get_block(dealii::LinearAlgebra::distributed::Vector<Number> & vector, unsigned int const b)
{
  (void)b;
  AssertIndexRange(b, 1);
  return vector;
}

template<typename Number>
inline dealii::LinearAlgebra::distributed::Vector<Number> const &
get_block(dealii::LinearAlgebra::distributed::Vector<Number> const & vector, unsigned int const b)
{
  (void)b;
  AssertIndexRange(b, 1);
  return vector;
}

/*
 * A vector space that is a direct sum of patch spaces: each locally owned
 * vector entry belongs to exactly one patch. The entries are described by
 * segments (block, first local index, length, local patch index). This
 * class is the batch of BatchedKrylov for the problems of all patches, i.e.,
 * it provides the patch-wise scalar products and vector updates. Scalar
 * products of patches shared between processes are summed over the
 * processes, see PatchReduction.
 */
template<typename VectorType_>
class PatchSpace
{
public:
  typedef VectorType_                     VectorType;
  typedef typename VectorType::value_type Number;

  static constexpr bool reductions_are_cheap = false;

  struct Segment
  {
    unsigned int block;
    unsigned int start;
    unsigned int length;
    unsigned int patch;
  };

  void
  reinit(PatchReduction const &                    reduction_in,
         std::vector<Segment> const &              segments_in,
         std::function<void(VectorType &)> const & initialize_vector_in)
  {
    reduction                  = &reduction_in;
    segments                   = segments_in;
    initialize_vector_function = initialize_vector_in;
  }

  void
  initialize_vector(VectorType & vector) const
  {
    initialize_vector_function(vector);
  }

  void
  set_zero(VectorType & vector) const
  {
    vector = 0.0;
  }

  unsigned int
  n_problems() const
  {
    return reduction->n_local_patches();
  }

  /*
   * result[p * m + r] = (x[r], y[r]) on patch p.
   */
  void
  dots(VectorType const * const * x,
       VectorType const * const * y,
       unsigned int const         m,
       std::vector<double> &      result) const
  {
    result.assign(n_problems() * m, 0.0);

    for(auto const & segment : segments)
    {
      for(unsigned int r = 0; r < m; ++r)
      {
        Number const * x_ptr = get_block(*x[r], segment.block).begin() + segment.start;
        Number const * y_ptr = get_block(*y[r], segment.block).begin() + segment.start;

        double sum = 0.0;
        for(unsigned int e = 0; e < segment.length; ++e)
          sum += double(x_ptr[e]) * double(y_ptr[e]);

        result[segment.patch * m + r] += sum;
      }
    }

    reduction->sum(result, m);
  }

  /*
   * y = a_p * y + b_p * x on each patch p.
   */
  void
  sadd(VectorType & y, double const * a, double const * b, VectorType const & x) const
  {
    for(auto const & segment : segments)
    {
      Number const   a_p   = a[segment.patch];
      Number const   b_p   = b[segment.patch];
      Number *       y_ptr = get_block(y, segment.block).begin() + segment.start;
      Number const * x_ptr = get_block(x, segment.block).begin() + segment.start;

      for(unsigned int e = 0; e < segment.length; ++e)
        y_ptr[e] = a_p * y_ptr[e] + b_p * x_ptr[e];
    }
  }

  /*
   * y += sum_r c[p * m + r] x[r] on each patch p.
   */
  void
  add_combination(VectorType &               y,
                  double const *             c,
                  VectorType const * const * x,
                  unsigned int const         m) const
  {
    for(auto const & segment : segments)
    {
      Number * y_ptr = get_block(y, segment.block).begin() + segment.start;
      for(unsigned int r = 0; r < m; ++r)
      {
        Number const   c_pr  = c[segment.patch * m + r];
        Number const * x_ptr = get_block(*x[r], segment.block).begin() + segment.start;

        for(unsigned int e = 0; e < segment.length; ++e)
          y_ptr[e] += c_pr * x_ptr[e];
      }
    }
  }

  bool
  all(bool const flag) const
  {
    return reduction->all(flag);
  }

  unsigned int
  max(unsigned int const value) const
  {
    return dealii::Utilities::MPI::max(value, reduction->get_mpi_communicator());
  }

private:
  PatchReduction const * reduction = nullptr;

  std::vector<Segment> segments;

  std::function<void(VectorType &)> initialize_vector_function;
};

/*
 * Krylov solver (CG or GMRES) for the problems of all patches of `space`.
 * GMRES does not restart, i.e., its Krylov space grows up to
 * solver_data.max_iter.
 */
template<typename Space>
std::unique_ptr<BatchedKrylov::SolverBase<Space>>
create_krylov_solver(bool const use_gmres, Space const & space, SolverData solver_data)
{
  std::unique_ptr<BatchedKrylov::SolverBase<Space>> solver;
  if(use_gmres)
  {
    solver_data.max_krylov_size = solver_data.max_iter;
    solver                      = std::make_unique<BatchedKrylov::SolverGMRES<Space>>();
  }
  else
  {
    solver = std::make_unique<BatchedKrylov::SolverCG<Space>>();
  }
  solver->reinit(space, solver_data);
  return solver;
}

/*
 * Segments of the copies of all locally owned cells, i.e., the patch space of
 * the discontinuous patch operator.
 */
template<int dim, typename Number>
std::vector<typename PatchSpace<dealii::LinearAlgebra::distributed::BlockVector<Number>>::Segment>
get_copy_segments(PatchLayout<dim, Number> const & layout)
{
  std::vector<typename PatchSpace<dealii::LinearAlgebra::distributed::BlockVector<Number>>::Segment>
    segments;
  for(unsigned int cell = 0; cell < layout.n_cells; ++cell)
    if(layout.is_cell_valid(cell))
      for(unsigned int i = 0; i < layout.n_copies; ++i)
        segments.push_back({i,
                            layout.cell_dof_start[cell],
                            layout.dofs_per_cell,
                            layout.cell_patch[cell * layout.n_copies + i]});
  return segments;
}

} // namespace Schwarz
} // namespace ExaDG

#endif /* EXADG_SOLVERS_AND_PRECONDITIONERS_PRECONDITIONERS_SCHWARZ_PATCH_SPACE_H_ */
