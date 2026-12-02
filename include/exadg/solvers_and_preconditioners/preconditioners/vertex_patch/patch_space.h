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

#ifndef EXADG_SOLVERS_AND_PRECONDITIONERS_PRECONDITIONERS_VERTEX_PATCH_PATCH_SPACE_H_
#define EXADG_SOLVERS_AND_PRECONDITIONERS_PRECONDITIONERS_VERTEX_PATCH_PATCH_SPACE_H_

// C/C++
#include <functional>
#include <vector>

// deal.II
#include <deal.II/lac/la_parallel_block_vector.h>
#include <deal.II/lac/la_parallel_vector.h>

// ExaDG
#include <exadg/solvers_and_preconditioners/preconditioners/vertex_patch/patch_topology.h>

namespace ExaDG
{
namespace VertexPatch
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
 * segments (block, first local index, length, local patch index). The
 * operations of this class act on each patch separately, i.e., they
 * provide the patch-wise scalar products and vector updates of Krylov
 * methods that solve the problems of all patches at once.
 */
template<typename VectorType_>
class PatchSpace
{
public:
  typedef VectorType_                     VectorType;
  typedef typename VectorType::value_type Number;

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
    reduction         = &reduction_in;
    segments          = segments_in;
    initialize_vector = initialize_vector_in;
  }

  void
  initialize_dof_vector(VectorType & vector) const
  {
    initialize_vector(vector);
  }

  unsigned int
  n_patches() const
  {
    return reduction->n_local_patches();
  }

  PatchReduction const &
  get_reduction() const
  {
    return *reduction;
  }

  /*
   * result[p * m + r] = (x[r], y[r]) on patch p, m = x.size().
   */
  void
  dots(std::vector<VectorType const *> const & x,
       std::vector<VectorType const *> const & y,
       std::vector<double> &                   result) const
  {
    AssertDimension(x.size(), y.size());
    unsigned int const m = x.size();

    result.assign(n_patches() * m, 0.0);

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
  sadd(VectorType &                y,
       std::vector<double> const & a,
       std::vector<double> const & b,
       VectorType const &          x) const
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
   * y += sum_r c[p * m + r] x[r] on each patch p, m = x.size().
   */
  void
  add_combination(VectorType &                            y,
                  std::vector<double> const &             c,
                  std::vector<VectorType const *> const & x) const
  {
    unsigned int const m = x.size();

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

private:
  PatchReduction const * reduction = nullptr;

  std::vector<Segment> segments;

  std::function<void(VectorType &)> initialize_vector;
};

} // namespace VertexPatch
} // namespace ExaDG

#endif /* EXADG_SOLVERS_AND_PRECONDITIONERS_PRECONDITIONERS_VERTEX_PATCH_PATCH_SPACE_H_ */
