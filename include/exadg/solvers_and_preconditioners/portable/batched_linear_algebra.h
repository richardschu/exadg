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

#ifndef EXADG_SOLVERS_AND_PRECONDITIONERS_PORTABLE_BATCHED_LINEAR_ALGEBRA_H_
#define EXADG_SOLVERS_AND_PRECONDITIONERS_PORTABLE_BATCHED_LINEAR_ALGEBRA_H_

// deal.II
#include <deal.II/base/exceptions.h>
#include <deal.II/base/memory_space.h>

// Kokkos
#include <Kokkos_Core.hpp>

// C/C++
#include <algorithm>
#include <cstddef>
#include <string>
#include <vector>

namespace ExaDG
{
namespace Portable
{
/**
 * Many small dense matrices of different sizes on the device. Every matrix is stored row by row,
 * i.e. entry (i, j) of matrix m is `values(offsets(m) + i * n_columns(m) + j)`.
 */
template<typename Number>
struct DenseMatrices
{
  typedef dealii::MemorySpace::Default::kokkos_space MemorySpace;

  DEAL_II_HOST_DEVICE Number *
                      get(unsigned int const matrix) const
  {
    return values.data() + offsets(matrix);
  }

  unsigned int
  size() const
  {
    return n_rows.extent(0);
  }

  std::size_t
  memory_consumption() const
  {
    return values.extent(0) * sizeof(Number);
  }

  /**
   * Sets the sizes of the matrices. The entries are not initialized.
   */
  void
  reinit(std::string const &                       name,
         Kokkos::View<unsigned int *, MemorySpace> rows,
         Kokkos::View<unsigned int *, MemorySpace> columns)
  {
    typedef typename MemorySpace::execution_space ExecutionSpace;

    n_rows    = rows;
    n_columns = columns;
    offsets   = Kokkos::View<std::size_t *, MemorySpace>(name + "_offsets", rows.extent(0));

    auto const  offsets_view = offsets;
    std::size_t n_entries    = 0;
    Kokkos::parallel_scan(
      "ExaDG::Portable::DenseMatrices::reinit",
      Kokkos::RangePolicy<ExecutionSpace>(0, rows.extent(0)),
      KOKKOS_LAMBDA(int const m, std::size_t & sum, bool const is_final) {
        if(is_final)
          offsets_view(m) = sum;
        sum += std::size_t(rows(m)) * columns(m);
      },
      n_entries);

    // free the memory first
    values = Kokkos::View<Number *, MemorySpace>();
    values =
      Kokkos::View<Number *, MemorySpace>(Kokkos::view_alloc(name, Kokkos::WithoutInitializing),
                                          n_entries);
  }

  Kokkos::View<unsigned int *, MemorySpace> n_rows, n_columns;
  Kokkos::View<std::size_t *, MemorySpace>  offsets;
  Kokkos::View<Number *, MemorySpace>       values;
};

/**
 * Policy for a loop over many small dense matrices with nested loops over the rows
 * (Kokkos::TeamThreadRange) and the columns (Kokkos::ThreadVectorRange). `team_size` is only used
 * on a GPU, where 0 is the default of Kokkos.
 */
inline auto
create_batched_policy(unsigned int const n_matrices, unsigned int const team_size = 0)
{
  typedef Kokkos::TeamPolicy<dealii::MemorySpace::Default::kokkos_space::execution_space> Policy;

  int const  vector_length = std::min(32, int(Policy::vector_length_max()));
  bool const is_host       = Kokkos::SpaceAccessibility<
    Kokkos::HostSpace,
    typename dealii::MemorySpace::Default::kokkos_space::memory_space>::accessible;

  if(team_size == 0 or is_host)
    return Policy(n_matrices, Kokkos::AUTO, vector_length);
  else
    return Policy(n_matrices, team_size, vector_length);
}

/**
 * Computes y += factor * A x, or y = factor * A x if `add` is false, in the precision of y.
 */
template<bool add, typename Member, typename NumberMatrix, typename NumberX, typename NumberY>
DEAL_II_HOST_DEVICE_ALWAYS_INLINE void
multiply_matrix_vector(Member const &       member,
                       NumberMatrix const * matrix,
                       unsigned int const   n_rows,
                       unsigned int const   n_columns,
                       NumberY const        factor,
                       NumberX const *      x,
                       NumberY *            y)
{
  Kokkos::parallel_for(Kokkos::TeamThreadRange(member, n_rows), [&](unsigned int const i) {
    NumberMatrix const * row = matrix + std::size_t(i) * n_columns;
    NumberY              sum = 0.0;
    Kokkos::parallel_reduce(
      Kokkos::ThreadVectorRange(member, n_columns),
      [&](unsigned int const j, NumberY & value) { value += NumberY(row[j]) * NumberY(x[j]); },
      sum);
    Kokkos::single(Kokkos::PerThread(member), [&]() {
      if constexpr(add)
        y[i] += factor * sum;
      else
        y[i] = factor * sum;
    });
  });
}

/**
 * Computes C += factor * A B, where `stride_c` is the number of columns of the matrix that contains
 * the block C.
 */
template<typename Member, typename NumberA, typename Number>
DEAL_II_HOST_DEVICE_ALWAYS_INLINE void
add_matrix_product(Member const &     member,
                   NumberA const *    A,
                   Number const *     B,
                   unsigned int const n_rows,
                   unsigned int const n_inner,
                   unsigned int const n_columns,
                   Number const       factor,
                   Number *           C,
                   unsigned int const stride_c)
{
  Kokkos::parallel_for(Kokkos::TeamThreadRange(member, n_rows), [&](unsigned int const i) {
    NumberA const * row_a = A + std::size_t(i) * n_inner;
    Number *        row_c = C + std::size_t(i) * stride_c;
    Kokkos::parallel_for(Kokkos::ThreadVectorRange(member, n_columns), [&](unsigned int const j) {
      Number sum = 0.0;
      for(unsigned int k = 0; k < n_inner; ++k)
        sum += Number(row_a[k]) * B[std::size_t(k) * n_columns + j];
      row_c[j] += factor * sum;
    });
  });
}

/**
 * Replaces all matrices by their inverse. Gauss-Jordan elimination with partial pivoting, see
 *
 *   Anzt et al., Variable-size batched Gauss-Jordan elimination for block-Jacobi preconditioning on
 *   graphics processors, Parallel Computing 81 (2019),
 *
 * where the elimination is applied to blocks of columns: The part of the matrix outside of the
 * block is only accessed once per block instead of once per column.
 */
template<typename Number>
void
invert_matrices(DenseMatrices<Number> const & matrices)
{
  typedef dealii::MemorySpace::Default::kokkos_space::execution_space ExecutionSpace;

  static constexpr unsigned int block_size = 32;

  if(matrices.size() == 0)
    return;

  auto const   sizes      = matrices.n_rows;
  unsigned int n_max      = 0;
  unsigned int n_singular = 0;
  Kokkos::parallel_reduce(
    "ExaDG::Portable::invert_matrices::max_size",
    Kokkos::RangePolicy<ExecutionSpace>(0, matrices.size()),
    KOKKOS_LAMBDA(int const m, unsigned int & n) { n = n > sizes(m) ? n : sizes(m); },
    Kokkos::Max<unsigned int>(n_max));

  // determined by measurements with n = 30, ..., 360
  auto policy = create_batched_policy(matrices.size(), n_max < 200 ? 4 : 16);

  typedef typename decltype(policy)::member_type        Member;
  typedef typename ExecutionSpace::scratch_memory_space ScratchSpace;
  typedef Kokkos::View<Number *, ScratchSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>> Values;
  typedef Kokkos::View<unsigned int *, ScratchSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>
    Indices;

  policy.set_scratch_size(1,
                          Kokkos::PerTeam(Values::shmem_size(block_size * n_max) +
                                          Indices::shmem_size(n_max)));

  Kokkos::parallel_reduce(
    "ExaDG::Portable::invert_matrices",
    policy,
    KOKKOS_LAMBDA(Member const & member, unsigned int & n_singular_matrices) {
      unsigned int const n = sizes(member.league_rank());
      Number * const     A = matrices.get(member.league_rank());

      Values const  rows(member.team_scratch(1), block_size * n);
      Indices const pivots(member.team_scratch(1), n);

      bool is_singular = false;

      auto const for_all = [&](unsigned int const size, auto const & function) {
        Kokkos::parallel_for(Kokkos::TeamVectorRange(member, size), function);
        member.team_barrier();
      };

      for(unsigned int begin = 0; begin < n; begin += block_size)
      {
        unsigned int const size = begin + block_size < n ? block_size : n - begin;
        unsigned int const end  = begin + size;

        // elimination in the columns of this block
        for(unsigned int k = begin; k < end; ++k)
        {
          typedef Kokkos::MaxLoc<Number, unsigned int> Reducer;
          typename Reducer::value_type                 pivot;
          Kokkos::parallel_reduce(
            Kokkos::TeamVectorRange(member, k, n),
            [&](unsigned int const i, typename Reducer::value_type & max) {
              Number const value = Kokkos::abs(A[std::size_t(i) * n + k]);
              if(value > max.val)
              {
                max.val = value;
                max.loc = i;
              }
            },
            Reducer(pivot));

          if(not(pivot.val > Number(0.0)))
          {
            is_singular = true;
            break;
          }

          Kokkos::single(Kokkos::PerTeam(member), [&]() { pivots(k) = pivot.loc; });
          member.team_barrier();

          if(pivot.loc != k)
            for_all(n, [&](unsigned int const j) {
              Number const value                = A[std::size_t(k) * n + j];
              A[std::size_t(k) * n + j]         = A[std::size_t(pivot.loc) * n + j];
              A[std::size_t(pivot.loc) * n + j] = value;
            });

          Number const inverse_pivot = Number(1.0) / A[std::size_t(k) * n + k];
          member.team_barrier();
          for_all(size, [&](unsigned int const j) {
            Number & value = A[std::size_t(k) * n + begin + j];
            value          = (begin + j == k ? Number(1.0) : value) * inverse_pivot;
          });

          Kokkos::parallel_for(Kokkos::TeamThreadRange(member, n), [&](unsigned int const i) {
            if(i != k)
            {
              Number const factor = A[std::size_t(i) * n + k];
              Kokkos::parallel_for(Kokkos::ThreadVectorRange(member, size),
                                   [&](unsigned int const j) {
                                     Number & value = A[std::size_t(i) * n + begin + j];
                                     value          = (begin + j == k ? Number(0.0) : value) -
                                             factor * A[std::size_t(k) * n + begin + j];
                                   });
            }
          });
          member.team_barrier();
        }

        if(is_singular)
          break;

        // same operations for all other columns
        Kokkos::parallel_for(Kokkos::TeamThreadRange(member, size), [&](unsigned int const k) {
          Kokkos::parallel_for(Kokkos::ThreadVectorRange(member, n), [&](unsigned int const j) {
            if(j < begin or j >= end)
            {
              Number & value  = A[std::size_t(begin + k) * n + j];
              rows(k * n + j) = value;
              value           = 0.0;
            }
          });
        });
        member.team_barrier();

        Kokkos::parallel_for(Kokkos::TeamThreadRange(member, n), [&](unsigned int const i) {
          Number * const row = A + std::size_t(i) * n;
          Kokkos::parallel_for(Kokkos::ThreadVectorRange(member, n), [&](unsigned int const j) {
            if(j < begin or j >= end)
            {
              Number sum = 0.0;
              for(unsigned int k = 0; k < size; ++k)
                sum += row[begin + k] * rows(k * n + j);
              row[j] += sum;
            }
          });
        });
        member.team_barrier();
      }

      if(is_singular)
        Kokkos::single(Kokkos::PerTeam(member), [&]() { ++n_singular_matrices; });
      else
      {
        // the exchange of the rows becomes an exchange of the columns of the inverse
        for(unsigned int k = n; k-- > 0;)
        {
          unsigned int const p = pivots(k);
          if(p != k)
            for_all(n, [&](unsigned int const i) {
              Number const value        = A[std::size_t(i) * n + k];
              A[std::size_t(i) * n + k] = A[std::size_t(i) * n + p];
              A[std::size_t(i) * n + p] = value;
            });
        }
      }
    },
    n_singular);

  AssertThrow(n_singular == 0,
              dealii::ExcMessage(std::to_string(n_singular) + " of " +
                                 std::to_string(matrices.size()) + " matrices are singular."));
}

} // namespace Portable
} // namespace ExaDG

#endif /* EXADG_SOLVERS_AND_PRECONDITIONERS_PORTABLE_BATCHED_LINEAR_ALGEBRA_H_ */
