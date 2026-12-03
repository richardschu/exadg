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

#ifndef EXADG_SOLVERS_AND_PRECONDITIONERS_PRECONDITIONERS_SCHWARZ_PATCH_SMOOTHER_H_
#define EXADG_SOLVERS_AND_PRECONDITIONERS_PRECONDITIONERS_SCHWARZ_PATCH_SMOOTHER_H_

// C/C++
#include <cmath>
#include <memory>
#include <vector>

// deal.II
#include <deal.II/lac/diagonal_matrix.h>
#include <deal.II/lac/full_matrix.h>
#include <deal.II/lac/precondition.h>

// ExaDG
#include <exadg/solvers_and_preconditioners/multigrid/multigrid_parameters.h>
#include <exadg/solvers_and_preconditioners/preconditioners/schwarz/patch_space.h>

namespace ExaDG
{
namespace Schwarz
{
/*
 * Inverse of the cell blocks of a discontinuous operator, applied to every
 * copy of the cells, see VertexPatchCellBlocks. The cell blocks of the patch
 * operators are the cell blocks of the operator.
 */
template<typename Operator>
class CellBlockInverse
{
public:
  typedef typename Operator::value_type                           Number;
  typedef dealii::LinearAlgebra::distributed::BlockVector<Number> BlockVectorType;
  static unsigned int const                                       dim = Operator::dimension;

  void
  reinit(Operator const &                 op_in,
         PatchLayout<dim, Number> const & layout_in,
         VertexPatchCellBlocks const      type_in)
  {
    op     = &op_in;
    layout = &layout_in;
    type   = type_in;

    if(type == VertexPatchCellBlocks::Operator)
      op->initialize_block_diagonal_preconditioner(false);
  }

  void
  update()
  {
    if(type == VertexPatchCellBlocks::Operator)
    {
      op->update_block_diagonal_preconditioner();
      return;
    }

    auto const & dof_handler = layout->get_matrix_free().get_dof_handler(layout->get_dof_index());

    cells.clear();
    std::vector<std::vector<dealii::types::global_dof_index>> cell_dofs;
    for(unsigned int cell = 0; cell < layout->n_cells; ++cell)
      if(layout->is_cell_valid(cell))
      {
        cells.push_back(cell);
        cell_dofs.emplace_back();
        auto const [level, index] = layout->cell_level_index[cell];
        get_dof_indices(dof_handler, layout->on_level, level, index, cell_dofs.back());
      }

    op->compute_patch_matrices(cell_dofs, inverse_blocks);
    for(auto & block : inverse_blocks)
      block.gauss_jordan();
  }

  void
  vmult(BlockVectorType & dst, BlockVectorType const & src) const
  {
    for(unsigned int i = 0; i < layout->n_copies; ++i)
    {
      if(type == VertexPatchCellBlocks::Operator)
      {
        op->apply_inverse_block_diagonal(dst.block(i), src.block(i));
        continue;
      }

      unsigned int const n = layout->dofs_per_cell;
      for(unsigned int c = 0; c < cells.size(); ++c)
      {
        Number const * src_ptr = src.block(i).begin() + layout->cell_dof_start[cells[c]];
        Number *       dst_ptr = dst.block(i).begin() + layout->cell_dof_start[cells[c]];
        for(unsigned int row = 0; row < n; ++row)
        {
          Number const * entries = &inverse_blocks[c](row, 0);
          Number         sum     = 0.0;
          for(unsigned int column = 0; column < n; ++column)
            sum += entries[column] * src_ptr[column];
          dst_ptr[row] = sum;
        }
      }
    }
  }

private:
  Operator const *                 op     = nullptr;
  PatchLayout<dim, Number> const * layout = nullptr;
  VertexPatchCellBlocks            type   = VertexPatchCellBlocks::DenseInverse;

  // DenseInverse: cells in the numbering of PatchLayout and their blocks
  std::vector<unsigned int>               cells;
  std::vector<dealii::FullMatrix<Number>> inverse_blocks;
};

/*
 * Smoother of one level of the patch multigrid method, see
 * VertexPatchMultigridSmoother.
 */
template<typename LevelMatrix>
class PatchSmoother
{
public:
  typedef typename LevelMatrix::VectorType                                 VectorType;
  typedef typename VectorType::value_type                                  Number;
  typedef dealii::DiagonalMatrix<VectorType>                               Diagonal;
  typedef PatchSpace<VectorType>                                           Space;
  typedef VertexPatchMultigridSmoother                                     Type;
  typedef typename BatchedKrylov::SolverBase<Space>::Operation             Operation;
  typedef dealii::PreconditionChebyshev<LevelMatrix, VectorType, Diagonal> Chebyshev;

  /*
   * `inverse_diagonal` is used by the point smoothers and `inverse_blocks` by
   * the block smoothers.
   */
  void
  initialize(LevelMatrix const &              matrix_in,
             Type const                       type_in,
             VertexPatchMultigridData const & data,
             Space const &                    space,
             std::shared_ptr<Diagonal>        inverse_diagonal,
             Operation const &                inverse_blocks)
  {
    matrix     = &matrix_in;
    type       = type_in;
    n_steps    = data.smoother_iterations;
    relaxation = data.relaxation_factor;

    if(type == Type::BlockJacobi or type == Type::BlockGMRES)
      precondition = inverse_blocks;
    else
      precondition = [inverse_diagonal](VectorType & dst, VectorType const & src) {
        inverse_diagonal->vmult(dst, src);
      };

    if(type == Type::Chebyshev or type == Type::ChebyshevPatchwise)
    {
      typename Chebyshev::AdditionalData chebyshev_data;
      chebyshev_data.degree              = data.smoother_iterations;
      chebyshev_data.smoothing_range     = data.smoothing_range;
      chebyshev_data.eig_cg_n_iterations = data.iterations_eigenvalue_estimation;
      if(type == Type::ChebyshevPatchwise)
      {
        scale_by_patch_eigenvalues(*inverse_diagonal, space, data.iterations_eigenvalue_estimation);
        chebyshev_data.eig_cg_n_iterations = 0;
        chebyshev_data.max_eigenvalue      = 1.2;
      }
      chebyshev_data.preconditioner = inverse_diagonal;
      chebyshev.initialize(*matrix, chebyshev_data);
      return;
    }

    matrix->initialize_dof_vector(residual);
    matrix->initialize_dof_vector(correction);

    if(type == Type::GMRES or type == Type::BlockGMRES)
      krylov = create_krylov_solver(true, space, SolverData(n_steps, 1.e-30, 1.e-30));
  }

  // x = S b
  void
  vmult(VectorType & x, VectorType const & b) const
  {
    if(type == Type::Chebyshev or type == Type::ChebyshevPatchwise)
      chebyshev.vmult(x, b);
    else if(krylov)
      solve_krylov(x, b);
    else
    {
      precondition(x, b);
      x *= relaxation;
      jacobi_steps(x, b, n_steps - 1);
    }
  }

  // x += S (b - A x)
  void
  step(VectorType & x, VectorType const & b) const
  {
    if(type == Type::Chebyshev or type == Type::ChebyshevPatchwise)
      chebyshev.step(x, b);
    else if(krylov)
    {
      compute_residual(x, b);
      solve_krylov(correction, residual);
      x += correction;
    }
    else
      jacobi_steps(x, b, n_steps);
  }

private:
  void
  solve_krylov(VectorType & x, VectorType const & b) const
  {
    krylov->solve(
      x,
      b,
      [&](VectorType & dst, VectorType const & src) { matrix->vmult(dst, src); },
      precondition,
      true /* zero initial guess */);
  }

  void
  compute_residual(VectorType const & x, VectorType const & b) const
  {
    matrix->vmult(residual, x);
    residual.sadd(-1.0, 1.0, b);
  }

  void
  jacobi_steps(VectorType & x, VectorType const & b, unsigned int const n) const
  {
    for(unsigned int i = 0; i < n; ++i)
    {
      compute_residual(x, b);
      precondition(correction, residual);
      x.add(relaxation, correction);
    }
  }

  /*
   * Divides the inverse diagonal by the spectral radius of D^{-1} A on each
   * patch, estimated by the power method for all patches at once.
   */
  void
  scale_by_patch_eigenvalues(Diagonal &         inverse_diagonal,
                             Space const &      space,
                             unsigned int const n_iterations) const
  {
    VectorType v, w;
    matrix->initialize_dof_vector(v);
    matrix->initialize_dof_vector(w);
    for(unsigned int b = 0; b < v.n_blocks(); ++b)
      for(unsigned int i = 0; i < v.block(b).locally_owned_size(); ++i)
        v.block(b).local_element(i) = 1.0 + (7 * i + 3 * b) % 11;

    std::vector<double> const zeros(space.n_problems(), 0.0);
    std::vector<double>       products, factors(space.n_problems()), norms(space.n_problems(), 1.0);
    for(unsigned int k = 0; k <= n_iterations; ++k)
    {
      VectorType const * v_ptr = &v;
      space.dots(&v_ptr, &v_ptr, 1, products);
      for(unsigned int p = 0; p < factors.size(); ++p)
      {
        norms[p]   = products[p] > 0.0 ? std::sqrt(products[p]) : 1.0;
        factors[p] = 1.0 / norms[p];
      }
      if(k == n_iterations)
        break;
      // w = v / |v|, v = D^{-1} A w
      space.sadd(w, zeros.data(), factors.data(), v);
      matrix->vmult(v, w);
      inverse_diagonal.vmult(v, v);
    }

    VectorType const diagonal = inverse_diagonal.get_vector();
    space.sadd(inverse_diagonal.get_vector(), zeros.data(), factors.data(), diagonal);
  }

  LevelMatrix const * matrix     = nullptr;
  Type                type       = Type::Chebyshev;
  unsigned int        n_steps    = 1;
  double              relaxation = 1.0;

  Operation                                         precondition;
  Chebyshev                                         chebyshev;
  std::unique_ptr<BatchedKrylov::SolverBase<Space>> krylov;

  mutable VectorType residual, correction;
};

} // namespace Schwarz
} // namespace ExaDG

#endif /* EXADG_SOLVERS_AND_PRECONDITIONERS_PRECONDITIONERS_SCHWARZ_PATCH_SMOOTHER_H_ */
