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

#ifndef EXADG_SOLVERS_AND_PRECONDITIONERS_PRECONDITIONERS_SCHWARZ_PATCH_SOLVERS_H_
#define EXADG_SOLVERS_AND_PRECONDITIONERS_PRECONDITIONERS_SCHWARZ_PATCH_SOLVERS_H_

// C/C++
#include <algorithm>
#include <memory>
#include <vector>

// deal.II
#include <deal.II/base/conditional_ostream.h>
#include <deal.II/base/mpi.h>
#include <deal.II/base/partitioner.h>
#include <deal.II/base/timer.h>
#include <deal.II/dofs/dof_handler.h>
#include <deal.II/lac/full_matrix.h>
#include <deal.II/lac/la_parallel_block_vector.h>
#include <deal.II/lac/la_parallel_vector.h>
#include <deal.II/lac/lapack_full_matrix.h>
#include <deal.II/lac/vector.h>

// ExaDG
#include <exadg/solvers_and_preconditioners/multigrid/multigrid_parameters.h>
#include <exadg/solvers_and_preconditioners/preconditioners/schwarz/patch_hdiv_condensed.h>
#include <exadg/solvers_and_preconditioners/preconditioners/schwarz/patch_layout.h>
#include <exadg/solvers_and_preconditioners/preconditioners/schwarz/patch_multigrid.h>
#include <exadg/solvers_and_preconditioners/preconditioners/schwarz/patch_smoother.h>
#include <exadg/solvers_and_preconditioners/preconditioners/schwarz/patch_space.h>
#include <exadg/solvers_and_preconditioners/preconditioners/schwarz/patch_woodbury.h>

namespace ExaDG
{
namespace Schwarz
{
/*
 * Solver for the problems of all locally owned patches of a PatchLayout:
 *
 *   dst = sum_P R_P^T A_P^{-1} R_P src,
 *
 * where R_P restricts to the degrees of freedom of the cells of patch P and
 * A_P = R_P A R_P^T is the operator restricted to the patch, i.e., with
 * homogeneous Dirichlet conditions on the patch boundary. Iterative solvers
 * replace A_P^{-1} by their approximation.
 */
template<typename Operator>
class PatchSolverBase
{
public:
  typedef typename Operator::value_type                      Number;
  typedef dealii::LinearAlgebra::distributed::Vector<Number> VectorType;

  virtual ~PatchSolverBase() = default;

  /*
   * Recomputes the data of the patch problems after a change of the
   * operator.
   */
  virtual void
  update() = 0;

  /*
   * Computes dst = sum_P R_P^T A_P^{-1} R_P src. Returns the maximum number
   * of iterations over all patches (0 for direct solvers).
   */
  virtual unsigned int
  solve(VectorType & dst, VectorType const & src) const = 0;

  /*
   * The same for the sum over the patches P with colors[P] == color, see
   * PatchColoring::get_colors().
   */
  virtual unsigned int
  solve_color(VectorType &                      dst,
              VectorType const &                src,
              std::vector<unsigned int> const & colors,
              unsigned int const                color) const = 0;

  /*
   * Whether solve() iterates, i.e., whether its return value is meaningful.
   */
  virtual bool
  is_iterative() const = 0;

  virtual void
  print_timings(dealii::ConditionalOStream const & /*pcout*/, MPI_Comm const & /*comm*/) const
  {
  }
};

/*
 * Global indices of the degrees of freedom of the locally owned patches of a
 * PatchLayout (sorted, each index once per patch, as continuous elements
 * share degrees of freedom between cells) and a partitioner with all of them
 * as owned or ghost entries. The degrees of freedom may belong to other
 * processes.
 */
template<int dim, typename Number>
class PatchDoFs
{
public:
  void
  reinit(PatchLayout<dim, Number> const & layout)
  {
    dealii::DoFHandler<dim> const & dof_handler =
      layout.get_matrix_free().get_dof_handler(layout.get_dof_index());
    auto const & fe = dof_handler.get_fe();
    auto const & constraints =
      layout.get_matrix_free().get_affine_constraints(layout.get_dof_index());

    // For H(div)-conforming vertex patches, functions in the patch subspace
    // have compact support in the patch star, so normal DoFs on exterior faces
    // of the star (visited by only one cell of the patch) and strongly
    // constrained boundary normal DoFs vanish.
    bool const is_hdiv_vertex_patch = (layout.type == PatchType::Vertex) and
                                      (fe.conforming_space == dealii::FiniteElementData<dim>::Hdiv);

    std::vector<std::vector<PatchCell>> const patch_cells =
      is_hdiv_vertex_patch ? layout.compute_hdiv_augmented_patch_cells() :
                             layout.compute_patch_cells();

    global_indices.resize(patch_cells.size());
    std::vector<dealii::types::global_dof_index> cell_dof_indices;
    std::vector<dealii::types::global_dof_index> face_dof_indices(
      is_hdiv_vertex_patch ? fe.n_dofs_per_face() : 0);
    std::map<dealii::types::global_dof_index, unsigned int> interior_face_dof_count;
    std::set<std::pair<int, int>>                           in_patch;
    for(unsigned int p = 0; p < patch_cells.size(); ++p)
    {
      std::vector<dealii::types::global_dof_index> & indices = global_indices[p];
      indices.clear();
      interior_face_dof_count.clear();
      in_patch.clear();
      if(is_hdiv_vertex_patch and not layout.on_level)
      {
        for(PatchCell const & pc : patch_cells[p])
          in_patch.insert({pc.tria_level, pc.tria_index});
      }

      for(PatchCell const & cell : patch_cells[p])
      {
        get_dof_indices(
          dof_handler, layout.on_level, cell.tria_level, cell.tria_index, cell_dof_indices);
        indices.insert(indices.end(), cell_dof_indices.begin(), cell_dof_indices.end());

        if(is_hdiv_vertex_patch)
        {
          if(layout.on_level)
          {
            typename dealii::DoFHandler<dim>::level_cell_iterator cell_it(
              &dof_handler.get_triangulation(), cell.tria_level, cell.tria_index, &dof_handler);
            for(unsigned int const f : cell_it->face_indices())
              if(not cell_it->at_boundary(f) or cell_it->has_periodic_neighbor(f))
              {
                cell_it->face(f)->get_mg_dof_indices(layout.level, face_dof_indices);
                for(auto const d : face_dof_indices)
                  ++interior_face_dof_count[d];
              }
          }
          else
          {
            typename dealii::DoFHandler<dim>::cell_iterator cell_it(
              &dof_handler.get_triangulation(), cell.tria_level, cell.tria_index, &dof_handler);
            for(unsigned int const f : cell_it->face_indices())
              if(not cell_it->at_boundary(f) or cell_it->has_periodic_neighbor(f))
              {
                cell_it->face(f)->get_dof_indices(face_dof_indices);
                if(cell_it->face(f)->has_children())
                {
                  bool all_subneighbors_in_patch = true;
                  for(unsigned int sf = 0; sf < cell_it->face(f)->n_children(); ++sf)
                  {
                    auto const sub_nbr = cell_it->neighbor_child_on_subface(f, sf);
                    if(in_patch.find({sub_nbr->level(), sub_nbr->index()}) == in_patch.end())
                    {
                      all_subneighbors_in_patch = false;
                      break;
                    }
                  }
                  if(all_subneighbors_in_patch)
                    for(auto const d : face_dof_indices)
                      interior_face_dof_count[d] += 2;
                }
                else
                {
                  for(auto const d : face_dof_indices)
                    ++interior_face_dof_count[d];
                }
              }
          }
        }
      }
      std::sort(indices.begin(), indices.end());
      indices.erase(std::unique(indices.begin(), indices.end()), indices.end());

      if(is_hdiv_vertex_patch)
      {
        indices.erase(std::remove_if(indices.begin(),
                                     indices.end(),
                                     [&](dealii::types::global_dof_index const d) {
                                       if(constraints.is_constrained(d))
                                         return true;
                                       auto const it = interior_face_dof_count.find(d);
                                       return (it != interior_face_dof_count.end() and
                                               it->second < 2);
                                     }),
                      indices.end());
      }
    }

    dealii::IndexSet const & locally_owned_dofs =
      layout.on_level ? dof_handler.locally_owned_mg_dofs(layout.level) :
                        dof_handler.locally_owned_dofs();

    std::vector<dealii::types::global_dof_index> relevant_dofs;
    for(auto const & indices : global_indices)
      relevant_dofs.insert(relevant_dofs.end(), indices.begin(), indices.end());
    std::sort(relevant_dofs.begin(), relevant_dofs.end());
    relevant_dofs.erase(std::unique(relevant_dofs.begin(), relevant_dofs.end()),
                        relevant_dofs.end());

    dealii::IndexSet ghost_dofs(locally_owned_dofs.size());
    ghost_dofs.add_indices(relevant_dofs.begin(), relevant_dofs.end());
    ghost_dofs.subtract_set(locally_owned_dofs);

    partitioner =
      std::make_shared<dealii::Utilities::MPI::Partitioner>(locally_owned_dofs,
                                                            ghost_dofs,
                                                            dof_handler.get_mpi_communicator());

    local_indices.resize(global_indices.size());
    for(unsigned int p = 0; p < global_indices.size(); ++p)
    {
      local_indices[p].resize(global_indices[p].size());
      for(unsigned int i = 0; i < global_indices[p].size(); ++i)
        local_indices[p][i] = partitioner->global_to_local(global_indices[p][i]);
    }
  }

  // global indices of the degrees of freedom of each locally owned patch
  std::vector<std::vector<dealii::types::global_dof_index>> global_indices;

  // the same indices within vectors with `partitioner`
  std::vector<std::vector<unsigned int>> local_indices;

  std::shared_ptr<dealii::Utilities::MPI::Partitioner const> partitioner;
};

/*
 * Direct solver: the patch matrices are cut out of the assembled sparse
 * matrix of the operator, see Operator::compute_patch_matrices(), and
 * inverted by LU factorization in the number type LUNumber, which may differ
 * from the number type of the operator. Works for any element (continuous or
 * discontinuous), dimension and number of components, on active meshes and
 * multigrid levels.
 */
template<typename Operator, typename LUNumber = typename Operator::value_type>
class PatchSolverDenseLU : public PatchSolverBase<Operator>
{
public:
  typedef typename PatchSolverBase<Operator>::Number     Number;
  typedef typename PatchSolverBase<Operator>::VectorType VectorType;

  static unsigned int const dim = Operator::dimension;

  PatchSolverDenseLU(Operator const & op_in, PatchDoFs<dim, Number> const & patch_dofs_in)
    : op(op_in), patch_dofs(patch_dofs_in)
  {
    src_extended.reinit(patch_dofs.partitioner);
    dst_extended.reinit(patch_dofs.partitioner);
  }

  void
  update() final
  {
    ++n_updates;
    dealii::Timer                             timer;
    std::vector<dealii::FullMatrix<LUNumber>> full_matrices;
    op.compute_patch_matrices(patch_dofs.global_indices, full_matrices);
    time_matrix_assembly += timer.wall_time();

    timer.restart();
    patch_matrices.resize(full_matrices.size());
    for(unsigned int p = 0; p < full_matrices.size(); ++p)
    {
      patch_matrices[p].reinit(full_matrices[p].m());
      if(full_matrices[p].m() == 0)
        continue;
      patch_matrices[p] = full_matrices[p];
      full_matrices[p].reinit(0, 0);
      patch_matrices[p].compute_lu_factorization();
    }
    time_patch_factorization += timer.wall_time();
  }

  unsigned int
  solve(VectorType & dst, VectorType const & src) const final
  {
    solve_patches(dst, src, [](unsigned int const) { return true; });

    return 0;
  }

  unsigned int
  solve_color(VectorType &                      dst,
              VectorType const &                src,
              std::vector<unsigned int> const & colors,
              unsigned int const                color) const final
  {
    solve_patches(dst, src, [&](unsigned int const p) { return colors[p] == color; });

    return 0;
  }

  bool
  is_iterative() const final
  {
    return false;
  }

  void
  print_timings(dealii::ConditionalOStream const & pcout, MPI_Comm const & comm) const final
  {
    double const t_asm      = dealii::Utilities::MPI::max(time_matrix_assembly, comm);
    double const t_fact     = dealii::Utilities::MPI::max(time_patch_factorization, comm);
    double const t_slv_loc  = dealii::Utilities::MPI::max(time_solve_local, comm);
    double const t_slv_comm = dealii::Utilities::MPI::max(time_solve_communication, comm);

    pcout << "  DenseLU timings (updates=" << n_updates << "): matrix_assembly=" << t_asm
          << " s, patch_factor=" << t_fact << " s, solve_local=" << t_slv_loc
          << " s, solve_comm=" << t_slv_comm << " s" << std::endl;
  }

private:
  /*
   * Solves the problems of the patches p with is_active(p) == true.
   */
  template<typename IsActive>
  void
  solve_patches(VectorType & dst, VectorType const & src, IsActive const & is_active) const
  {
    dealii::Timer timer;
    src_extended.copy_locally_owned_data_from(src);
    src_extended.update_ghost_values();
    time_solve_communication += timer.wall_time();

    timer.restart();
    dst_extended = 0.0;

    dealii::Vector<LUNumber> local_vector;
    for(unsigned int p = 0; p < patch_matrices.size(); ++p)
    {
      if(not is_active(p))
        continue;

      std::vector<unsigned int> const & indices = patch_dofs.local_indices[p];
      if(indices.empty())
        continue;

      local_vector.reinit(indices.size());
      for(unsigned int i = 0; i < indices.size(); ++i)
        local_vector[i] = src_extended.local_element(indices[i]);

      patch_matrices[p].solve(local_vector);

      for(unsigned int i = 0; i < indices.size(); ++i)
        dst_extended.local_element(indices[i]) += local_vector[i];
    }
    time_solve_local += timer.wall_time();

    timer.restart();
    dst_extended.compress(dealii::VectorOperation::add);
    src_extended.zero_out_ghost_values();

    dst.copy_locally_owned_data_from(dst_extended);
    time_solve_communication += timer.wall_time();
  }

  Operator const & op;

  PatchDoFs<dim, Number> const & patch_dofs;

  // LU factorizations of the patch matrices
  std::vector<dealii::LAPACKFullMatrix<LUNumber>> patch_matrices;

  mutable VectorType src_extended;
  mutable VectorType dst_extended;

  double         time_matrix_assembly     = 0.0;
  double         time_patch_factorization = 0.0;
  mutable double time_solve_local         = 0.0;
  mutable double time_solve_communication = 0.0;
  unsigned int   n_updates                = 0;
};

/*
 * Base class of the matrix-free patch solvers (discontinuous elements): the
 * problems of all patches are solved at once on the copies of the degrees of
 * freedom, see PatchLayout and Operator::apply_patch_operator(). All copies
 * of a cell get the values of src, and dst is the sum of the solutions in
 * the copies. solve_color() also solves the problems of all patches, with zero
 * right-hand side for the patches of all other colors.
 */
template<typename Operator>
class PatchSolverMatrixFree : public PatchSolverBase<Operator>
{
public:
  typedef typename PatchSolverBase<Operator>::Number              Number;
  typedef typename PatchSolverBase<Operator>::VectorType          VectorType;
  typedef dealii::LinearAlgebra::distributed::BlockVector<Number> BlockVectorType;

  static unsigned int const dim = Operator::dimension;

  PatchSolverMatrixFree(Operator const & op_in, PatchLayout<dim, Number> const & layout_in)
    : op(op_in), layout(layout_in)
  {
    AssertThrow(layout.has_copies(),
                dealii::ExcMessage("Matrix-free patch solvers are only implemented for "
                                   "discontinuous elements."));

    initialize_dg_vector(rhs);
    initialize_dg_vector(solution);
  }

  unsigned int
  solve(VectorType & dst, VectorType const & src) const final
  {
    for(unsigned int i = 0; i < layout.n_copies; ++i)
      rhs.block(i).copy_locally_owned_data_from(src);

    return solve_rhs(dst);
  }

  unsigned int
  solve_color(VectorType &                      dst,
              VectorType const &                src,
              std::vector<unsigned int> const & colors,
              unsigned int const                color) const final
  {
    rhs = 0.0;
    for(unsigned int cell = 0; cell < layout.n_cells; ++cell)
    {
      if(not layout.is_cell_valid(cell))
        continue;

      for(unsigned int i = 0; i < layout.n_copies; ++i)
        if(colors[layout.cell_patch[cell * layout.n_copies + i]] == color)
          for(unsigned int j = 0; j < layout.dofs_per_cell; ++j)
            rhs.block(i).local_element(layout.cell_dof_start[cell] + j) =
              src.local_element(layout.cell_dof_start[cell] + j);
    }

    return solve_rhs(dst);
  }

  bool
  is_iterative() const final
  {
    return true;
  }

protected:
  /*
   * Solves the patch problems on the copies, x = A_P^{-1} b for all patches
   * P. Returns the maximum number of iterations over all patches.
   */
  virtual unsigned int
  solve_copies(BlockVectorType & x, BlockVectorType const & b) const = 0;

  void
  initialize_dg_vector(BlockVectorType & vector) const
  {
    vector.reinit(layout.n_copies);
    for(unsigned int i = 0; i < layout.n_copies; ++i)
      op.initialize_dof_vector(vector.block(i));
    vector.collect_sizes();
  }

  void
  apply_patch_operator(BlockVectorType & dst, BlockVectorType const & src) const
  {
    op.apply_patch_operator(dst, src, layout);
  }

  Operator const & op;

  PatchLayout<dim, Number> const & layout;

private:
  /*
   * Solves the patch problems for `rhs` and adds up the copies.
   */
  unsigned int
  solve_rhs(VectorType & dst) const
  {
    unsigned int const iterations = solve_copies(solution, rhs);

    dst = solution.block(0);
    for(unsigned int i = 1; i < layout.n_copies; ++i)
      dst += solution.block(i);

    return iterations;
  }

  mutable BlockVectorType rhs, solution;
};

/*
 * Krylov solver (CG or GMRES) for all patches at once with separate scalars
 * for each patch, see BatchedKrylov, preconditioned by point Jacobi, block
 * Jacobi (cell blocks of the operator), or one cycle of the patch multigrid
 * method. Optionally, the Krylov solver is combined with a correction in the
 * divergence-free subspace, see DivergenceFreeCorrection. Unless the patch
 * problems are solved accurately, the result depends nonlinearly on src.
 */
template<typename Operator>
class PatchSolverKrylov : public PatchSolverMatrixFree<Operator>
{
public:
  typedef PatchSolverMatrixFree<Operator> Base;
  typedef typename Base::Number           Number;
  typedef typename Base::VectorType       VectorType;
  typedef typename Base::BlockVectorType  BlockVectorType;
  typedef PatchSpace<BlockVectorType>     Space;
  static unsigned int const               dim = Operator::dimension;

  PatchSolverKrylov(Operator const &                 op_in,
                    PatchLayout<dim, Number> const & layout_in,
                    VertexPatchData const &          data_in)
    : Base(op_in, layout_in), data(data_in)
  {
    auto const initialize_vector = [&](BlockVectorType & vector) {
      this->initialize_dg_vector(vector);
    };

    space.reinit(this->layout.reduction, get_copy_segments(this->layout), initialize_vector);

    krylov_solver =
      create_krylov_solver(data.solver == VertexPatchSolver::GMRES, space, data.solver_data);

    if(data.preconditioner == VertexPatchSolverPreconditioner::BlockJacobi)
      cell_blocks.reinit(this->op, this->layout, data.cell_blocks);

    if(data.preconditioner == VertexPatchSolverPreconditioner::Multigrid)
    {
      AssertThrow(data.multigrid.is_linear(),
                  dealii::ExcMessage("The preconditioner of the Krylov patch solvers has to be "
                                     "linear, i.e., no GMRES smoother and no minimal residual "
                                     "coarse correction in the patch multigrid method."));

      multigrid = std::make_unique<PatchMultigrid<Operator>>();
      multigrid->reinit(this->op, this->layout, data.multigrid, initialize_vector);
    }

    divergence_free_correction.reinit(this->op,
                                      this->layout,
                                      data.divergence_free_correction,
                                      initialize_vector);
  }

  void
  update() final
  {
    if(data.preconditioner == VertexPatchSolverPreconditioner::PointJacobi)
    {
      this->op.initialize_dof_vector(inverse_diagonal);
      this->op.calculate_inverse_diagonal(inverse_diagonal);
    }

    if(data.preconditioner == VertexPatchSolverPreconditioner::BlockJacobi)
      cell_blocks.update();

    if(multigrid)
      multigrid->update();

    divergence_free_correction.update();
  }

private:
  unsigned int
  solve_copies(BlockVectorType & x, BlockVectorType const & b) const final
  {
    unsigned int iterations = 0;
    divergence_free_correction.apply(x, b, [&](BlockVectorType & dst, BlockVectorType const & src) {
      iterations = krylov_solver->solve(
        dst,
        src,
        [&](BlockVectorType & d, BlockVectorType const & s) { this->apply_patch_operator(d, s); },
        [&](BlockVectorType & d, BlockVectorType const & s) { apply_preconditioner(d, s); },
        true /* zero initial guess */);
    });
    return iterations;
  }

  void
  apply_preconditioner(BlockVectorType & dst, BlockVectorType const & src) const
  {
    switch(data.preconditioner)
    {
      case VertexPatchSolverPreconditioner::None:
        dst = src;
        break;
      case VertexPatchSolverPreconditioner::PointJacobi:
        for(unsigned int i = 0; i < this->layout.n_copies; ++i)
        {
          dst.block(i) = src.block(i);
          dst.block(i).scale(inverse_diagonal);
        }
        break;
      case VertexPatchSolverPreconditioner::BlockJacobi:
        cell_blocks.vmult(dst, src);
        break;
      case VertexPatchSolverPreconditioner::Multigrid:
        multigrid->vmult(dst, src);
        break;
      default:
        AssertThrow(false, dealii::ExcNotImplemented());
    }
  }

  VertexPatchData const data;

  Space                                             space;
  std::unique_ptr<BatchedKrylov::SolverBase<Space>> krylov_solver;
  std::unique_ptr<PatchMultigrid<Operator>>         multigrid;
  VectorType                                        inverse_diagonal;
  CellBlockInverse<Operator>                        cell_blocks;
  DivergenceFreeCorrection<Operator>                divergence_free_correction;
};

/*
 * A fixed number of cycles of the patch multigrid method for all patches at
 * once, see PatchMultigrid.
 */
template<typename Operator>
class PatchSolverMultigrid : public PatchSolverMatrixFree<Operator>
{
public:
  typedef PatchSolverMatrixFree<Operator> Base;
  typedef typename Base::Number           Number;
  typedef typename Base::BlockVectorType  BlockVectorType;
  static unsigned int const               dim = Operator::dimension;

  PatchSolverMultigrid(Operator const &                 op_in,
                       PatchLayout<dim, Number> const & layout_in,
                       VertexPatchMultigridData const & data_in)
    : Base(op_in, layout_in), data(data_in)
  {
    multigrid.reinit(this->op, this->layout, data, [&](BlockVectorType & vector) {
      this->initialize_dg_vector(vector);
    });

    if(data.n_cycles > 1)
    {
      this->initialize_dg_vector(residual);
      this->initialize_dg_vector(correction);
    }
  }

  void
  update() final
  {
    multigrid.update();
  }

private:
  unsigned int
  solve_copies(BlockVectorType & x, BlockVectorType const & b) const final
  {
    multigrid.vmult(x, b);
    for(unsigned int cycle = 1; cycle < data.n_cycles; ++cycle)
    {
      this->apply_patch_operator(residual, x);
      residual.sadd(-1.0, 1.0, b);
      multigrid.vmult(correction, residual);
      x += correction;
    }
    return data.n_cycles;
  }

  VertexPatchMultigridData const data;

  PatchMultigrid<Operator> multigrid;

  mutable BlockVectorType residual, correction;
};

} // namespace Schwarz
} // namespace ExaDG

#endif /* EXADG_SOLVERS_AND_PRECONDITIONERS_PRECONDITIONERS_SCHWARZ_PATCH_SOLVERS_H_ */
