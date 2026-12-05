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

#ifndef EXADG_SOLVERS_AND_PRECONDITIONERS_PRECONDITIONERS_SCHWARZ_PATCH_WOODBURY_H_
#define EXADG_SOLVERS_AND_PRECONDITIONERS_PRECONDITIONERS_SCHWARZ_PATCH_WOODBURY_H_

// C/C++
#include <algorithm>
#include <cmath>
#include <vector>

// deal.II
#include <deal.II/base/mpi.h>
#include <deal.II/lac/full_matrix.h>
#include <deal.II/lac/lapack_full_matrix.h>
#include <deal.II/lac/vector.h>

// ExaDG
#include <exadg/solvers_and_preconditioners/multigrid/multigrid_parameters.h>
#include <exadg/solvers_and_preconditioners/preconditioners/schwarz/patch_layout.h>
#include <exadg/solvers_and_preconditioners/preconditioners/schwarz/patch_woodbury_data.h>

namespace ExaDG
{
namespace Schwarz
{
template<typename Operator>
class PatchSolverBase;

/*
 * Matrix-free compressed-Schur Woodbury vertex-patch solver for augmented
 * velocity operators K_P = A_P + gamma * B_hat_P^T * B_hat_P:
 *
 *   K_tilde_P^{-1} = D_{A,P}^{-1}
 *                  - D_{A,P}^{-1} B_hat_P^T S_P^{-1} B_hat_P D_{A,P}^{-1},
 *
 * with S_P = gamma^{-1} I + B_hat_P D_{A,P}^{-1} B_hat_P^T, where D_{A,P} is
 * the cell-block diagonal of A_P (shared across patches) and B_hat_P is the
 * exact face-trace-compressed augmented constraint block of patch P.
 *
 * - `woodbury_inner_iterations == 0`: applies K_tilde_P^{-1} directly (linear,
 *   zero inner matvecs, no off-diagonal face blocks needed).
 * - `woodbury_inner_iterations > 0`: runs up to `woodbury_inner_iterations`
 *   steps of right-preconditioned local patch GMRES on K_P preconditioned by
 *   K_tilde_P^{-1} to relative tolerance `solver_data.rel_tol`.
 */
template<typename Operator>
class PatchSolverWoodbury : public PatchSolverBase<Operator>
{
public:
  typedef typename PatchSolverBase<Operator>::Number     Number;
  typedef typename PatchSolverBase<Operator>::VectorType VectorType;

  static unsigned int const dim = Operator::dimension;

  PatchSolverWoodbury(Operator const &                 op_in,
                      PatchLayout<dim, Number> const & layout_in,
                      VertexPatchData const &          data_in)
    : op(op_in),
      layout(layout_in),
      inner_iterations(data_in.woodbury_inner_iterations),
      rel_tol(data_in.solver_data.rel_tol)
  {
    op.setup_woodbury_patch_data(layout, system, inner_iterations > 0);

    src_extended.reinit(system.partitioner);
    dst_extended.reinit(system.partitioner);

    cell_A_lu.resize(system.cells.size());
    S_lu.resize(system.patches.size());
  }

  void
  update() final
  {
    if(system.refresh_b_hat_on_update)
      op.setup_woodbury_patch_data(layout, system, inner_iterations > 0);

    op.update_woodbury_patch_data(system, inner_iterations > 0);

    unsigned int const n_u_cell = system.n_u_cell;

    // 1) Factor shared cell diagonal blocks A_c (once per active/ghost cell).
    cell_A_lu.resize(system.cells.size());
    for(unsigned int c = 0; c < system.cells.size(); ++c)
    {
      cell_A_lu[c].reinit(n_u_cell);
      cell_A_lu[c] = system.cell_A[c];
      cell_A_lu[c].compute_lu_factorization();
    }

    // 2) Assemble and factor compressed Schur complements S_P per owned patch.
    S_lu.resize(system.patches.size());
    dealii::LAPACKFullMatrix<double> Y;
    dealii::LAPACKFullMatrix<double> S_c;

    if(system.gamma > 0.0)
    {
      double const inv_gamma = 1.0 / system.gamma;
      for(unsigned int p = 0; p < system.patches.size(); ++p)
      {
        auto const &       patch = system.patches[p];
        unsigned int const r_eff = patch.r_eff;
        if(r_eff == 0)
          continue;

        S_lu[p].reinit(r_eff);
        S_lu[p] = 0.0;
        for(unsigned int i = 0; i < r_eff; ++i)
          S_lu[p](i, i) = inv_gamma;

        for(auto const & pc : patch.cells)
        {
          unsigned int const m = pc.row_indices.size();
          if(m == 0)
            continue;

          // Y = A_c^{-1} B_hat_c^T  (n_u_cell x m)
          Y.reinit(n_u_cell, m);
          for(unsigned int i = 0; i < m; ++i)
            for(unsigned int j = 0; j < n_u_cell; ++j)
              Y(j, i) = pc.B_hat(i, j);

          cell_A_lu[pc.cell_index].solve(Y);

          // S_c = B_hat_c * Y  (m x m)
          S_c.reinit(m, m);
          pc.B_hat.mmult(S_c, Y);

          for(unsigned int i = 0; i < m; ++i)
          {
            unsigned int const ri = pc.row_indices[i];
            for(unsigned int j = 0; j < m; ++j)
              S_lu[p](ri, pc.row_indices[j]) += S_c(i, j);
          }
        }

        S_lu[p].compute_lu_factorization();
      }
    }
  }

  unsigned int
  solve(VectorType & dst, VectorType const & src) const final
  {
    return solve_patches(dst, src, [](unsigned int const) { return true; });
  }

  unsigned int
  solve_color(VectorType &                      dst,
              VectorType const &                src,
              std::vector<unsigned int> const & colors,
              unsigned int const                color) const final
  {
    return solve_patches(dst, src, [&](unsigned int const p) { return colors[p] == color; });
  }

  bool
  is_iterative() const final
  {
    return inner_iterations > 0;
  }

private:
  void
  apply_woodbury(unsigned int const             p,
                 dealii::Vector<double> &       dst,
                 dealii::Vector<double> const & src) const
  {
    auto const &       patch    = system.patches[p];
    unsigned int const n_u_cell = system.n_u_cell;
    unsigned int const n_cells  = patch.cells.size();
    unsigned int const r_eff    = patch.r_eff;

    // 1) z_c = A_c^{-1} b_c  and  q = sum_c B_hat_c z_c
    bool const use_schur = (system.gamma > 0.0 and r_eff > 0);
    if(use_schur)
    {
      q_buf.reinit(r_eff);
      q_buf = 0.0;
    }

    z_c_buf.reinit(n_u_cell);
    for(unsigned int lc = 0; lc < n_cells; ++lc)
    {
      auto const &       pc     = patch.cells[lc];
      unsigned int const offset = lc * n_u_cell;

      for(unsigned int j = 0; j < n_u_cell; ++j)
        z_c_buf[j] = src[offset + j];

      cell_A_lu[pc.cell_index].solve(z_c_buf);

      for(unsigned int j = 0; j < n_u_cell; ++j)
        dst[offset + j] = z_c_buf[j];

      if(use_schur and not pc.row_indices.empty())
      {
        q_c_buf.reinit(pc.row_indices.size());
        pc.B_hat.vmult(q_c_buf, z_c_buf);
        for(unsigned int i = 0; i < pc.row_indices.size(); ++i)
          q_buf[pc.row_indices[i]] += q_c_buf[i];
      }
    }

    if(not use_schur)
      return;

    // 2) q <- S_P^{-1} q
    S_lu[p].solve(q_buf);

    // 3) dst_c <- z_c - A_c^{-1} (B_hat_c^T q_c)
    for(unsigned int lc = 0; lc < n_cells; ++lc)
    {
      auto const & pc = patch.cells[lc];
      if(pc.row_indices.empty())
        continue;

      unsigned int const offset = lc * n_u_cell;
      q_c_buf.reinit(pc.row_indices.size());
      for(unsigned int i = 0; i < pc.row_indices.size(); ++i)
        q_c_buf[i] = q_buf[pc.row_indices[i]];

      pc.B_hat.Tvmult(z_c_buf, q_c_buf);
      cell_A_lu[pc.cell_index].solve(z_c_buf);

      for(unsigned int j = 0; j < n_u_cell; ++j)
        dst[offset + j] -= z_c_buf[j];
    }
  }

  void
  apply_patch_K(unsigned int const             p,
                dealii::Vector<double> &       dst,
                dealii::Vector<double> const & src) const
  {
    auto const &       patch    = system.patches[p];
    unsigned int const n_u_cell = system.n_u_cell;
    unsigned int const n_cells  = patch.cells.size();
    unsigned int const r_eff    = patch.r_eff;

    // 1) Cell-diagonal A_c v_c and augmented q = B_hat_P v
    bool const use_aug = (system.gamma > 0.0 and r_eff > 0);
    if(use_aug)
    {
      q_buf.reinit(r_eff);
      q_buf = 0.0;
    }

    v_c_buf.reinit(n_u_cell);
    y_c_buf.reinit(n_u_cell);

    for(unsigned int lc = 0; lc < n_cells; ++lc)
    {
      auto const &       pc     = patch.cells[lc];
      unsigned int const offset = lc * n_u_cell;

      for(unsigned int j = 0; j < n_u_cell; ++j)
        v_c_buf[j] = src[offset + j];

      system.cell_A[pc.cell_index].vmult(y_c_buf, v_c_buf);

      for(unsigned int j = 0; j < n_u_cell; ++j)
        dst[offset + j] = y_c_buf[j];

      if(use_aug and not pc.row_indices.empty())
      {
        q_c_buf.reinit(pc.row_indices.size());
        pc.B_hat.vmult(q_c_buf, v_c_buf);
        for(unsigned int i = 0; i < pc.row_indices.size(); ++i)
          q_buf[pc.row_indices[i]] += q_c_buf[i];
      }
    }

    // 2) Off-diagonal interior faces of patch P
    for(auto const & face : patch.interior_faces)
    {
      unsigned int const off_a = face.lc_a * n_u_cell;
      unsigned int const off_b = face.lc_b * n_u_cell;

      auto const & A_ab =
        face.forward ? system.face_A_ab[face.face_index] : system.face_A_ba[face.face_index];
      auto const & A_ba =
        face.forward ? system.face_A_ba[face.face_index] : system.face_A_ab[face.face_index];

      // dst_a += A_ab * src_b
      for(unsigned int j = 0; j < n_u_cell; ++j)
        v_c_buf[j] = src[off_b + j];
      A_ab.vmult(y_c_buf, v_c_buf);
      for(unsigned int j = 0; j < n_u_cell; ++j)
        dst[off_a + j] += y_c_buf[j];

      // dst_b += A_ba * src_a
      for(unsigned int j = 0; j < n_u_cell; ++j)
        v_c_buf[j] = src[off_a + j];
      A_ba.vmult(y_c_buf, v_c_buf);
      for(unsigned int j = 0; j < n_u_cell; ++j)
        dst[off_b + j] += y_c_buf[j];
    }

    // 3) Augmented term: dst_c += gamma * B_hat_c^T q_c
    if(use_aug)
    {
      q_buf *= system.gamma;
      for(unsigned int lc = 0; lc < n_cells; ++lc)
      {
        auto const & pc = patch.cells[lc];
        if(pc.row_indices.empty())
          continue;

        unsigned int const offset = lc * n_u_cell;
        q_c_buf.reinit(pc.row_indices.size());
        for(unsigned int i = 0; i < pc.row_indices.size(); ++i)
          q_c_buf[i] = q_buf[pc.row_indices[i]];

        pc.B_hat.Tvmult(y_c_buf, q_c_buf);
        for(unsigned int j = 0; j < n_u_cell; ++j)
          dst[offset + j] += y_c_buf[j];
      }
    }
  }

  /*
   * Right-preconditioned GMRES(m) on patch p solving K_P x = b with
   * preconditioner K_tilde_P^{-1} (Woodbury) and zero initial guess.
   */
  unsigned int
  solve_patch_gmres(unsigned int const             p,
                    dealii::Vector<double> &       x,
                    dealii::Vector<double> const & b) const
  {
    unsigned int const n_P  = b.size();
    unsigned int const m    = inner_iterations;
    double const       beta = b.l2_norm();

    x.reinit(n_P);
    x = 0.0;
    if(beta <= 1.e-30)
      return 0;

    std::vector<dealii::Vector<double>> V(m + 1, dealii::Vector<double>(n_P));
    std::vector<dealii::Vector<double>> Z(m, dealii::Vector<double>(n_P));
    dealii::FullMatrix<double>          H(m + 1, m);
    std::vector<double>                 cs(m, 0.0), sn(m, 0.0), g(m + 1, 0.0);

    V[0] = b;
    V[0] /= beta;
    g[0] = beta;

    dealii::Vector<double> w(n_P);
    unsigned int           k_done = 0;

    for(unsigned int j = 0; j < m; ++j)
    {
      apply_woodbury(p, Z[j], V[j]);
      apply_patch_K(p, w, Z[j]);

      // Modified Gram-Schmidt
      for(unsigned int i = 0; i <= j; ++i)
      {
        double const h_ij = w * V[i];
        H(i, j)           = h_ij;
        w.add(-h_ij, V[i]);
      }

      double const h_next = w.l2_norm();
      H(j + 1, j)         = h_next;

      if(h_next > 1.e-15 * beta)
      {
        V[j + 1] = w;
        V[j + 1] /= h_next;
      }

      // Apply previous Givens rotations to column j of H
      for(unsigned int i = 0; i < j; ++i)
      {
        double const temp = cs[i] * H(i, j) + sn[i] * H(i + 1, j);
        H(i + 1, j)       = -sn[i] * H(i, j) + cs[i] * H(i + 1, j);
        H(i, j)           = temp;
      }

      // Compute new Givens rotation eliminating H(j+1, j)
      double const denom = std::hypot(H(j, j), H(j + 1, j));
      if(denom > 0.0)
      {
        cs[j] = H(j, j) / denom;
        sn[j] = H(j + 1, j) / denom;
      }
      else
      {
        cs[j] = 1.0;
        sn[j] = 0.0;
      }

      H(j, j)     = cs[j] * H(j, j) + sn[j] * H(j + 1, j);
      H(j + 1, j) = 0.0;

      double const g_j = g[j];
      g[j]             = cs[j] * g_j;
      g[j + 1]         = -sn[j] * g_j;

      k_done = j + 1;
      if(std::abs(g[j + 1]) <= rel_tol * beta or h_next <= 1.e-15 * beta)
        break;
    }

    // Back-substitution for y
    std::vector<double> y(k_done, 0.0);
    for(int i = int(k_done) - 1; i >= 0; --i)
    {
      double sum = g[i];
      for(unsigned int j = i + 1; j < k_done; ++j)
        sum -= H(i, j) * y[j];
      y[i] = (std::abs(H(i, i)) > 1.e-30) ? (sum / H(i, i)) : 0.0;
    }

    for(unsigned int j = 0; j < k_done; ++j)
      x.add(y[j], Z[j]);

    return k_done;
  }

  template<typename IsActive>
  unsigned int
  solve_patches(VectorType & dst, VectorType const & src, IsActive const & is_active) const
  {
    src_extended.copy_locally_owned_data_from(src);
    src_extended.update_ghost_values();
    dst_extended = 0.0;

    unsigned int const n_u_cell = system.n_u_cell;
    unsigned int       max_it   = 0;

    if(inner_iterations == 0)
    {
      // Fast linear Woodbury path: since A_c^{-1} is shared across all patches
      // touching cell c and all active patches see the same RHS b_c, we solve
      // z_c = A_c^{-1} b_c ONCE per touched cell, accumulate the Schur back-
      // projection t_c = sum_{P ni c} B_hat_{P,c}^T q_{P,c}, and apply A_c^{-1}
      // ONCE per touched cell at the end (8x fewer cell LU solves in 3D!).
      unsigned int const n_sys_cells = system.cells.size();
      cell_active_count.assign(n_sys_cells, 0);

      for(unsigned int p = 0; p < system.patches.size(); ++p)
      {
        if(not is_active(p))
          continue;
        for(auto const & pc : system.patches[p].cells)
          ++cell_active_count[pc.cell_index];
      }

      if(cell_z.size() != n_sys_cells)
      {
        cell_z.resize(n_sys_cells, dealii::Vector<double>(n_u_cell));
        cell_t.resize(n_sys_cells, dealii::Vector<double>(n_u_cell));
      }

      for(unsigned int c = 0; c < n_sys_cells; ++c)
      {
        if(cell_active_count[c] == 0)
          continue;
        auto const & dofs = system.cells[c].dof_local_indices;
        auto &       zc   = cell_z[c];
        for(unsigned int j = 0; j < n_u_cell; ++j)
          zc[j] = double(src_extended.local_element(dofs[j]));
        cell_A_lu[c].solve(zc);
        cell_t[c] = 0.0;
      }

      if(system.gamma > 0.0)
      {
        for(unsigned int p = 0; p < system.patches.size(); ++p)
        {
          if(not is_active(p))
            continue;
          auto const &       patch = system.patches[p];
          unsigned int const r_eff = patch.r_eff;
          if(r_eff == 0)
            continue;

          q_buf.reinit(r_eff);
          q_buf = 0.0;

          for(auto const & pc : patch.cells)
          {
            if(pc.row_indices.empty())
              continue;
            q_c_buf.reinit(pc.row_indices.size());
            pc.B_hat.vmult(q_c_buf, cell_z[pc.cell_index]);
            for(unsigned int i = 0; i < pc.row_indices.size(); ++i)
              q_buf[pc.row_indices[i]] += q_c_buf[i];
          }

          S_lu[p].solve(q_buf);

          for(auto const & pc : patch.cells)
          {
            if(pc.row_indices.empty())
              continue;
            q_c_buf.reinit(pc.row_indices.size());
            for(unsigned int i = 0; i < pc.row_indices.size(); ++i)
              q_c_buf[i] = q_buf[pc.row_indices[i]];
            pc.B_hat.Tvmult(cell_t[pc.cell_index], q_c_buf, true /* adding */);
          }
        }
      }

      for(unsigned int c = 0; c < n_sys_cells; ++c)
      {
        unsigned int const mult = cell_active_count[c];
        if(mult == 0)
          continue;
        auto const & dofs = system.cells[c].dof_local_indices;
        auto const & zc   = cell_z[c];
        if(system.gamma > 0.0)
        {
          auto & tc = cell_t[c];
          cell_A_lu[c].solve(tc);
          for(unsigned int j = 0; j < n_u_cell; ++j)
            dst_extended.local_element(dofs[j]) += Number(double(mult) * zc[j] - tc[j]);
        }
        else
        {
          for(unsigned int j = 0; j < n_u_cell; ++j)
            dst_extended.local_element(dofs[j]) += Number(double(mult) * zc[j]);
        }
      }
    }
    else
    {
      dealii::Vector<double> b_patch;
      dealii::Vector<double> x_patch;

      for(unsigned int p = 0; p < system.patches.size(); ++p)
      {
        if(not is_active(p))
          continue;

        auto const &       patch = system.patches[p];
        unsigned int const n_P   = patch.cells.size() * n_u_cell;
        b_patch.reinit(n_P);
        x_patch.reinit(n_P);

        for(unsigned int lc = 0; lc < patch.cells.size(); ++lc)
        {
          auto const &       dofs   = system.cells[patch.cells[lc].cell_index].dof_local_indices;
          unsigned int const offset = lc * n_u_cell;
          for(unsigned int j = 0; j < n_u_cell; ++j)
            b_patch[offset + j] = double(src_extended.local_element(dofs[j]));
        }

        max_it = std::max(max_it, solve_patch_gmres(p, x_patch, b_patch));

        for(unsigned int lc = 0; lc < patch.cells.size(); ++lc)
        {
          auto const &       dofs   = system.cells[patch.cells[lc].cell_index].dof_local_indices;
          unsigned int const offset = lc * n_u_cell;
          for(unsigned int j = 0; j < n_u_cell; ++j)
            dst_extended.local_element(dofs[j]) += Number(x_patch[offset + j]);
        }
      }
    }

    dst_extended.compress(dealii::VectorOperation::add);
    src_extended.zero_out_ghost_values();
    dst.copy_locally_owned_data_from(dst_extended);

    if(inner_iterations > 0)
      max_it = dealii::Utilities::MPI::max(max_it, system.partitioner->get_mpi_communicator());

    return max_it;
  }

  Operator const &                 op;
  PatchLayout<dim, Number> const & layout;
  unsigned int const               inner_iterations;
  double const                     rel_tol;

  WoodburyPatchSystem<dim> system;

  std::vector<dealii::LAPACKFullMatrix<double>> cell_A_lu;
  std::vector<dealii::LAPACKFullMatrix<double>> S_lu;

  mutable VectorType                          src_extended;
  mutable VectorType                          dst_extended;
  mutable std::vector<unsigned int>           cell_active_count;
  mutable std::vector<dealii::Vector<double>> cell_z;
  mutable std::vector<dealii::Vector<double>> cell_t;
  mutable dealii::Vector<double>              z_c_buf;
  mutable dealii::Vector<double>              v_c_buf;
  mutable dealii::Vector<double>              y_c_buf;
  mutable dealii::Vector<double>              q_buf;
  mutable dealii::Vector<double>              q_c_buf;
};

} // namespace Schwarz
} // namespace ExaDG

#endif /* EXADG_SOLVERS_AND_PRECONDITIONERS_PRECONDITIONERS_SCHWARZ_PATCH_WOODBURY_H_ */
