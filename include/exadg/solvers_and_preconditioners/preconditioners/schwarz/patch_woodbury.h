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
#include <deal.II/base/conditional_ostream.h>
#include <deal.II/base/mpi.h>
#include <deal.II/base/timer.h>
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
/*
 * Inlined column-major LU factorization with partial pivoting and pre-inverted
 * diagonal entries for fast SIMD back-substitution on small dense cell and
 * compressed-Schur blocks without external Fortran BLAS/LAPACK call overhead.
 */
struct FlatLU
{
  unsigned int              n = 0;
  std::vector<double>       lu;
  std::vector<unsigned int> piv;

  template<typename MatrixType>
  void
  factor(MatrixType const & A)
  {
    n = A.m();
    AssertDimension(A.n(), n);
    lu.resize(n * n);
    piv.resize(n);
    for(unsigned int j = 0; j < n; ++j)
    {
      piv[j]           = j;
      double * col_ptr = lu.data() + j * n;
      for(unsigned int i = 0; i < n; ++i)
        col_ptr[i] = A(i, j);
    }

    for(unsigned int k = 0; k < n; ++k)
    {
      double *     col_k = lu.data() + k * n;
      unsigned int p_row = k;
      double       max_v = std::abs(col_k[k]);
      for(unsigned int i = k + 1; i < n; ++i)
      {
        double const v = std::abs(col_k[i]);
        if(v > max_v)
        {
          max_v = v;
          p_row = i;
        }
      }
      piv[k] = p_row;
      if(p_row != k)
      {
        for(unsigned int j = 0; j < n; ++j)
          std::swap(lu[j * n + k], lu[j * n + p_row]);
      }

      Assert(std::abs(col_k[k]) > 1.e-300, dealii::ExcMessage("Singular block in FlatLU."));
      double const inv_piv = 1.0 / col_k[k];
      col_k[k]             = inv_piv;
      for(unsigned int i = k + 1; i < n; ++i)
        col_k[i] *= inv_piv;

      for(unsigned int j = k + 1; j < n; ++j)
      {
        double * __restrict col_j = lu.data() + j * n;
        double const u_kj         = col_j[k];
        if(u_kj == 0.0)
          continue;
        for(unsigned int i = k + 1; i < n; ++i)
          col_j[i] -= col_k[i] * u_kj;
      }
    }
  }

  inline void
  solve(double * __restrict x) const
  {
    for(unsigned int k = 0; k < n; ++k)
    {
      unsigned int const p = piv[k];
      if(p != k)
        std::swap(x[k], x[p]);
    }

    for(unsigned int k = 0; k < n; ++k)
    {
      double const xk                 = x[k];
      double const * __restrict col_k = lu.data() + k * n;
      for(unsigned int i = k + 1; i < n; ++i)
        x[i] -= col_k[i] * xk;
    }

    for(int k = int(n) - 1; k >= 0; --k)
    {
      double const * __restrict col_k = lu.data() + static_cast<unsigned int>(k) * n;
      double const xk                 = x[k] * col_k[k];
      x[k]                            = xk;
      for(int i = 0; i < k; ++i)
        x[i] -= col_k[i] * xk;
    }
  }
};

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
    system.compress_traces         = data_in.woodbury_compress_traces;
    system.share_cell_factors      = data_in.woodbury_share_cell_factors;
    system.cache_unweighted_traces = data_in.woodbury_cache_unweighted_traces;

    if(system.cache_unweighted_traces)
    {
      op.setup_woodbury_patch_data(layout, system, inner_iterations > 0);
      src_extended.reinit(system.partitioner);
      dst_extended.reinit(system.partitioner);
      cell_A_lu.resize(system.cells.size());
      S_lu.resize(system.patches.size());
    }
  }

  void
  update() final
  {
    dealii::Timer total_timer;

    // Uncached ablation mode: rebuild geometric B_{Q,P}, QR compression, and
    // MPI schedules from scratch on every viscosity-metric update.
    if(not system.cache_unweighted_traces and
       (system.n_setups == 0 or system.refresh_b_hat_on_update))
    {
      op.setup_woodbury_patch_data(layout, system, inner_iterations > 0);
      src_extended.reinit(system.partitioner);
      dst_extended.reinit(system.partitioner);
    }

    op.update_woodbury_patch_data(system, inner_iterations > 0);

    unsigned int max_n_u = 0;
    for(auto const & cell : system.cells)
      max_n_u = std::max(max_n_u, cell.n_u());

    // 1) Factor cell diagonal blocks A_c (shared once per cell, or per
    //    patch-cell incidence in unshared ablation mode).
    dealii::Timer timer;
    if(system.share_cell_factors)
    {
      cell_A_lu.resize(system.cells.size());
      for(unsigned int c = 0; c < system.cells.size(); ++c)
        cell_A_lu[c].factor(system.cell_A[c]);
      unshared_cell_A_lu.clear();
    }
    else
    {
      cell_A_lu.clear();
      unshared_cell_A_lu.resize(system.patches.size());
      for(unsigned int p = 0; p < system.patches.size(); ++p)
      {
        auto const & patch = system.patches[p];
        unshared_cell_A_lu[p].resize(patch.cells.size());
        for(unsigned int lc = 0; lc < patch.cells.size(); ++lc)
          unshared_cell_A_lu[p][lc].factor(system.cell_A[patch.cells[lc].cell_index]);
      }
    }
    system.time_cell_factorization += timer.wall_time();

    // 2) Assemble and factor compressed Schur complements S_P per owned patch.
    timer.restart();
    S_lu.resize(system.patches.size());
    dealii::FullMatrix<double> S_mat;
    std::vector<double>        y_col(max_n_u);

    if(system.gamma > 0.0)
    {
      double const inv_gamma = 1.0 / system.gamma;
      for(unsigned int p = 0; p < system.patches.size(); ++p)
      {
        auto const &       patch = system.patches[p];
        unsigned int const r_eff = patch.r_eff;
        if(r_eff == 0)
          continue;

        S_mat.reinit(r_eff, r_eff);
        S_mat = 0.0;
        for(unsigned int i = 0; i < r_eff; ++i)
          S_mat(i, i) = inv_gamma;

        for(unsigned int lc = 0; lc < patch.cells.size(); ++lc)
        {
          auto const &       pc       = patch.cells[lc];
          unsigned int const n_u_cell = system.cells[pc.cell_index].n_u();
          unsigned int const m        = pc.row_indices.size();
          if(m == 0)
            continue;

          FlatLU const & cell_lu =
            system.share_cell_factors ? cell_A_lu[pc.cell_index] : unshared_cell_A_lu[p][lc];

          // Solve y_col = A_c^{-1} (B_hat_c^T e_col) for each row col = 0 .. m-1
          for(unsigned int col = 0; col < m; ++col)
          {
            for(unsigned int j = 0; j < n_u_cell; ++j)
              y_col[j] = pc.B_hat(col, j);
            cell_lu.solve(y_col.data());

            unsigned int const r_col = pc.row_indices[col];
            for(unsigned int row = 0; row < m; ++row)
            {
              double s = 0.0;
              for(unsigned int j = 0; j < n_u_cell; ++j)
                s += pc.B_hat(row, j) * y_col[j];
              S_mat(pc.row_indices[row], r_col) += s;
            }
          }
        }

        S_lu[p].factor(S_mat);
      }
    }
    system.time_patch_factorization += timer.wall_time();

    // 3) Pre-allocate flat row-major B_hat buffers and per-patch/cell work
    //    vectors once per update() so solve() performs ZERO heap allocations.
    unsigned int const n_sys_cells = system.cells.size();
    unsigned int const n_patches   = system.patches.size();

    cell_all_patch_count.assign(n_sys_cells, 0);
    patch_q_bufs.resize(n_patches);
    patch_b_hat_flat.resize(n_patches);

    unsigned int max_patch_size = 0;
    for(unsigned int p = 0; p < n_patches; ++p)
    {
      auto const & patch = system.patches[p];
      max_patch_size     = std::max(max_patch_size, patch.n_u);
      patch_q_bufs[p].reinit(patch.r_eff);
      patch_b_hat_flat[p].resize(patch.cells.size());

      for(unsigned int lc = 0; lc < patch.cells.size(); ++lc)
      {
        auto const & pc = patch.cells[lc];
        ++cell_all_patch_count[pc.cell_index];

        unsigned int const n_u_cell = system.cells[pc.cell_index].n_u();
        unsigned int const m        = pc.row_indices.size();
        auto &             flat     = patch_b_hat_flat[p][lc];
        flat.resize(m * n_u_cell);
        for(unsigned int i = 0; i < m; ++i)
          for(unsigned int j = 0; j < n_u_cell; ++j)
            flat[i * n_u_cell + j] = pc.B_hat(i, j);
      }
    }

    cell_active_count.resize(n_sys_cells);
    cell_z.resize(n_sys_cells);
    cell_t.resize(n_sys_cells);
    for(unsigned int c = 0; c < n_sys_cells; ++c)
    {
      cell_z[c].reinit(system.cells[c].n_u());
      cell_t[c].reinit(system.cells[c].n_u());
    }
    z_c_buf.reinit(max_n_u);
    b_patch_buf.resize(max_patch_size);

    system.time_total_update += total_timer.wall_time();
  }

  unsigned int
  solve(VectorType & dst, VectorType const & src) const final
  {
    return solve_patches<true>(dst, src, [](unsigned int const) { return true; });
  }

  unsigned int
  solve_color(VectorType &                      dst,
              VectorType const &                src,
              std::vector<unsigned int> const & colors,
              unsigned int const                color) const final
  {
    return solve_patches<false>(dst, src, [&](unsigned int const p) { return colors[p] == color; });
  }

  bool
  is_iterative() const final
  {
    return inner_iterations > 0;
  }

  WoodburyPatchSystem<dim> const &
  get_system() const
  {
    return system;
  }

  void
  print_timings(dealii::ConditionalOStream const & pcout, MPI_Comm const & comm) const final
  {
    double const t_comp       = dealii::Utilities::MPI::max(system.time_compression, comm);
    double const t_cell_asm   = dealii::Utilities::MPI::max(system.time_cell_assembly, comm);
    double const t_comm       = dealii::Utilities::MPI::max(system.time_communication, comm);
    double const t_cell_fact  = dealii::Utilities::MPI::max(system.time_cell_factorization, comm);
    double const t_patch_fact = dealii::Utilities::MPI::max(system.time_patch_factorization, comm);
    double const t_upd_total  = dealii::Utilities::MPI::max(system.time_total_update, comm);
    double const t_slv_loc    = dealii::Utilities::MPI::max(system.time_solve_local, comm);
    double const t_slv_comm   = dealii::Utilities::MPI::max(system.time_solve_communication, comm);

    unsigned long long local_n_p    = system.patches.size();
    unsigned long long local_r_sum  = 0;
    unsigned long long local_ru_sum = 0;
    unsigned int       local_r_max  = 0;
    unsigned int       local_ru_max = 0;
    for(auto const & patch : system.patches)
    {
      local_r_sum += patch.r_eff;
      local_ru_sum += patch.r_uncompressed;
      local_r_max  = std::max(local_r_max, patch.r_eff);
      local_ru_max = std::max(local_ru_max, patch.r_uncompressed);
    }
    unsigned long long const tot_n_p    = dealii::Utilities::MPI::sum(local_n_p, comm);
    unsigned long long const tot_r_sum  = dealii::Utilities::MPI::sum(local_r_sum, comm);
    unsigned long long const tot_ru_sum = dealii::Utilities::MPI::sum(local_ru_sum, comm);
    unsigned int const       max_r      = dealii::Utilities::MPI::max(local_r_max, comm);
    unsigned int const       max_ru     = dealii::Utilities::MPI::max(local_ru_max, comm);
    double const             mean_r     = (tot_n_p > 0) ? double(tot_r_sum) / double(tot_n_p) : 0.0;
    double const             mean_ru = (tot_n_p > 0) ? double(tot_ru_sum) / double(tot_n_p) : 0.0;

    pcout << "  Woodbury timings (setups=" << system.n_setups << ", updates=" << system.n_updates
          << ", r_eff=" << mean_r << "/" << max_r << ", r_uncomp=" << mean_ru << "/" << max_ru
          << "): compression=" << t_comp << " s, cell_assembly=" << t_cell_asm
          << " s, setup_comm=" << t_comm << " s, cell_factor=" << t_cell_fact
          << " s, patch_factor=" << t_patch_fact << " s, total_update=" << t_upd_total
          << " s, solve_local=" << t_slv_loc << " s, solve_comm=" << t_slv_comm << " s"
          << std::endl;

    unsigned int const n_procs =
      std::max<unsigned int>(1, dealii::Utilities::MPI::n_mpi_processes(comm));
    auto const print_minmax = [&](double const val) {
      double const vmin = dealii::Utilities::MPI::min(val, comm);
      double const vavg = dealii::Utilities::MPI::sum(val, comm) / double(n_procs);
      double const vmax = dealii::Utilities::MPI::max(val, comm);
      return std::make_tuple(vmin, vavg, vmax);
    };

    auto const [p_min, p_avg, p_max]   = print_minmax(double(local_n_p));
    auto const [sl_min, sl_avg, sl_mx] = print_minmax(system.time_solve_local);
    auto const [sc_min, sc_avg, sc_mx] = print_minmax(system.time_solve_communication);
    auto const [pf_min, pf_avg, pf_mx] = print_minmax(system.time_patch_factorization);

    // Exact active solver working-set bytes on this rank (for L3/RAM analysis).
    std::size_t bytes_b_hat = 0;
    for(auto const & pv : patch_b_hat_flat)
      for(auto const & f : pv)
        bytes_b_hat += f.size() * sizeof(double);
    std::size_t bytes_schur = 0;
    for(auto const & s : S_lu)
      bytes_schur += s.lu.size() * sizeof(double) + s.piv.size() * sizeof(unsigned int);
    std::size_t bytes_cell_lu = 0;
    for(auto const & c : cell_A_lu)
      bytes_cell_lu += c.lu.size() * sizeof(double) + c.piv.size() * sizeof(unsigned int);
    for(auto const & pv : unshared_cell_A_lu)
      for(auto const & c : pv)
        bytes_cell_lu += c.lu.size() * sizeof(double) + c.piv.size() * sizeof(unsigned int);
    std::size_t bytes_cache = 0;
    for(auto const & u : system.owned_trace_bases)
      bytes_cache += u.m() * u.n() * sizeof(double);
    for(auto const & mt : system.metric_targets)
      for(auto const & ct : mt.cell_targets)
        bytes_cache += ct.R_unweighted.m() * ct.R_unweighted.n() * sizeof(double);

    constexpr double inv_mib = 1.0 / (1024.0 * 1024.0);
    double const     loc_mib =
      double(bytes_b_hat + bytes_schur + bytes_cell_lu + bytes_cache) * inv_mib;
    auto const [ws_min, ws_avg, ws_max] = print_minmax(loc_mib);
    double const tot_mib                = dealii::Utilities::MPI::sum(loc_mib, comm);
    double const tot_bhat_mib = dealii::Utilities::MPI::sum(double(bytes_b_hat) * inv_mib, comm);
    double const tot_slu_mib  = dealii::Utilities::MPI::sum(double(bytes_schur) * inv_mib, comm);
    double const tot_clu_mib  = dealii::Utilities::MPI::sum(double(bytes_cell_lu) * inv_mib, comm);
    double const tot_cch_mib  = dealii::Utilities::MPI::sum(double(bytes_cache) * inv_mib, comm);

    pcout << "  Woodbury load balance (min/avg/max): patches=" << p_min << "/" << p_avg << "/"
          << p_max << ", solve_local=" << sl_min << "/" << sl_avg << "/" << sl_mx
          << " s, solve_comm=" << sc_min << "/" << sc_avg << "/" << sc_mx
          << " s, patch_factor=" << pf_min << "/" << pf_avg << "/" << pf_mx << " s" << std::endl;
    pcout << "  Woodbury working set: total=" << tot_mib << " MiB (per rank min/avg/max=" << ws_min
          << "/" << ws_avg << "/" << ws_max << " MiB; B_hat=" << tot_bhat_mib
          << ", S_lu=" << tot_slu_mib << ", cell_lu=" << tot_clu_mib
          << ", trace_cache=" << tot_cch_mib << " MiB)" << std::endl;
  }

private:
  void
  apply_woodbury(unsigned int const             p,
                 dealii::Vector<double> &       dst,
                 dealii::Vector<double> const & src) const
  {
    auto const &       patch   = system.patches[p];
    unsigned int const n_cells = patch.cells.size();
    unsigned int const r_eff   = patch.r_eff;

    // 1) z_c = A_c^{-1} b_c  and  q = sum_c B_hat_c z_c
    bool const use_schur      = (system.gamma > 0.0 and r_eff > 0);
    auto &     q_vec          = patch_q_bufs[p];
    double * __restrict q_ptr = use_schur ? q_vec.begin() : nullptr;
    if(use_schur)
      std::fill_n(q_ptr, r_eff, 0.0);

    auto const & b_flats      = patch_b_hat_flat[p];
    double * __restrict z_ptr = z_c_buf.begin();
    for(unsigned int lc = 0; lc < n_cells; ++lc)
    {
      auto const &       pc       = patch.cells[lc];
      unsigned int const offset   = pc.offset;
      unsigned int const n_u_cell = system.cells[pc.cell_index].n_u();

      for(unsigned int j = 0; j < n_u_cell; ++j)
        z_ptr[j] = src[offset + j];

      FlatLU const & cell_lu =
        system.share_cell_factors ? cell_A_lu[pc.cell_index] : unshared_cell_A_lu[p][lc];
      cell_lu.solve(z_ptr);

      for(unsigned int j = 0; j < n_u_cell; ++j)
        dst[offset + j] = z_ptr[j];

      unsigned int const m = pc.row_indices.size();
      if(use_schur and m > 0)
      {
        double const * __restrict b_ptr       = b_flats[lc].data();
        unsigned int const * __restrict r_idx = pc.row_indices.data();
        for(unsigned int i = 0; i < m; ++i)
        {
          double sum                    = 0.0;
          double const * __restrict row = b_ptr + i * n_u_cell;
          for(unsigned int j = 0; j < n_u_cell; ++j)
            sum += row[j] * z_ptr[j];
          q_ptr[r_idx[i]] += sum;
        }
      }
    }

    if(not use_schur)
      return;

    // 2) q <- S_P^{-1} q
    S_lu[p].solve(q_ptr);

    // 3) dst_c <- z_c - A_c^{-1} (B_hat_c^T q_c)
    for(unsigned int lc = 0; lc < n_cells; ++lc)
    {
      auto const &       pc = patch.cells[lc];
      unsigned int const m  = pc.row_indices.size();
      if(m == 0)
        continue;

      unsigned int const offset             = pc.offset;
      unsigned int const n_u_cell           = system.cells[pc.cell_index].n_u();
      double const * __restrict b_ptr       = b_flats[lc].data();
      unsigned int const * __restrict r_idx = pc.row_indices.data();
      std::fill_n(z_ptr, n_u_cell, 0.0);
      for(unsigned int i = 0; i < m; ++i)
      {
        double const qi               = q_ptr[r_idx[i]];
        double const * __restrict row = b_ptr + i * n_u_cell;
        for(unsigned int j = 0; j < n_u_cell; ++j)
          z_ptr[j] += qi * row[j];
      }

      FlatLU const & cell_lu =
        system.share_cell_factors ? cell_A_lu[pc.cell_index] : unshared_cell_A_lu[p][lc];
      cell_lu.solve(z_ptr);

      for(unsigned int j = 0; j < n_u_cell; ++j)
        dst[offset + j] -= z_ptr[j];
    }
  }

  /*
   * dst(offset_dst, ...) += matrix * src(offset_src, ...)
   */
  void
  add_block(dealii::Vector<double> &           dst,
            unsigned int const                 offset_dst,
            dealii::FullMatrix<double> const & matrix,
            dealii::Vector<double> const &     src,
            unsigned int const                 offset_src) const
  {
    v_c_buf.reinit(matrix.n(), true);
    y_c_buf.reinit(matrix.m(), true);
    for(unsigned int j = 0; j < matrix.n(); ++j)
      v_c_buf[j] = src[offset_src + j];
    matrix.vmult(y_c_buf, v_c_buf);
    for(unsigned int i = 0; i < matrix.m(); ++i)
      dst[offset_dst + i] += y_c_buf[i];
  }

  void
  apply_patch_K(unsigned int const             p,
                dealii::Vector<double> &       dst,
                dealii::Vector<double> const & src) const
  {
    auto const &       patch   = system.patches[p];
    unsigned int const n_cells = patch.cells.size();
    unsigned int const r_eff   = patch.r_eff;

    // 1) Cell-diagonal A_c v_c and augmented q = B_hat_P v
    bool const use_aug        = (system.gamma > 0.0 and r_eff > 0);
    auto &     q_vec          = patch_q_bufs[p];
    double * __restrict q_ptr = use_aug ? q_vec.begin() : nullptr;
    if(use_aug)
      std::fill_n(q_ptr, r_eff, 0.0);

    auto const & b_flats = patch_b_hat_flat[p];

    for(unsigned int lc = 0; lc < n_cells; ++lc)
    {
      auto const &       pc       = patch.cells[lc];
      unsigned int const offset   = pc.offset;
      unsigned int const n_u_cell = system.cells[pc.cell_index].n_u();

      v_c_buf.reinit(n_u_cell, true);
      y_c_buf.reinit(n_u_cell, true);
      double * __restrict v_ptr = v_c_buf.begin();
      double * __restrict y_ptr = y_c_buf.begin();
      for(unsigned int j = 0; j < n_u_cell; ++j)
        v_ptr[j] = src[offset + j];

      system.cell_A[pc.cell_index].vmult(y_c_buf, v_c_buf);

      for(unsigned int j = 0; j < n_u_cell; ++j)
        dst[offset + j] = y_ptr[j];

      unsigned int const m = pc.row_indices.size();
      if(use_aug and m > 0)
      {
        double const * __restrict b_ptr       = b_flats[lc].data();
        unsigned int const * __restrict r_idx = pc.row_indices.data();
        for(unsigned int i = 0; i < m; ++i)
        {
          double sum                    = 0.0;
          double const * __restrict row = b_ptr + i * n_u_cell;
          for(unsigned int j = 0; j < n_u_cell; ++j)
            sum += row[j] * v_ptr[j];
          q_ptr[r_idx[i]] += sum;
        }
      }
    }

    // 2) Off-diagonal interior faces of patch P
    for(auto const & face : patch.interior_faces)
    {
      auto const & cell_a = patch.cells[face.lc_a];
      auto const & cell_b = patch.cells[face.lc_b];

      auto const & A_ab =
        face.forward ? system.face_A_ab[face.face_index] : system.face_A_ba[face.face_index];
      auto const & A_ba =
        face.forward ? system.face_A_ba[face.face_index] : system.face_A_ab[face.face_index];

      // dst_a += A_ab * src_b, dst_b += A_ba * src_a
      add_block(dst, cell_a.offset, A_ab, src, cell_b.offset);
      add_block(dst, cell_b.offset, A_ba, src, cell_a.offset);
    }

    // 3) Augmented term: dst_c += gamma * B_hat_c^T q_c
    if(use_aug)
    {
      double const gamma = system.gamma;
      for(unsigned int lc = 0; lc < n_cells; ++lc)
      {
        auto const &       pc = patch.cells[lc];
        unsigned int const m  = pc.row_indices.size();
        if(m == 0)
          continue;

        unsigned int const offset             = pc.offset;
        unsigned int const n_u_cell           = system.cells[pc.cell_index].n_u();
        double const * __restrict b_ptr       = b_flats[lc].data();
        unsigned int const * __restrict r_idx = pc.row_indices.data();
        for(unsigned int i = 0; i < m; ++i)
        {
          double const gqi              = gamma * q_ptr[r_idx[i]];
          double const * __restrict row = b_ptr + i * n_u_cell;
          for(unsigned int j = 0; j < n_u_cell; ++j)
            dst[offset + j] += gqi * row[j];
        }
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

  template<bool AllActive, typename IsActive>
  unsigned int
  solve_patches(VectorType & dst, VectorType const & src, IsActive const & is_active) const
  {
    dealii::Timer timer;
    src_extended.copy_locally_owned_data_from(src);
    src_extended.update_ghost_values();
    system.time_solve_communication += timer.wall_time();

    timer.restart();
    dst_extended = 0.0;

    unsigned int max_it = 0;

    if(inner_iterations == 0 and system.share_cell_factors)
    {
      unsigned int const                n_sys_cells = system.cells.size();
      std::vector<unsigned int> const * counts_ptr  = &cell_all_patch_count;
      if constexpr(not AllActive)
      {
        std::fill_n(cell_active_count.data(), n_sys_cells, 0u);
        for(unsigned int p = 0; p < system.patches.size(); ++p)
        {
          if(not is_active(p))
            continue;
          for(auto const & pc : system.patches[p].cells)
            ++cell_active_count[pc.cell_index];
        }
        counts_ptr = &cell_active_count;
      }
      auto const & counts = *counts_ptr;

      for(unsigned int c = 0; c < n_sys_cells; ++c)
      {
        if(counts[c] == 0)
          continue;
        auto const &       dofs     = system.cells[c].dof_local_indices;
        unsigned int const n_u_cell = dofs.size();
        double * __restrict z_ptr   = cell_z[c].begin();
        for(unsigned int j = 0; j < n_u_cell; ++j)
          z_ptr[j] = double(src_extended.local_element(dofs[j]));
        cell_A_lu[c].solve(z_ptr);
        std::fill_n(cell_t[c].begin(), n_u_cell, 0.0);
      }

      if(system.gamma > 0.0)
      {
        for(unsigned int p = 0; p < system.patches.size(); ++p)
        {
          if constexpr(not AllActive)
            if(not is_active(p))
              continue;

          auto const &       patch = system.patches[p];
          unsigned int const r_eff = patch.r_eff;
          if(r_eff == 0)
            continue;

          auto & q_vec              = patch_q_bufs[p];
          double * __restrict q_ptr = q_vec.begin();
          std::fill_n(q_ptr, r_eff, 0.0);

          auto const &       b_flats = patch_b_hat_flat[p];
          unsigned int const n_pc    = patch.cells.size();
          for(unsigned int lc = 0; lc < n_pc; ++lc)
          {
            auto const &       pc = patch.cells[lc];
            unsigned int const m  = pc.row_indices.size();
            if(m == 0)
              continue;
            double const * __restrict z_ptr       = cell_z[pc.cell_index].begin();
            double const * __restrict b_ptr       = b_flats[lc].data();
            unsigned int const * __restrict r_idx = pc.row_indices.data();
            unsigned int const n_u_cell           = system.cells[pc.cell_index].n_u();
            for(unsigned int i = 0; i < m; ++i)
            {
              double sum                    = 0.0;
              double const * __restrict row = b_ptr + i * n_u_cell;
              for(unsigned int j = 0; j < n_u_cell; ++j)
                sum += row[j] * z_ptr[j];
              q_ptr[r_idx[i]] += sum;
            }
          }

          S_lu[p].solve(q_ptr);

          for(unsigned int lc = 0; lc < n_pc; ++lc)
          {
            auto const &       pc = patch.cells[lc];
            unsigned int const m  = pc.row_indices.size();
            if(m == 0)
              continue;
            double * __restrict t_ptr             = cell_t[pc.cell_index].begin();
            double const * __restrict b_ptr       = b_flats[lc].data();
            unsigned int const * __restrict r_idx = pc.row_indices.data();
            unsigned int const n_u_cell           = system.cells[pc.cell_index].n_u();
            for(unsigned int i = 0; i < m; ++i)
            {
              double const qi               = q_ptr[r_idx[i]];
              double const * __restrict row = b_ptr + i * n_u_cell;
              for(unsigned int j = 0; j < n_u_cell; ++j)
                t_ptr[j] += qi * row[j];
            }
          }
        }
      }

      for(unsigned int c = 0; c < n_sys_cells; ++c)
      {
        unsigned int const mult = counts[c];
        if(mult == 0)
          continue;
        auto const &       dofs         = system.cells[c].dof_local_indices;
        unsigned int const n_u_cell     = dofs.size();
        double const * __restrict z_ptr = cell_z[c].begin();
        if(system.gamma > 0.0)
        {
          double * __restrict t_ptr = cell_t[c].begin();
          cell_A_lu[c].solve(t_ptr);
          for(unsigned int j = 0; j < n_u_cell; ++j)
            dst_extended.local_element(dofs[j]) += Number(double(mult) * z_ptr[j] - t_ptr[j]);
        }
        else
        {
          for(unsigned int j = 0; j < n_u_cell; ++j)
            dst_extended.local_element(dofs[j]) += Number(double(mult) * z_ptr[j]);
        }
      }
    }
    else if(inner_iterations == 0)
    {
      // Unshared cell-factor ablation path: applies Woodbury independently
      // per patch using per-patch cell LU factors, accumulating into double
      // before casting to Number so float V-cycles match the shared path to
      // double roundoff.
      dealii::Vector<double> b_patch;
      dealii::Vector<double> x_patch;
      std::vector<double>    dst_accum(dst_extended.locally_owned_size() +
                                      dst_extended.get_partitioner()->n_ghost_indices(),
                                    0.0);

      for(unsigned int p = 0; p < system.patches.size(); ++p)
      {
        if constexpr(not AllActive)
          if(not is_active(p))
            continue;

        auto const &       patch = system.patches[p];
        unsigned int const n_P   = patch.n_u;
        b_patch.reinit(n_P);
        x_patch.reinit(n_P);

        for(unsigned int lc = 0; lc < patch.cells.size(); ++lc)
        {
          auto const &       dofs   = system.cells[patch.cells[lc].cell_index].dof_local_indices;
          unsigned int const offset = patch.cells[lc].offset;
          for(unsigned int j = 0; j < dofs.size(); ++j)
            b_patch[offset + j] = double(src_extended.local_element(dofs[j]));
        }

        apply_woodbury(p, x_patch, b_patch);

        for(unsigned int lc = 0; lc < patch.cells.size(); ++lc)
        {
          auto const &       dofs   = system.cells[patch.cells[lc].cell_index].dof_local_indices;
          unsigned int const offset = patch.cells[lc].offset;
          for(unsigned int j = 0; j < dofs.size(); ++j)
            dst_accum[dofs[j]] += x_patch[offset + j];
        }
      }

      for(unsigned int i = 0; i < dst_accum.size(); ++i)
        if(dst_accum[i] != 0.0)
          dst_extended.local_element(i) = Number(dst_accum[i]);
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
        unsigned int const n_P   = patch.n_u;
        b_patch.reinit(n_P);
        x_patch.reinit(n_P);

        for(unsigned int lc = 0; lc < patch.cells.size(); ++lc)
        {
          auto const &       dofs   = system.cells[patch.cells[lc].cell_index].dof_local_indices;
          unsigned int const offset = patch.cells[lc].offset;
          for(unsigned int j = 0; j < dofs.size(); ++j)
            b_patch[offset + j] = double(src_extended.local_element(dofs[j]));
        }

        max_it = std::max(max_it, solve_patch_gmres(p, x_patch, b_patch));

        for(unsigned int lc = 0; lc < patch.cells.size(); ++lc)
        {
          auto const &       dofs   = system.cells[patch.cells[lc].cell_index].dof_local_indices;
          unsigned int const offset = patch.cells[lc].offset;
          for(unsigned int j = 0; j < dofs.size(); ++j)
            dst_extended.local_element(dofs[j]) += Number(x_patch[offset + j]);
        }
      }
    }

    system.time_solve_local += timer.wall_time();

    timer.restart();
    dst_extended.compress(dealii::VectorOperation::add);
    src_extended.zero_out_ghost_values();
    dst.copy_locally_owned_data_from(dst_extended);
    system.time_solve_communication += timer.wall_time();

    if(inner_iterations > 0)
      max_it = dealii::Utilities::MPI::max(max_it, system.partitioner->get_mpi_communicator());

    return max_it;
  }

  Operator const &                 op;
  PatchLayout<dim, Number> const & layout;
  unsigned int const               inner_iterations;
  double const                     rel_tol;

  WoodburyPatchSystem<dim> system;

  std::vector<FlatLU>                           cell_A_lu;
  std::vector<std::vector<FlatLU>>              unshared_cell_A_lu;
  std::vector<FlatLU>                           S_lu;
  std::vector<unsigned int>                     cell_all_patch_count;
  std::vector<std::vector<std::vector<double>>> patch_b_hat_flat;

  mutable VectorType                          src_extended;
  mutable VectorType                          dst_extended;
  mutable std::vector<unsigned int>           cell_active_count;
  mutable std::vector<dealii::Vector<double>> patch_q_bufs;
  mutable std::vector<dealii::Vector<double>> cell_z;
  mutable std::vector<dealii::Vector<double>> cell_t;
  mutable dealii::Vector<double>              z_c_buf;
  mutable dealii::Vector<double>              v_c_buf;
  mutable dealii::Vector<double>              y_c_buf;
  mutable std::vector<double>                 b_patch_buf;
};

} // namespace Schwarz
} // namespace ExaDG

#endif /* EXADG_SOLVERS_AND_PRECONDITIONERS_PRECONDITIONERS_SCHWARZ_PATCH_WOODBURY_H_ */
