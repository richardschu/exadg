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

#ifndef EXADG_SOLVERS_AND_PRECONDITIONERS_PRECONDITIONERS_SCHWARZ_PATCH_HDIV_CONDENSED_H_
#define EXADG_SOLVERS_AND_PRECONDITIONERS_PRECONDITIONERS_SCHWARZ_PATCH_HDIV_CONDENSED_H_

// C/C++
#include <algorithm>
#include <cmath>
#include <map>
#include <tuple>
#include <utility>
#include <vector>

// deal.II
#include <deal.II/base/conditional_ostream.h>
#include <deal.II/base/mpi.h>
#include <deal.II/base/timer.h>
#include <deal.II/lac/full_matrix.h>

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
 * Matrix-free cell-bubble static-condensation vertex-patch solver for
 * H(div)-conforming velocity spaces (Raviart-Thomas on hypercubes and
 * Brezzi-Douglas-Marini on simplices).
 *
 * Decomposes each compact-support vertex-star space V_h^P into the
 * volume-harmonic extension E_P(F_int(P)) of the interior star-face normal
 * skeleton F_int(P) and the cell-local H_0(div; c) interior bubble spaces I_c:
 *
 *   K_tilde_P^{-1} = E_P (E_tilde_P^T K_P E_P)^{-1} E_tilde_P^T
 *                  + omega_I sum_{c in P} R_{I_c}^T M_{c,II}^{-1} R_{I_c}.
 *
 * Because E_c = [I; -W_c] with W_c = (M_{c,II}^vol)^{-1} M_{c,IF}^vol
 * reproduces rigid-body and piecewise-constant curl modes while preserving the
 * pointwise divergence-free kernel, and S_hat_P = E_tilde_P^T K_P E_P is the
 * exact Galerkin restriction of the full patch operator K_P (including cross-
 * cell SIPG face couplings) onto E_P(F_int(P)), the preconditioner is strictly
 * coercive on both curved hexahedra and curved tetrahedra without global sparse
 * matrix assembly.
 */
template<typename Operator, typename FactorNumber = double>
class PatchSolverHDivCondensed : public PatchSolverBase<Operator>
{
public:
  typedef typename PatchSolverBase<Operator>::Number     Number;
  typedef typename PatchSolverBase<Operator>::VectorType VectorType;

  static unsigned int const dim = Operator::dimension;
  using CellBinId               = typename dealii::CellId::binary_type;
  using FaceKey                 = std::pair<CellBinId, CellBinId>;

  PatchSolverHDivCondensed(Operator const &                 op_in,
                           PatchLayout<dim, Number> const & layout_in,
                           VertexPatchData const &          data_in)
    : op(op_in), layout(layout_in), share_cell_factors(data_in.woodbury_share_cell_factors)
  {
    setup();
  }

  void
  update() final
  {
    ++n_updates;
    dealii::Timer total_timer;

    dealii::MatrixFree<dim, Number> const & matrix_free = layout.get_matrix_free();
    unsigned int const                      dof_index   = layout.get_dof_index();
    MPI_Comm const mpi_comm = matrix_free.get_dof_handler(dof_index).get_mpi_communicator();

    // 1) Matrix-free assembly of volume-harmonic skeleton blocks and cell
    //    interior bubble blocks on locally owned cells and inner faces.
    dealii::Timer                  timer;
    HDivCondensedOperatorData<dim> op_data;
    op.compute_hdiv_condensed_data(op_data);

    constexpr unsigned int n_lanes   = dealii::VectorizedArray<Number>::size();
    unsigned int const     n_batches = matrix_free.n_cell_batches();

    std::map<CellBinId, unsigned int> owned_bin_to_slot;
    for(unsigned int batch = 0; batch < n_batches; ++batch)
    {
      unsigned int const n_filled = matrix_free.n_active_entries_per_cell_batch(batch);
      for(unsigned int v = 0; v < n_filled; ++v)
      {
        auto const cell_it = matrix_free.get_cell_iterator(batch, v, dof_index);
        owned_bin_to_slot[cell_it->id().template to_binary<dim>()] = batch * n_lanes + v;
      }
    }

    std::map<FaceKey, unsigned int> local_face_map;
    for(unsigned int k = 0; k < op_data.face_blocks.size(); ++k)
    {
      auto const & fb                          = op_data.face_blocks[k];
      local_face_map[{fb.cell_lo, fb.cell_hi}] = k;
    }
    time_cell_assembly += timer.wall_time();

    // 2) Exchange 1-cell MPI halo blocks and rank-boundary interior face
    //    skeleton blocks touched by locally owned patches.
    timer.restart();
    unsigned int const n_FF      = n_F * n_F;
    unsigned int const n_II      = n_I * n_I;
    unsigned int const n_IF      = n_I * n_F;
    unsigned int const cell_pack = n_FF + n_II + 2 * n_IF;

    std::map<unsigned int, std::vector<double>> cell_send_buf;
    for(auto const & [dest_rank, bin_ids] : cell_send_list)
    {
      auto & buf = cell_send_buf[dest_rank];
      buf.resize(bin_ids.size() * cell_pack);
      for(unsigned int k = 0; k < bin_ids.size(); ++k)
      {
        unsigned int const slot   = owned_bin_to_slot.at(bin_ids[k]);
        double *           cursor = buf.data() + k * cell_pack;
        auto const &       Sd     = op_data.cell_S_diag[slot];
        auto const &       Mii    = op_data.cell_M_II[slot];
        auto const &       Wc     = op_data.cell_W[slot];
        auto const &       Vc     = op_data.cell_V[slot];
        for(unsigned int a = 0; a < n_F; ++a)
          for(unsigned int b = 0; b < n_F; ++b)
            cursor[a * n_F + b] = Sd(a, b);
        cursor += n_FF;
        for(unsigned int i = 0; i < n_I; ++i)
          for(unsigned int j = 0; j < n_I; ++j)
            cursor[i * n_I + j] = Mii(i, j);
        cursor += n_II;
        for(unsigned int i = 0; i < n_I; ++i)
          for(unsigned int b = 0; b < n_F; ++b)
            cursor[i * n_F + b] = Wc(i, b);
        cursor += n_IF;
        for(unsigned int i = 0; i < n_I; ++i)
          for(unsigned int b = 0; b < n_F; ++b)
            cursor[i * n_F + b] = Vc(i, b);
      }
    }

    auto const cell_recv_buf = dealii::Utilities::MPI::some_to_some(mpi_comm, cell_send_buf);
    cell_send_buf.clear();

    using FaceReply = std::pair<unsigned int, std::vector<double>>;
    std::map<unsigned int, std::vector<FaceReply>> face_reply_send;
    for(auto const & [dest_rank, queries] : face_query_list)
    {
      for(auto const & q : queries)
      {
        auto const it = local_face_map.find({q.bin_lo, q.bin_hi});
        if(it == local_face_map.end())
          continue;

        auto const &        fb = op_data.face_blocks[it->second];
        std::vector<double> flat(2 * n_FF);
        for(unsigned int a = 0; a < n_F; ++a)
          for(unsigned int b = 0; b < n_F; ++b)
          {
            flat[a * n_F + b]        = fb.S_lo_hi(a, b);
            flat[n_FF + a * n_F + b] = fb.S_hi_lo(a, b);
          }
        face_reply_send[dest_rank].emplace_back(q.requester_face_index, std::move(flat));
      }
    }

    auto const face_reply_recv = dealii::Utilities::MPI::some_to_some(mpi_comm, face_reply_send);
    face_reply_send.clear();
    time_communication += timer.wall_time();

    // 3) Factor cell-interior bubble blocks M_{c,II} and pack W_c (and V_c
    //    only when non-symmetric) in FactorNumber.
    timer.restart();
    unsigned int const n_sys_cells = cells.size();
    cell_II_lu.resize(share_cell_factors ? n_sys_cells : 0);
    cell_W.resize(share_cell_factors ? n_sys_cells : 0);
    cell_V.resize(share_cell_factors ? n_sys_cells : 0);

    std::vector<dealii::FullMatrix<double>> sys_S_diag(n_sys_cells);
    std::vector<dealii::FullMatrix<double>> sys_M_II(share_cell_factors ? 0 : n_sys_cells);
    std::vector<dealii::FullMatrix<double>> sys_W(share_cell_factors ? 0 : n_sys_cells);
    std::vector<dealii::FullMatrix<double>> sys_V(share_cell_factors ? 0 : n_sys_cells);
    CondensedFlatLU<double>                 lu_II_dbl;

    auto pack_cell_factors = [&](dealii::FullMatrix<double> const & Mii,
                                 dealii::FullMatrix<double> const & Wc,
                                 dealii::FullMatrix<double> const & Vc,
                                 CondensedFlatLU<FactorNumber> &    out_lu,
                                 std::vector<FactorNumber> &        out_W,
                                 std::vector<FactorNumber> &        out_V) {
      out_W.clear();
      out_V.clear();
      if(n_I == 0)
      {
        out_lu.n = 0;
        out_lu.lu.clear();
        out_lu.piv.clear();
        return;
      }

      lu_II_dbl.factor(Mii, false);
      out_lu.copy_from(lu_II_dbl);

      out_W.resize(n_IF);
      double max_w    = 0.0;
      double max_diff = 0.0;
      for(unsigned int b = 0; b < n_F; ++b)
        for(unsigned int i = 0; i < n_I; ++i)
        {
          double const w     = Wc(i, b);
          double const v     = Vc(i, b);
          out_W[b * n_I + i] = static_cast<FactorNumber>(w);
          max_w              = std::max(max_w, std::abs(w));
          max_diff           = std::max(max_diff, std::abs(w - v));
        }

      if(max_diff > 1.e-12 * std::max(1.0, max_w))
      {
        out_V.resize(n_IF);
        for(unsigned int b = 0; b < n_F; ++b)
          for(unsigned int i = 0; i < n_I; ++i)
            out_V[b * n_I + i] = static_cast<FactorNumber>(Vc(i, b));
      }
    };

    for(auto const & [bin_id, sys_c] : local_cell_targets)
    {
      unsigned int const slot = owned_bin_to_slot.at(bin_id);
      sys_S_diag[sys_c]       = std::move(op_data.cell_S_diag[slot]);
      if(share_cell_factors)
      {
        pack_cell_factors(op_data.cell_M_II[slot],
                          op_data.cell_W[slot],
                          op_data.cell_V[slot],
                          cell_II_lu[sys_c],
                          cell_W[sys_c],
                          cell_V[sys_c]);
        op_data.cell_M_II[slot].reinit(0, 0);
        op_data.cell_W[slot].reinit(0, 0);
        op_data.cell_V[slot].reinit(0, 0);
      }
      else
      {
        sys_M_II[sys_c] = std::move(op_data.cell_M_II[slot]);
        sys_W[sys_c]    = std::move(op_data.cell_W[slot]);
        sys_V[sys_c]    = std::move(op_data.cell_V[slot]);
      }
    }

    dealii::FullMatrix<double> h_Mii(n_I, n_I), h_W(n_I, n_F), h_V(n_I, n_F);
    for(auto const & [src_rank, buf] : cell_recv_buf)
    {
      auto const & targets = cell_recv_indices.at(src_rank);
      AssertDimension(buf.size(), targets.size() * cell_pack);
      for(unsigned int k = 0; k < targets.size(); ++k)
      {
        unsigned int const sys_c  = targets[k];
        double const *     cursor = buf.data() + k * cell_pack;
        sys_S_diag[sys_c].reinit(n_F, n_F);
        for(unsigned int a = 0; a < n_F; ++a)
          for(unsigned int b = 0; b < n_F; ++b)
            sys_S_diag[sys_c](a, b) = cursor[a * n_F + b];
        cursor += n_FF;
        for(unsigned int i = 0; i < n_I; ++i)
          for(unsigned int j = 0; j < n_I; ++j)
            h_Mii(i, j) = cursor[i * n_I + j];
        cursor += n_II;
        for(unsigned int i = 0; i < n_I; ++i)
          for(unsigned int b = 0; b < n_F; ++b)
            h_W(i, b) = cursor[i * n_F + b];
        cursor += n_IF;
        for(unsigned int i = 0; i < n_I; ++i)
          for(unsigned int b = 0; b < n_F; ++b)
            h_V(i, b) = cursor[i * n_F + b];

        if(share_cell_factors)
        {
          pack_cell_factors(h_Mii, h_W, h_V, cell_II_lu[sys_c], cell_W[sys_c], cell_V[sys_c]);
        }
        else
        {
          sys_M_II[sys_c] = h_Mii;
          sys_W[sys_c]    = h_W;
          sys_V[sys_c]    = h_V;
        }
      }
    }

    if(not share_cell_factors)
    {
      unshared_II_lu.resize(patches.size());
      unshared_W.resize(patches.size());
      unshared_V.resize(patches.size());
      for(unsigned int p = 0; p < patches.size(); ++p)
      {
        auto const & p_cells = patches[p].cells;
        unshared_II_lu[p].resize(p_cells.size());
        unshared_W[p].resize(p_cells.size());
        unshared_V[p].resize(p_cells.size());
        for(unsigned int lc = 0; lc < p_cells.size(); ++lc)
        {
          unsigned int const sys_c = p_cells[lc].cell_index;
          pack_cell_factors(sys_M_II[sys_c],
                            sys_W[sys_c],
                            sys_V[sys_c],
                            unshared_II_lu[p][lc],
                            unshared_W[p][lc],
                            unshared_V[p][lc]);
        }
      }
    }
    else
    {
      unshared_II_lu.clear();
      unshared_W.clear();
      unshared_V.clear();
    }
    time_cell_factorization += timer.wall_time();

    // 4) Collect interior star-face blocks and factor exact Galerkin skeleton
    //    matrices S_hat_P = E_tilde_P^T K_P E_P.
    timer.restart();
    unsigned int const n_sys_faces = sys_faces.size();
    std::vector<std::pair<dealii::FullMatrix<double>, dealii::FullMatrix<double>>> sys_face_S(
      n_sys_faces);
    std::vector<bool> face_ready(n_sys_faces, false);

    for(unsigned int f = 0; f < n_sys_faces; ++f)
    {
      auto const it = local_face_map.find(sys_faces[f]);
      if(it != local_face_map.end())
      {
        auto & fb            = op_data.face_blocks[it->second];
        sys_face_S[f].first  = std::move(fb.S_lo_hi);
        sys_face_S[f].second = std::move(fb.S_hi_lo);
        face_ready[f]        = true;
      }
    }

    for(auto const & [src_rank, replies] : face_reply_recv)
    {
      (void)src_rank;
      for(auto const & [f_idx, flat] : replies)
      {
        AssertIndexRange(f_idx, n_sys_faces);
        if(face_ready[f_idx])
          continue;
        AssertDimension(flat.size(), 2 * n_FF);
        sys_face_S[f_idx].first.reinit(n_F, n_F);
        sys_face_S[f_idx].second.reinit(n_F, n_F);
        for(unsigned int a = 0; a < n_F; ++a)
          for(unsigned int b = 0; b < n_F; ++b)
          {
            sys_face_S[f_idx].first(a, b)  = flat[a * n_F + b];
            sys_face_S[f_idx].second(a, b) = flat[n_FF + a * n_F + b];
          }
        face_ready[f_idx] = true;
      }
    }

    bool const has_face_integrals = op_data.has_face_integrals;
    op_data                       = HDivCondensedOperatorData<dim>();

    patch_S_lu.resize(patches.size());
    dealii::FullMatrix<double> S_P;
    for(unsigned int p = 0; p < patches.size(); ++p)
    {
      unsigned int const n_F_p = patches[p].face_local_indices.size();
      if(n_F_p == 0)
      {
        patch_S_lu[p].n = 0;
        patch_S_lu[p].lu.clear();
        patch_S_lu[p].piv.clear();
        continue;
      }

      S_P.reinit(n_F_p, n_F_p);
      for(auto const & pcm : patches[p].cells)
      {
        auto const & S_c = sys_S_diag[pcm.cell_index];
        auto const & map = pcm.active_face_dofs;
        for(unsigned int a = 0; a < map.size(); ++a)
        {
          unsigned int const cf_a = map[a].cf;
          unsigned int const pf_a = map[a].pf;
          double const       w_a  = map[a].weight;
          for(unsigned int b = 0; b < map.size(); ++b)
            S_P(pf_a, map[b].pf) += w_a * S_c(cf_a, map[b].cf) * map[b].weight;
        }
      }

      for(auto const & pif : patches[p].interior_faces)
      {
        if(not(has_face_integrals))
          break;
        Assert(face_ready[pif.face_index],
               dealii::ExcMessage("Missing interior face block in PatchSolverHDivCondensed."));
        auto const & S_lo_hi = sys_face_S[pif.face_index].first;
        auto const & S_hi_lo = sys_face_S[pif.face_index].second;
        auto const & map_lo  = patches[p].cells[pif.lc_lo].active_face_dofs;
        auto const & map_hi  = patches[p].cells[pif.lc_hi].active_face_dofs;

        for(unsigned int a = 0; a < map_lo.size(); ++a)
        {
          unsigned int const cf_lo = map_lo[a].cf;
          unsigned int const pf_lo = map_lo[a].pf;
          double const       w_lo  = map_lo[a].weight;
          for(unsigned int b = 0; b < map_hi.size(); ++b)
          {
            unsigned int const cf_hi = map_hi[b].cf;
            unsigned int const pf_hi = map_hi[b].pf;
            double const       w_hi  = map_hi[b].weight;
            S_P(pf_lo, pf_hi) += w_lo * S_lo_hi(cf_lo, cf_hi) * w_hi;
            S_P(pf_hi, pf_lo) += w_hi * S_hi_lo(cf_hi, cf_lo) * w_lo;
          }
        }
      }

      patch_S_lu[p].factor(S_P, false);
    }

    time_patch_factorization += timer.wall_time();
    time_total_update += total_timer.wall_time();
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
    double const t_asm      = dealii::Utilities::MPI::max(time_cell_assembly, comm);
    double const t_comm     = dealii::Utilities::MPI::max(time_communication, comm);
    double const t_cfact    = dealii::Utilities::MPI::max(time_cell_factorization, comm);
    double const t_pfact    = dealii::Utilities::MPI::max(time_patch_factorization, comm);
    double const t_upd      = dealii::Utilities::MPI::max(time_total_update, comm);
    double const t_slv_loc  = dealii::Utilities::MPI::max(time_solve_local, comm);
    double const t_slv_comm = dealii::Utilities::MPI::max(time_solve_communication, comm);

    double local_bytes = 0.0;
    if(share_cell_factors)
    {
      for(unsigned int c = 0; c < cell_II_lu.size(); ++c)
      {
        local_bytes += static_cast<double>(cell_II_lu[c].lu.size()) * sizeof(FactorNumber);
        local_bytes += static_cast<double>(cell_W[c].size()) * sizeof(FactorNumber);
        local_bytes += static_cast<double>(cell_V[c].size()) * sizeof(FactorNumber);
      }
    }
    else
    {
      for(unsigned int p = 0; p < unshared_II_lu.size(); ++p)
        for(unsigned int lc = 0; lc < unshared_II_lu[p].size(); ++lc)
        {
          local_bytes +=
            static_cast<double>(unshared_II_lu[p][lc].lu.size()) * sizeof(FactorNumber);
          local_bytes += static_cast<double>(unshared_W[p][lc].size()) * sizeof(FactorNumber);
          local_bytes += static_cast<double>(unshared_V[p][lc].size()) * sizeof(FactorNumber);
        }
    }
    for(auto const & slu : patch_S_lu)
      local_bytes += static_cast<double>(slu.lu.size()) * sizeof(FactorNumber);

    double const sum_mib = dealii::Utilities::MPI::sum(local_bytes, comm) / (1024.0 * 1024.0);
    double const max_mib = dealii::Utilities::MPI::max(local_bytes, comm) / (1024.0 * 1024.0);

    pcout << "  HDivCondensed timings (updates=" << n_updates << "): cell_asm=" << t_asm
          << " s, comm=" << t_comm << " s, cell_condense=" << t_cfact
          << " s, patch_factor=" << t_pfact << " s, total_upd=" << t_upd
          << " s, solve_local=" << t_slv_loc << " s, solve_comm=" << t_slv_comm
          << " s | working_set_sum=" << sum_mib << " MiB (max/rank=" << max_mib << " MiB)"
          << std::endl;
  }

private:
  struct CellDesc
  {
    int                       tria_level = -1;
    int                       tria_index = -1;
    unsigned int              owner      = dealii::numbers::invalid_unsigned_int;
    CellBinId                 bin_id{};
    std::vector<unsigned int> interior_local_indices;
  };

  struct ActiveFaceDoF
  {
    unsigned int cf     = 0;
    unsigned int pf     = 0;
    double       weight = 1.0;
  };

  struct PatchCellMap
  {
    unsigned int cell_index = 0;
    // Entries (cell face-DoF index in [0, n_F), patch face-DoF index, weight).
    std::vector<ActiveFaceDoF> active_face_dofs;
  };

  struct PatchInteriorFace
  {
    unsigned int lc_lo      = 0;
    unsigned int lc_hi      = 0;
    unsigned int face_index = 0;
  };

  struct PatchDesc
  {
    std::vector<unsigned int>      face_local_indices;
    std::vector<PatchCellMap>      cells;
    std::vector<PatchInteriorFace> interior_faces;
  };

  struct FaceQuery
  {
    unsigned int requester_face_index = 0;
    CellBinId    bin_lo{};
    CellBinId    bin_hi{};
  };

  void
  setup()
  {
    dealii::MatrixFree<dim, Number> const & matrix_free = layout.get_matrix_free();
    unsigned int const                      dof_index   = layout.get_dof_index();
    dealii::DoFHandler<dim> const &         dof_handler = matrix_free.get_dof_handler(dof_index);
    auto const &                            fe          = dof_handler.get_fe();
    auto const &                            tria        = dof_handler.get_triangulation();
    auto const &       constraints = matrix_free.get_affine_constraints(dof_index);
    MPI_Comm const     mpi_comm    = dof_handler.get_mpi_communicator();
    unsigned int const this_rank   = dealii::Utilities::MPI::this_mpi_process(mpi_comm);

    AssertThrow(fe.conforming_space == dealii::FiniteElementData<dim>::Hdiv,
                dealii::ExcMessage("PatchSolverHDivCondensed requires an H(div) element."));
    AssertThrow(fe.n_dofs_per_vertex() == 0 and (dim < 3 or fe.n_dofs_per_line() == 0),
                dealii::ExcMessage("Unexpected vertex/edge DoFs in H(div) element."));

    unsigned int const n_dofs          = fe.n_dofs_per_cell();
    unsigned int const n_dofs_per_face = fe.n_dofs_per_face();
    n_F                                = fe.reference_cell().n_faces() * n_dofs_per_face;
    AssertThrow(n_F <= n_dofs, dealii::ExcInternalError());
    n_I = n_dofs - n_F;

    std::vector<std::vector<PatchCell>> const patch_cells =
      layout.compute_hdiv_augmented_patch_cells();
    unsigned int const n_owned_patches = patch_cells.size();

    // 1) Deduplicate all cells touched by locally owned patches.
    std::map<std::pair<int, int>, unsigned int> cell_to_idx;
    std::vector<std::vector<unsigned int>>      patch_cell_indices(n_owned_patches);
    for(unsigned int p = 0; p < n_owned_patches; ++p)
    {
      patch_cell_indices[p].reserve(patch_cells[p].size());
      for(PatchCell const & pc : patch_cells[p])
      {
        std::pair<int, int> const key(pc.tria_level, pc.tria_index);
        auto                      it = cell_to_idx.find(key);
        unsigned int              idx;
        if(it == cell_to_idx.end())
        {
          idx              = cells.size();
          cell_to_idx[key] = idx;
          CellDesc cd;
          cd.tria_level = pc.tria_level;
          cd.tria_index = pc.tria_index;
          if(layout.on_level)
          {
            typename dealii::DoFHandler<dim>::level_cell_iterator cell_it(&tria,
                                                                          pc.tria_level,
                                                                          pc.tria_index,
                                                                          &dof_handler);
            cd.owner  = cell_it->level_subdomain_id();
            cd.bin_id = cell_it->id().template to_binary<dim>();
          }
          else
          {
            typename dealii::DoFHandler<dim>::cell_iterator cell_it(&tria,
                                                                    pc.tria_level,
                                                                    pc.tria_index,
                                                                    &dof_handler);
            cd.owner  = cell_it->subdomain_id();
            cd.bin_id = cell_it->id().template to_binary<dim>();
          }
          cells.push_back(std::move(cd));
        }
        else
        {
          idx = it->second;
        }
        patch_cell_indices[p].push_back(idx);
      }
    }

    unsigned int const                                        n_sys_cells = cells.size();
    std::vector<std::vector<dealii::types::global_dof_index>> cell_global_dofs(n_sys_cells);
    std::vector<std::vector<dealii::types::global_dof_index>> cell_sorted_face_dofs(n_sys_cells);
    std::vector<dealii::types::global_dof_index>              relevant_dofs;
    relevant_dofs.reserve(n_sys_cells * n_dofs);

    for(unsigned int c = 0; c < n_sys_cells; ++c)
    {
      get_dof_indices(dof_handler,
                      layout.on_level,
                      cells[c].tria_level,
                      cells[c].tria_index,
                      cell_global_dofs[c]);
      relevant_dofs.insert(relevant_dofs.end(),
                           cell_global_dofs[c].begin(),
                           cell_global_dofs[c].end());
      cell_sorted_face_dofs[c].assign(cell_global_dofs[c].begin(),
                                      cell_global_dofs[c].begin() + n_F);
      std::sort(cell_sorted_face_dofs[c].begin(), cell_sorted_face_dofs[c].end());
    }

    std::sort(relevant_dofs.begin(), relevant_dofs.end());
    relevant_dofs.erase(std::unique(relevant_dofs.begin(), relevant_dofs.end()),
                        relevant_dofs.end());

    dealii::IndexSet const & locally_owned_dofs =
      layout.on_level ? dof_handler.locally_owned_mg_dofs(layout.level) :
                        dof_handler.locally_owned_dofs();
    dealii::IndexSet ghost_dofs(locally_owned_dofs.size());
    ghost_dofs.add_indices(relevant_dofs.begin(), relevant_dofs.end());
    ghost_dofs.subtract_set(locally_owned_dofs);

    partitioner = std::make_shared<dealii::Utilities::MPI::Partitioner>(locally_owned_dofs,
                                                                        ghost_dofs,
                                                                        mpi_comm);
    src_extended.reinit(partitioner);
    dst_extended.reinit(partitioner);

    for(unsigned int c = 0; c < n_sys_cells; ++c)
    {
      cells[c].interior_local_indices.resize(n_I);
      for(unsigned int i = 0; i < n_I; ++i)
        cells[c].interior_local_indices[i] =
          partitioner->global_to_local(cell_global_dofs[c][n_F + i]);
    }

    // 2) Build compact-support interior face-skeleton descriptors and interior
    //    star-face pairs per patch.
    patches.resize(n_owned_patches);
    max_patch_cells     = 0;
    max_patch_face_dofs = 0;
    std::vector<dealii::types::global_dof_index>            face_dof_indices(n_dofs_per_face);
    std::map<dealii::types::global_dof_index, unsigned int> interior_face_dof_count;
    std::vector<dealii::types::global_dof_index>            patch_face_global;
    std::map<FaceKey, unsigned int>                         face_key_to_idx;
    std::vector<std::pair<unsigned int, unsigned int>>      sys_face_cells;

    bool const trim_exterior_faces = (layout.type == PatchType::Vertex);

    // Precompute actual geometric face/subface adjacency among system cells so
    // hanging subfaces connect fine child cells to their coarse neighbor cell
    // without spuriously pairing two sibling fine cells that merely share a
    // coarse master constraint.
    std::vector<std::vector<unsigned int>> sys_cell_neighbors(n_sys_cells);
    for(unsigned int c = 0; c < n_sys_cells; ++c)
    {
      if(layout.on_level)
      {
        typename dealii::DoFHandler<dim>::level_cell_iterator cell_it(&tria,
                                                                      cells[c].tria_level,
                                                                      cells[c].tria_index,
                                                                      &dof_handler);
        for(unsigned int const f : cell_it->face_indices())
          if(not cell_it->at_boundary(f))
          {
            auto const nbr = cell_it->neighbor(f);
            if(nbr->level() == cell_it->level())
            {
              auto const it = cell_to_idx.find({nbr->level(), nbr->index()});
              if(it != cell_to_idx.end())
                sys_cell_neighbors[c].push_back(it->second);
            }
          }
      }
      else
      {
        typename dealii::DoFHandler<dim>::cell_iterator cell_it(&tria,
                                                                cells[c].tria_level,
                                                                cells[c].tria_index,
                                                                &dof_handler);
        for(unsigned int const f : cell_it->face_indices())
        {
          if(cell_it->at_boundary(f))
            continue;
          if(cell_it->face(f)->has_children())
          {
            for(unsigned int sf = 0; sf < cell_it->face(f)->n_children(); ++sf)
            {
              auto const sub_nbr = cell_it->neighbor_child_on_subface(f, sf);
              auto const it      = cell_to_idx.find({sub_nbr->level(), sub_nbr->index()});
              if(it != cell_to_idx.end())
              {
                sys_cell_neighbors[c].push_back(it->second);
                sys_cell_neighbors[it->second].push_back(c);
              }
            }
          }
          else
          {
            auto const nbr = cell_it->neighbor(f);
            auto const it  = cell_to_idx.find({nbr->level(), nbr->index()});
            if(it != cell_to_idx.end())
            {
              sys_cell_neighbors[c].push_back(it->second);
              sys_cell_neighbors[it->second].push_back(c);
            }
          }
        }
      }
    }
    for(auto & nbrs : sys_cell_neighbors)
    {
      std::sort(nbrs.begin(), nbrs.end());
      nbrs.erase(std::unique(nbrs.begin(), nbrs.end()), nbrs.end());
    }

    auto cells_share_face = [&](unsigned int const c_a, unsigned int const c_b) {
      return std::binary_search(sys_cell_neighbors[c_a].begin(),
                                sys_cell_neighbors[c_a].end(),
                                c_b);
    };

    // The degrees of freedom on boundary faces at the patch vertex, e.g., on
    // Neumann boundaries, belong to the patch unless they are constrained.
    auto const face_contains_vertex = [](auto const & face, unsigned int const vertex) {
      for(unsigned int const v : face->vertex_indices())
        if(face->vertex_index(v) == vertex)
          return true;
      return false;
    };

    std::set<std::pair<int, int>> in_patch;

    for(unsigned int p = 0; p < n_owned_patches; ++p)
    {
      interior_face_dof_count.clear();
      patch_face_global.clear();
      in_patch.clear();
      if(trim_exterior_faces and not layout.on_level)
      {
        for(PatchCell const & pc : patch_cells[p])
          in_patch.insert({pc.tria_level, pc.tria_index});
      }

      unsigned int patch_vertex_index = dealii::numbers::invalid_unsigned_int;
      if(trim_exterior_faces and not patch_cells[p].empty())
      {
        PatchCell const &                                  first_pc = patch_cells[p][0];
        typename dealii::Triangulation<dim>::cell_iterator first_it(&tria,
                                                                    first_pc.tria_level,
                                                                    first_pc.tria_index);
        patch_vertex_index = first_it->vertex_index(first_pc.copy);
      }

      for(unsigned int lc = 0; lc < patch_cells[p].size(); ++lc)
      {
        PatchCell const &  pc    = patch_cells[p][lc];
        unsigned int const sys_c = patch_cell_indices[p][lc];
        for(unsigned int f_dof = 0; f_dof < n_F; ++f_dof)
          patch_face_global.push_back(cell_global_dofs[sys_c][f_dof]);

        if(trim_exterior_faces)
        {
          if(layout.on_level)
          {
            typename dealii::DoFHandler<dim>::level_cell_iterator cell_it(&tria,
                                                                          pc.tria_level,
                                                                          pc.tria_index,
                                                                          &dof_handler);
            for(unsigned int const f : cell_it->face_indices())
              if(not cell_it->at_boundary(f) or cell_it->has_periodic_neighbor(f))
              {
                cell_it->face(f)->get_mg_dof_indices(layout.level, face_dof_indices);
                for(auto const d : face_dof_indices)
                  ++interior_face_dof_count[d];
              }
              else if(face_contains_vertex(cell_it->face(f), patch_vertex_index))
              {
                cell_it->face(f)->get_mg_dof_indices(layout.level, face_dof_indices);
                for(auto const d : face_dof_indices)
                  interior_face_dof_count[d] += 2;
              }
          }
          else
          {
            typename dealii::DoFHandler<dim>::cell_iterator cell_it(&tria,
                                                                    pc.tria_level,
                                                                    pc.tria_index,
                                                                    &dof_handler);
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
              else if(face_contains_vertex(cell_it->face(f), patch_vertex_index))
              {
                cell_it->face(f)->get_dof_indices(face_dof_indices);
                for(auto const d : face_dof_indices)
                  interior_face_dof_count[d] += 2;
              }
          }
        }
      }

      std::sort(patch_face_global.begin(), patch_face_global.end());
      patch_face_global.erase(std::unique(patch_face_global.begin(), patch_face_global.end()),
                              patch_face_global.end());

      patch_face_global.erase(std::remove_if(patch_face_global.begin(),
                                             patch_face_global.end(),
                                             [&](dealii::types::global_dof_index const d) {
                                               if(constraints.is_constrained(d))
                                                 return true;
                                               if(not trim_exterior_faces)
                                                 return false;
                                               auto const it = interior_face_dof_count.find(d);
                                               return (it == interior_face_dof_count.end() or
                                                       it->second < 2);
                                             }),
                              patch_face_global.end());

      auto & pd = patches[p];
      pd.face_local_indices.resize(patch_face_global.size());
      for(unsigned int pf = 0; pf < patch_face_global.size(); ++pf)
        pd.face_local_indices[pf] = partitioner->global_to_local(patch_face_global[pf]);

      pd.cells.resize(patch_cell_indices[p].size());
      for(unsigned int lc = 0; lc < patch_cell_indices[p].size(); ++lc)
      {
        unsigned int const sys_c = patch_cell_indices[p][lc];
        pd.cells[lc].cell_index  = sys_c;
        for(unsigned int cf = 0; cf < n_F; ++cf)
        {
          dealii::types::global_dof_index const gd = cell_global_dofs[sys_c][cf];
          if(not constraints.is_constrained(gd))
          {
            auto const it =
              std::lower_bound(patch_face_global.begin(), patch_face_global.end(), gd);
            if(it != patch_face_global.end() and *it == gd)
            {
              unsigned int const pf = static_cast<unsigned int>(it - patch_face_global.begin());
              pd.cells[lc].active_face_dofs.push_back({cf, pf, 1.0});
            }
          }
          else if(not constraints.is_inhomogeneously_constrained(gd))
          {
            auto const * entries = constraints.get_constraint_entries(gd);
            if(entries != nullptr)
            {
              for(auto const & [master_gd, weight] : *entries)
              {
                if(std::abs(weight) <= 1.e-14)
                  continue;
                auto const it =
                  std::lower_bound(patch_face_global.begin(), patch_face_global.end(), master_gd);
                if(it != patch_face_global.end() and *it == master_gd)
                {
                  unsigned int const pf = static_cast<unsigned int>(it - patch_face_global.begin());
                  pd.cells[lc].active_face_dofs.push_back({cf, pf, static_cast<double>(weight)});
                }
              }
            }
          }
        }
      }

      for(unsigned int lc_a = 0; lc_a < pd.cells.size(); ++lc_a)
      {
        if(pd.cells[lc_a].active_face_dofs.empty())
          continue;
        unsigned int const sys_a = pd.cells[lc_a].cell_index;
        for(unsigned int lc_b = lc_a + 1; lc_b < pd.cells.size(); ++lc_b)
        {
          if(pd.cells[lc_b].active_face_dofs.empty())
            continue;
          unsigned int const sys_b = pd.cells[lc_b].cell_index;
          if(not cells_share_face(sys_a, sys_b))
            continue;

          bool const         a_is_lo = (cells[sys_a].bin_id < cells[sys_b].bin_id);
          unsigned int const lc_lo   = a_is_lo ? lc_a : lc_b;
          unsigned int const lc_hi   = a_is_lo ? lc_b : lc_a;
          unsigned int const sys_lo  = a_is_lo ? sys_a : sys_b;
          unsigned int const sys_hi  = a_is_lo ? sys_b : sys_a;
          FaceKey const      fkey(cells[sys_lo].bin_id, cells[sys_hi].bin_id);

          auto         it = face_key_to_idx.find(fkey);
          unsigned int f_idx;
          if(it == face_key_to_idx.end())
          {
            f_idx                 = sys_faces.size();
            face_key_to_idx[fkey] = f_idx;
            sys_faces.push_back(fkey);
            sys_face_cells.emplace_back(sys_lo, sys_hi);
          }
          else
          {
            f_idx = it->second;
          }
          pd.interior_faces.push_back({lc_lo, lc_hi, f_idx});
        }
      }

      max_patch_cells =
        std::max<unsigned int>(max_patch_cells, static_cast<unsigned int>(pd.cells.size()));
      max_patch_face_dofs =
        std::max<unsigned int>(max_patch_face_dofs,
                               static_cast<unsigned int>(pd.face_local_indices.size()));
    }

    // 3) Static MPI communication schedules for 1-cell halo blocks and
    //    rank-boundary interior star-face skeleton blocks.
    std::map<unsigned int, std::vector<CellBinId>> cell_requests;
    for(unsigned int c = 0; c < n_sys_cells; ++c)
    {
      if(cells[c].owner == this_rank)
      {
        local_cell_targets.emplace_back(cells[c].bin_id, c);
      }
      else
      {
        cell_requests[cells[c].owner].push_back(cells[c].bin_id);
        cell_recv_indices[cells[c].owner].push_back(c);
      }
    }

    using RawFaceReq = std::tuple<unsigned int, CellBinId, CellBinId>;
    std::map<unsigned int, std::vector<RawFaceReq>> face_requests;
    for(unsigned int f = 0; f < sys_faces.size(); ++f)
    {
      unsigned int const owner_lo = cells[sys_face_cells[f].first].owner;
      unsigned int const owner_hi = cells[sys_face_cells[f].second].owner;
      if(owner_lo != this_rank)
        face_requests[owner_lo].emplace_back(f, sys_faces[f].first, sys_faces[f].second);
      if(owner_hi != this_rank and owner_hi != owner_lo)
        face_requests[owner_hi].emplace_back(f, sys_faces[f].first, sys_faces[f].second);
    }

    dealii::Timer timer;
    cell_send_list       = dealii::Utilities::MPI::some_to_some(mpi_comm, cell_requests);
    auto const recv_freq = dealii::Utilities::MPI::some_to_some(mpi_comm, face_requests);
    time_communication += timer.wall_time();

    for(auto const & [dest_rank, vec] : recv_freq)
    {
      auto & qlist = face_query_list[dest_rank];
      qlist.reserve(vec.size());
      for(auto const & [req_f, b_lo, b_hi] : vec)
        qlist.push_back({req_f, b_lo, b_hi});
    }
  }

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

    std::vector<FactorNumber> u_F(max_patch_face_dofs);
    std::vector<FactorNumber> r_I(n_I);

    for(unsigned int p = 0; p < patches.size(); ++p)
    {
      if(not is_active(p))
        continue;

      auto const &       pd      = patches[p];
      unsigned int const n_F_p   = pd.face_local_indices.size();
      unsigned int const n_pcell = pd.cells.size();
      if(n_F_p == 0 and n_I == 0)
        continue;

      for(unsigned int pf = 0; pf < n_F_p; ++pf)
        u_F[pf] = static_cast<FactorNumber>(src_extended.local_element(pd.face_local_indices[pf]));

      // 1) Restrict residual to volume-harmonic skeleton and solve cell-local
      //    interior bubble blocks I_c.
      if(n_I > 0)
      {
        FactorNumber const omega_I = (n_F_p > 0) ? FactorNumber(0.6) : FactorNumber(1.0);
        for(unsigned int lc = 0; lc < n_pcell; ++lc)
        {
          auto const &       pcm    = pd.cells[lc];
          unsigned int const sys_c  = pcm.cell_index;
          auto const &       i_locs = cells[sys_c].interior_local_indices;

          for(unsigned int i = 0; i < n_I; ++i)
            r_I[i] = static_cast<FactorNumber>(src_extended.local_element(i_locs[i]));

          auto const & lu_II = share_cell_factors ? cell_II_lu[sys_c] : unshared_II_lu[p][lc];
          auto const & w_mat = share_cell_factors ? cell_W[sys_c] : unshared_W[p][lc];
          auto const & v_raw = share_cell_factors ? cell_V[sys_c] : unshared_V[p][lc];
          auto const & v_mat = v_raw.empty() ? w_mat : v_raw;

          for(auto const & [cf, pf, weight] : pcm.active_face_dofs)
          {
            FactorNumber const * __restrict v_col = v_mat.data() + cf * n_I;
            FactorNumber sum                      = FactorNumber(0);
            for(unsigned int i = 0; i < n_I; ++i)
              sum += v_col[i] * r_I[i];
            u_F[pf] -= static_cast<FactorNumber>(weight) * sum;
          }

          lu_II.solve(r_I.data());
          for(unsigned int i = 0; i < n_I; ++i)
            dst_extended.local_element(i_locs[i]) += static_cast<Number>(omega_I * r_I[i]);
        }
      }

      // 2) Solve exact Galerkin skeleton system on E_P(F_int(P)) and prolongate
      //    volume-harmonic bubble extension.
      if(n_F_p > 0)
      {
        patch_S_lu[p].solve(u_F.data());
        for(unsigned int pf = 0; pf < n_F_p; ++pf)
          dst_extended.local_element(pd.face_local_indices[pf]) += static_cast<Number>(u_F[pf]);

        if(n_I > 0)
        {
          for(unsigned int lc = 0; lc < n_pcell; ++lc)
          {
            auto const &       pcm    = pd.cells[lc];
            unsigned int const sys_c  = pcm.cell_index;
            auto const &       i_locs = cells[sys_c].interior_local_indices;
            auto const &       w_mat  = share_cell_factors ? cell_W[sys_c] : unshared_W[p][lc];

            for(auto const & [cf, pf, weight] : pcm.active_face_dofs)
            {
              FactorNumber const uf                 = static_cast<FactorNumber>(weight) * u_F[pf];
              FactorNumber const * __restrict w_col = w_mat.data() + cf * n_I;
              for(unsigned int i = 0; i < n_I; ++i)
                dst_extended.local_element(i_locs[i]) -= static_cast<Number>(w_col[i] * uf);
            }
          }
        }
      }
    }
    time_solve_local += timer.wall_time();

    timer.restart();
    dst_extended.compress(dealii::VectorOperation::add);
    src_extended.zero_out_ghost_values();
    dst.copy_locally_owned_data_from(dst_extended);
    time_solve_communication += timer.wall_time();
  }

  Operator const &                 op;
  PatchLayout<dim, Number> const & layout;
  bool const                       share_cell_factors;

  unsigned int n_F                 = 0;
  unsigned int n_I                 = 0;
  unsigned int max_patch_cells     = 0;
  unsigned int max_patch_face_dofs = 0;

  std::shared_ptr<dealii::Utilities::MPI::Partitioner const> partitioner;
  std::vector<CellDesc>                                      cells;
  std::vector<PatchDesc>                                     patches;
  std::vector<FaceKey>                                       sys_faces;

  std::map<unsigned int, std::vector<CellBinId>>    cell_send_list;
  std::map<unsigned int, std::vector<unsigned int>> cell_recv_indices;
  std::vector<std::pair<CellBinId, unsigned int>>   local_cell_targets;
  std::map<unsigned int, std::vector<FaceQuery>>    face_query_list;

  std::vector<CondensedFlatLU<FactorNumber>>              cell_II_lu;
  std::vector<std::vector<FactorNumber>>                  cell_W;
  std::vector<std::vector<FactorNumber>>                  cell_V;
  std::vector<std::vector<CondensedFlatLU<FactorNumber>>> unshared_II_lu;
  std::vector<std::vector<std::vector<FactorNumber>>>     unshared_W;
  std::vector<std::vector<std::vector<FactorNumber>>>     unshared_V;
  std::vector<CondensedFlatLU<FactorNumber>>              patch_S_lu;

  mutable VectorType src_extended;
  mutable VectorType dst_extended;

  double         time_cell_assembly       = 0.0;
  double         time_communication       = 0.0;
  double         time_cell_factorization  = 0.0;
  double         time_patch_factorization = 0.0;
  double         time_total_update        = 0.0;
  mutable double time_solve_local         = 0.0;
  mutable double time_solve_communication = 0.0;
  unsigned int   n_updates                = 0;
};

} // namespace Schwarz
} // namespace ExaDG

#endif /* EXADG_SOLVERS_AND_PRECONDITIONERS_PRECONDITIONERS_SCHWARZ_PATCH_HDIV_CONDENSED_H_ */
