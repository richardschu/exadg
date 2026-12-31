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

#ifndef EXADG_SOLVERS_AND_PRECONDITIONERS_PRECONDITIONERS_SCHWARZ_PATCH_WOODBURY_DATA_H_
#define EXADG_SOLVERS_AND_PRECONDITIONERS_PRECONDITIONERS_SCHWARZ_PATCH_WOODBURY_DATA_H_

// C/C++
#include <map>
#include <memory>
#include <utility>
#include <vector>

// deal.II
#include <deal.II/base/partitioner.h>
#include <deal.II/grid/cell_id.h>
#include <deal.II/lac/full_matrix.h>
#include <deal.II/lac/lapack_full_matrix.h>

namespace ExaDG
{
namespace Schwarz
{
/*
 * Local data for the matrix-free compressed-Schur Woodbury vertex-patch solver
 * on augmented velocity operators
 *
 *   K_P = A_P + gamma * B_hat_P^T * B_hat_P,
 *
 * approximated by
 *
 *   K_tilde_P = D_{A,P} + gamma * B_hat_P^T * B_hat_P,
 *
 * where D_{A,P} = blkdiag_{c in P}(A_c) uses cell-diagonal blocks A_c shared
 * across all patches touching cell c, and B_hat_P stores the exact
 * face-trace-compressed augmented constraint blocks per patch cell.
 *
 * All linear algebra inside WoodburyPatchSystem is stored in double precision
 * so the compressed Schur complement S_P = gamma^{-1} I + B_hat_P D_{A,P}^{-1}
 * B_hat_P^T remains accurate for large gamma / nu.
 */
template<int dim>
struct WoodburyPatchSystem
{
  struct CellInfo
  {
    int tria_level = -1;
    int tria_index = -1;

    // Local indices into `partitioner` in FEEvaluation lexicographic order.
    std::vector<unsigned int> dof_local_indices;

    unsigned int
    n_u() const
    {
      return dof_local_indices.size();
    }
  };

  struct PatchCellConstraint
  {
    // Index into `WoodburyPatchSystem::cells`.
    unsigned int cell_index = 0;

    // First velocity unknown of this cell within the patch.
    unsigned int offset = 0;

    // Row indices in [0, r_eff) of this patch's compressed Schur space that
    // have nonzero coupling to this cell.
    std::vector<unsigned int> row_indices;

    // Compact block B_hat_{P, row_indices, cell} of size (row_indices.size() x n_u).
    dealii::LAPACKFullMatrix<double> B_hat;
  };

  struct PatchInteriorFace
  {
    // Local cell indices within `PatchInfo::cells` (0 .. cells.size() - 1).
    unsigned int lc_a = 0;
    unsigned int lc_b = 0;

    // Index into `WoodburyPatchSystem::face_A_ab` / `face_A_ba`.
    unsigned int face_index = 0;

    // If true, `face_A_ab` maps `lc_b -> lc_a` and `face_A_ba` maps `lc_a -> lc_b`;
    // otherwise swapped.
    bool forward = true;
  };

  struct PatchInfo
  {
    unsigned int                     r_eff          = 0;
    unsigned int                     r_uncompressed = 0;
    unsigned int                     n_u            = 0; // number of velocity unknowns
    std::vector<PatchCellConstraint> cells;
    std::vector<PatchInteriorFace>   interior_faces;
  };

  // Communication schedule entry for sending a locally owned interior face
  // coupling (cell_a, cell_b) identified by triangulation (level, index) pairs.
  struct FaceSendEntry
  {
    int tria_level_a = -1;
    int tria_index_a = -1;
    int tria_level_b = -1;
    int tria_index_b = -1;
  };

  // Cached unweighted trace row-space block for fast variable-viscosity updates:
  // writes K * R_unweighted (with upper-triangular r x r Cholesky factor K = L_G^T)
  // into `patches[patch_index].cells[lc].B_hat` starting at row `row_cursor`.
  struct PatchMetricBlockTarget
  {
    unsigned int               lc         = 0;
    unsigned int               row_cursor = 0;
    dealii::FullMatrix<double> R_unweighted;
  };

  struct MetricRecordTarget
  {
    unsigned int                        patch_index = 0;
    unsigned int                        n_rows      = 0;
    std::vector<PatchMetricBlockTarget> cell_targets;
  };

  struct MetricSendSource
  {
    unsigned int q_slot      = 0;
    unsigned int basis_index = dealii::numbers::invalid_unsigned_int;
    unsigned int n_rows      = 0;
  };

  struct LocalMetricCopy
  {
    unsigned int q_slot       = 0;
    unsigned int basis_index  = dealii::numbers::invalid_unsigned_int;
    unsigned int target_index = 0;
  };

  double gamma = 0.0;

  // Mesh movement for which the constraints have been computed, see
  // AugmentedMomentumOperator::get_geometry_version().
  unsigned int geometry_version = 0;

  // Partitioner covering all velocity DoFs of all locally owned patches.
  std::shared_ptr<dealii::Utilities::MPI::Partitioner const> partitioner;

  // Deduplicated list of cells (owned + ghost) belonging to at least one
  // locally owned patch.
  std::vector<CellInfo> cells;

  // Locally owned patch descriptors (setup once, independent of gamma / nu / u*).
  std::vector<PatchInfo> patches;

  // Static MPI communication schedules built at setup for fast update().
  // cell_send_list[dest_rank] = list of locally owned (tria_level, tria_index) cells to send.
  // cell_recv_indices[src_rank] = corresponding indices into `cells` on the receiving rank.
  std::map<unsigned int, std::vector<std::pair<int, int>>> cell_send_list;
  std::map<unsigned int, std::vector<unsigned int>>        cell_recv_indices;

  // Local cell index lookup for locally owned cells present in `cells`.
  std::vector<std::pair<std::pair<int, int>, unsigned int>> local_cell_targets;

  // Ablation configuration flags (all enabled by default).
  bool compress_traces         = true;
  bool share_cell_factors      = true;
  bool cache_unweighted_traces = true;

  // Optional off-diagonal interior face communication schedule (used only when
  // inner patch Krylov iterations > 0).
  bool                                                has_face_schedule       = false;
  bool                                                refresh_b_hat_on_update = false;
  unsigned int                                        n_unique_faces          = 0;
  std::map<unsigned int, std::vector<FaceSendEntry>>  face_send_list;
  std::map<unsigned int, std::vector<unsigned int>>   face_recv_indices;
  std::vector<std::pair<FaceSendEntry, unsigned int>> local_face_targets;

  // Number of velocity unknowns of the cells (a, b) of each face.
  std::vector<std::pair<unsigned int, unsigned int>> face_sizes;

  // Updated on every operator update():
  // Unfactored cell diagonal blocks A_c (n_u x n_u) for each entry in `cells`.
  std::vector<dealii::FullMatrix<double>> cell_A;

  // Optional off-diagonal interior face blocks (only filled when inner_iterations > 0):
  // face_A_ab[f] couples cell_b -> cell_a, face_A_ba[f] couples cell_a -> cell_b.
  std::vector<dealii::FullMatrix<double>> face_A_ab;
  std::vector<dealii::FullMatrix<double>> face_A_ba;

  // Cached unweighted trace row-space bases U_{Q,P} (n_p_cell x r, orthonormal columns)
  // and static MPI metric-factor schedule for refresh_b_hat_on_update:
  std::vector<dealii::FullMatrix<double>>               owned_trace_bases;
  std::vector<MetricRecordTarget>                       metric_targets;
  std::vector<LocalMetricCopy>                          local_metric_copies;
  std::map<unsigned int, std::vector<MetricSendSource>> metric_send_list;
  std::map<unsigned int, std::vector<unsigned int>>     metric_recv_targets;

  // Cumulative wall-time breakdown (seconds) across setup(), update(), and solve():
  double         time_compression         = 0.0;
  double         time_cell_assembly       = 0.0;
  double         time_communication       = 0.0;
  double         time_cell_factorization  = 0.0;
  double         time_patch_factorization = 0.0;
  double         time_total_update        = 0.0;
  mutable double time_solve_local         = 0.0;
  mutable double time_solve_communication = 0.0;
  unsigned int   n_setups                 = 0;
  unsigned int   n_updates                = 0;
};

/*
 * Inlined column-major LU factorization with partial pivoting and pre-inverted
 * diagonal entries in precision Scalar (double or float).
 */
template<typename Scalar>
struct CondensedFlatLU
{
  unsigned int              n = 0;
  std::vector<Scalar>       lu;
  std::vector<unsigned int> piv;

  template<typename MatrixType>
  void
  factor(MatrixType const & A, bool const transpose = false)
  {
    n = A.m();
    AssertDimension(A.n(), n);
    lu.resize(n * n);
    piv.resize(n);
    if(n == 0)
      return;

    std::vector<double> work(n * n);
    for(unsigned int j = 0; j < n; ++j)
    {
      piv[j]           = j;
      double * col_ptr = work.data() + j * n;
      for(unsigned int i = 0; i < n; ++i)
        col_ptr[i] = static_cast<double>(transpose ? A(j, i) : A(i, j));
    }

    for(unsigned int k = 0; k < n; ++k)
    {
      double *     col_k = work.data() + k * n;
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
          std::swap(work[j * n + k], work[j * n + p_row]);
      }

      Assert(std::abs(col_k[k]) > 1.e-300,
             dealii::ExcMessage("Singular block in CondensedFlatLU."));
      double const inv_piv = 1.0 / col_k[k];
      col_k[k]             = inv_piv;
      for(unsigned int i = k + 1; i < n; ++i)
        col_k[i] *= inv_piv;

      for(unsigned int j = k + 1; j < n; ++j)
      {
        double * __restrict col_j = work.data() + j * n;
        double const u_kj         = col_j[k];
        if(u_kj == 0.0)
          continue;
        for(unsigned int i = k + 1; i < n; ++i)
          col_j[i] -= col_k[i] * u_kj;
      }
    }

    for(unsigned int idx = 0; idx < n * n; ++idx)
      lu[idx] = static_cast<Scalar>(work[idx]);
  }

  template<typename OtherScalar>
  void
  copy_from(CondensedFlatLU<OtherScalar> const & other)
  {
    n   = other.n;
    piv = other.piv;
    lu.resize(other.lu.size());
    for(std::size_t idx = 0; idx < other.lu.size(); ++idx)
      lu[idx] = static_cast<Scalar>(other.lu[idx]);
  }

  inline void
  solve(Scalar * __restrict x) const
  {
    if(n == 0)
      return;

    for(unsigned int k = 0; k < n; ++k)
    {
      unsigned int const p = piv[k];
      if(p != k)
        std::swap(x[k], x[p]);
    }

    for(unsigned int k = 0; k < n; ++k)
    {
      Scalar const xk                 = x[k];
      Scalar const * __restrict col_k = lu.data() + k * n;
      for(unsigned int i = k + 1; i < n; ++i)
        x[i] -= col_k[i] * xk;
    }

    for(int k = static_cast<int>(n) - 1; k >= 0; --k)
    {
      Scalar const * __restrict col_k = lu.data() + static_cast<unsigned int>(k) * n;
      Scalar const xk                 = x[k] * col_k[k];
      x[k]                            = xk;
      for(int i = 0; i < k; ++i)
        x[i] -= col_k[i] * xk;
    }
  }
};

/*
 * Matrix-free cell and interior-face skeleton blocks assembled by OperatorBase
 * for PatchSolverHDivCondensed.
 */
template<int dim>
struct HDivCondensedOperatorData
{
  using CellBinId = typename dealii::CellId::binary_type;

  struct InteriorFaceBlock
  {
    CellBinId                  cell_lo{};
    CellBinId                  cell_hi{};
    dealii::FullMatrix<double> S_lo_hi;
    dealii::FullMatrix<double> S_hi_lo;
  };

  std::vector<dealii::FullMatrix<double>> cell_S_diag;
  std::vector<dealii::FullMatrix<double>> cell_M_II;
  std::vector<dealii::FullMatrix<double>> cell_W;
  std::vector<dealii::FullMatrix<double>> cell_V;
  std::vector<InteriorFaceBlock>          face_blocks;

  // false for operators without face integrals, which have no face blocks
  bool has_face_integrals = true;
};

} // namespace Schwarz
} // namespace ExaDG

#endif /* EXADG_SOLVERS_AND_PRECONDITIONERS_PRECONDITIONERS_SCHWARZ_PATCH_WOODBURY_DATA_H_ */
