/*  ______________________________________________________________________
 *
 *  ExaDG - High-Order Discontinuous Galerkin for the Exa-Scale
 *
 *  Copyright (C) 2023 by the ExaDG authors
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

#ifndef EXADG_OPERATORS_SOLUTION_TRANSFER_H_
#define EXADG_OPERATORS_SOLUTION_TRANSFER_H_

// C/C++
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <map>
#include <memory>
#include <vector>

// deal.II
#include <deal.II/base/mpi.h>
#include <deal.II/distributed/fully_distributed_tria.h>
#include <deal.II/distributed/tria.h>
#include <deal.II/dofs/dof_tools.h>
#include <deal.II/fe/fe_poly_tensor.h>
#include <deal.II/fe/fe_raviart_thomas.h>
#include <deal.II/fe/fe_tools.h>
#include <deal.II/grid/cell_id.h>
#include <deal.II/grid/tria.h>
#include <deal.II/lac/affine_constraints.h>
#include <deal.II/lac/vector.h>
#include <deal.II/numerics/solution_transfer.h>

namespace ExaDG
{
/**
 * Solution transfer across h-coarsening and h-refinement supporting Serial,
 * Distributed, and FullyDistributed triangulations (including repartitioned
 * simplex and hypercube meshes as well as H(div) Raviart-Thomas and BDM
 * elements).
 */
template<int dim, typename VectorType>
class SolutionTransfer
{
public:
  using Number       = typename VectorType::value_type;
  using BinaryCellId = typename dealii::CellId::binary_type;

  SolutionTransfer(dealii::DoFHandler<dim> const & dof_handler_in) : dof_handler(&dof_handler_in)
  {
  }

  void
  prepare_coarsening_and_refinement(
    std::vector<VectorType *> &               vectors,
    dealii::AffineConstraints<Number> const * constraints = nullptr)
  {
    n_prepared_vectors = vectors.size();
    if(vectors.empty())
      return;

    auto const & tria = dof_handler->get_triangulation();
    auto const & fe   = dof_handler->get_fe();

    use_cell_id_transfer =
      (dynamic_cast<dealii::parallel::fullydistributed::Triangulation<dim> const *>(&tria) !=
       nullptr) or
      has_raviart_thomas_nodal(fe);

    if(not use_cell_id_transfer)
    {
      dealii::IndexSet const locally_relevant_dofs =
        dealii::DoFTools::extract_locally_relevant_dofs(*dof_handler);
      pd_ghosted_vectors.clear();
      pd_ghosted_vectors.resize(vectors.size());
      std::vector<VectorType const *> vectors_old_grid_ptr(vectors.size());
      for(unsigned int i = 0; i < vectors.size(); ++i)
      {
        pd_ghosted_vectors[i].reinit(dof_handler->locally_owned_dofs(),
                                     locally_relevant_dofs,
                                     dof_handler->get_mpi_communicator());
        pd_ghosted_vectors[i].copy_locally_owned_data_from(*vectors[i]);
        if(constraints != nullptr)
          constraints->distribute(pd_ghosted_vectors[i]);
        pd_ghosted_vectors[i].update_ghost_values();
        vectors_old_grid_ptr[i] = &pd_ghosted_vectors[i];
      }

      pd_solution_transfer =
        std::make_shared<dealii::SolutionTransfer<dim, VectorType>>(*dof_handler);

      pd_solution_transfer->prepare_for_coarsening_and_refinement(vectors_old_grid_ptr);
      return;
    }

    pd_solution_transfer.reset();
    old_cell_records.clear();

    unsigned int const dpc          = fe.n_dofs_per_cell();
    bool const         signs_needed = needs_dof_sign_changes(fe);

    // Build ghosted copies when input vectors do not carry locally relevant
    // ghost entries so shared continuous/face DoFs on owned cells can be read.
    dealii::IndexSet const locally_relevant_dofs =
      dealii::DoFTools::extract_locally_relevant_dofs(*dof_handler);
    std::vector<VectorType> ghosted_vectors(vectors.size());
    for(unsigned int v = 0; v < vectors.size(); ++v)
    {
      ghosted_vectors[v].reinit(dof_handler->locally_owned_dofs(),
                                locally_relevant_dofs,
                                dof_handler->get_mpi_communicator());
      ghosted_vectors[v].copy_locally_owned_data_from(*vectors[v]);
      if(constraints != nullptr)
        constraints->distribute(ghosted_vectors[v]);
      ghosted_vectors[v].update_ghost_values();
    }

    std::vector<dealii::types::global_dof_index> dof_indices(dpc);
    std::vector<double>                          dof_signs(dpc, 1.0);

    for(auto const & cell : dof_handler->active_cell_iterators())
    {
      if(not cell->is_locally_owned())
        continue;

      OldCellRecord rec;
      rec.bin_id = cell->id().template to_binary<dim>();
      rec.ancestor_ref_cases.resize(cell->level());
      {
        typename dealii::DoFHandler<dim>::cell_iterator anc = cell;
        while(anc->level() > 0)
        {
          anc                                  = anc->parent();
          rec.ancestor_ref_cases[anc->level()] = static_cast<std::uint8_t>(anc->refinement_case());
        }
      }

      if(signs_needed)
      {
        dealii::FETools::get_dof_sign_changes(
          fe, typename dealii::Triangulation<dim>::cell_iterator(cell), dof_signs);
      }

      cell->get_dof_indices(dof_indices);
      rec.values.resize(vectors.size() * dpc);
      for(unsigned int v = 0; v < vectors.size(); ++v)
      {
        for(unsigned int i = 0; i < dpc; ++i)
        {
          double val = static_cast<double>(ghosted_vectors[v](dof_indices[i]));
          if(signs_needed and dof_signs[i] < 0.0)
            val = -val;
          rec.values[v * dpc + i] = val;
        }
      }

      old_cell_records.push_back(std::move(rec));
    }
  }

  void
  interpolate_after_coarsening_and_refinement(
    std::vector<VectorType *> &               vectors,
    dealii::AffineConstraints<Number> const * constraints = nullptr)
  {
    AssertDimension(vectors.size(), n_prepared_vectors);
    if(vectors.empty())
      return;

    if(not use_cell_id_transfer)
    {
      for(auto * vec : vectors)
        vec->zero_out_ghost_values();
      pd_solution_transfer->interpolate(vectors);
      pd_ghosted_vectors.clear();
      if(constraints != nullptr)
      {
        for(auto * vec : vectors)
          constraints->distribute(*vec);
      }
      return;
    }

    auto const &            fe             = dof_handler->get_fe();
    MPI_Comm const          mpi_comm       = dof_handler->get_mpi_communicator();
    unsigned int const      n_procs        = dealii::Utilities::MPI::n_mpi_processes(mpi_comm);
    unsigned int const      dpc            = fe.n_dofs_per_cell();
    unsigned int const      n_vecs         = vectors.size();
    bool const              signs_needed   = needs_dof_sign_changes(fe);
    std::vector<bool> const additive_flags = compute_additive_restriction_flags(fe);

    auto const directory_rank = [n_procs](dealii::types::coarse_cell_id const coarse_id) {
      return static_cast<unsigned int>(coarse_id % n_procs);
    };

    // 1) Route old cell records to a deterministic directory partitioned by
    //    coarse_cell_id so parent/child pairs always meet on the same rank.
    std::map<unsigned int, std::vector<OldCellRecord>> send_records;
    for(auto & rec : old_cell_records)
    {
      dealii::CellId const cid(rec.bin_id);
      send_records[directory_rank(cid.get_coarse_cell_id())].push_back(std::move(rec));
    }
    old_cell_records.clear();

    auto recv_records = dealii::Utilities::MPI::some_to_some(mpi_comm, send_records);
    send_records.clear();

    std::map<dealii::types::coarse_cell_id, std::vector<DirectoryEntry>> directory;
    for(auto & [src_rank, recs] : recv_records)
    {
      (void)src_rank;
      for(auto & rec : recs)
      {
        dealii::CellId const cid(rec.bin_id);
        directory[cid.get_coarse_cell_id()].push_back(
          {cid, std::move(rec.ancestor_ref_cases), std::move(rec.values)});
      }
    }
    recv_records.clear();

    // 2) Send queries for every new locally owned active cell to its directory
    //    rank and receive reconstructed canonical cell DoF values.
    using CellIterator = typename dealii::DoFHandler<dim>::active_cell_iterator;
    std::vector<CellIterator>                         owned_new_cells;
    std::map<unsigned int, std::vector<NewCellQuery>> send_queries;

    for(auto const & cell : dof_handler->active_cell_iterators())
    {
      if(not cell->is_locally_owned())
        continue;

      unsigned int const local_slot = owned_new_cells.size();
      owned_new_cells.push_back(cell);

      dealii::CellId const      cid = cell->id();
      std::vector<std::uint8_t> ancestor_ref_cases(cell->level());
      {
        typename dealii::DoFHandler<dim>::cell_iterator anc = cell;
        while(anc->level() > 0)
        {
          anc                              = anc->parent();
          ancestor_ref_cases[anc->level()] = static_cast<std::uint8_t>(anc->refinement_case());
        }
      }
      send_queries[directory_rank(cid.get_coarse_cell_id())].push_back(
        {local_slot, cid.template to_binary<dim>(), std::move(ancestor_ref_cases)});
    }

    auto const recv_queries = dealii::Utilities::MPI::some_to_some(mpi_comm, send_queries);
    send_queries.clear();

    std::map<unsigned int, std::vector<NewCellReply>> send_replies;
    for(auto const & [requester_rank, queries] : recv_queries)
    {
      auto & replies = send_replies[requester_rank];
      replies.reserve(queries.size());
      for(auto const & q : queries)
      {
        dealii::CellId const target_id(q.bin_id);
        auto const           dir_it = directory.find(target_id.get_coarse_cell_id());
        AssertThrow(dir_it != directory.end(),
                    dealii::ExcMessage("Coarse cell ID missing in ExaDG::SolutionTransfer."));

        NewCellReply reply;
        reply.local_slot = q.local_slot;
        reconstruct_cell_values(fe,
                                additive_flags,
                                n_vecs,
                                dir_it->second,
                                target_id,
                                q.ancestor_ref_cases,
                                reply.values);
        replies.push_back(std::move(reply));
      }
    }
    directory.clear();

    auto const recv_replies = dealii::Utilities::MPI::some_to_some(mpi_comm, send_replies);
    send_replies.clear();

    // 3) Assemble global vectors, averaging shared vertex/edge/face DoFs
    //    across adjacent cells and MPI ranks.
    std::vector<bool> has_ghost(n_vecs, false);
    for(unsigned int v = 0; v < n_vecs; ++v)
    {
      has_ghost[v] = vectors[v]->has_ghost_elements();
      vectors[v]->zero_out_ghost_values();
    }

    dealii::IndexSet const locally_owned_dofs = dof_handler->locally_owned_dofs();
    dealii::IndexSet const locally_relevant_dofs =
      dealii::DoFTools::extract_locally_relevant_dofs(*dof_handler);

    std::vector<dealii::LinearAlgebra::distributed::Vector<double>> sum_vecs(n_vecs);
    dealii::LinearAlgebra::distributed::Vector<double>              count_vec(locally_owned_dofs,
                                                                 locally_relevant_dofs,
                                                                 mpi_comm);
    count_vec = 0.0;
    for(unsigned int v = 0; v < n_vecs; ++v)
    {
      sum_vecs[v].reinit(locally_owned_dofs, locally_relevant_dofs, mpi_comm);
      sum_vecs[v] = 0.0;
    }

    std::vector<dealii::types::global_dof_index> dof_indices(dpc);
    std::vector<double>                          dof_signs(dpc, 1.0);

    for(auto const & [src_rank, replies] : recv_replies)
    {
      (void)src_rank;
      for(auto const & reply : replies)
      {
        CellIterator const & cell = owned_new_cells[reply.local_slot];
        cell->get_dof_indices(dof_indices);

        if(signs_needed)
        {
          dealii::FETools::get_dof_sign_changes(
            fe, typename dealii::Triangulation<dim>::cell_iterator(cell), dof_signs);
        }

        for(unsigned int i = 0; i < dpc; ++i)
          count_vec(dof_indices[i]) += 1.0;

        for(unsigned int v = 0; v < n_vecs; ++v)
        {
          for(unsigned int i = 0; i < dpc; ++i)
          {
            double val = reply.values[v * dpc + i];
            if(signs_needed and dof_signs[i] < 0.0)
              val = -val;
            sum_vecs[v](dof_indices[i]) += val;
          }
        }
      }
    }

    count_vec.compress(dealii::VectorOperation::add);
    for(unsigned int v = 0; v < n_vecs; ++v)
    {
      sum_vecs[v].compress(dealii::VectorOperation::add);
      for(unsigned int k = 0; k < locally_owned_dofs.n_elements(); ++k)
      {
        double const cnt = count_vec.local_element(k);
        vectors[v]->local_element(k) =
          (cnt > 0.0) ? static_cast<Number>(sum_vecs[v].local_element(k) / cnt) : Number(0.0);
      }

      if(constraints != nullptr)
        constraints->distribute(*vectors[v]);

      if(has_ghost[v])
        vectors[v]->update_ghost_values();
    }
  }

private:
  struct OldCellRecord
  {
    BinaryCellId              bin_id{};
    std::vector<std::uint8_t> ancestor_ref_cases;
    std::vector<double>       values;

    template<class Archive>
    void
    serialize(Archive & ar, unsigned int const)
    {
      ar & bin_id & ancestor_ref_cases & values;
    }
  };

  struct DirectoryEntry
  {
    dealii::CellId            id;
    std::vector<std::uint8_t> ancestor_ref_cases;
    std::vector<double>       values;
  };

  struct NewCellQuery
  {
    unsigned int              local_slot = 0;
    BinaryCellId              bin_id{};
    std::vector<std::uint8_t> ancestor_ref_cases;

    template<class Archive>
    void
    serialize(Archive & ar, unsigned int const)
    {
      ar & local_slot & bin_id & ancestor_ref_cases;
    }
  };

  struct NewCellReply
  {
    unsigned int        local_slot = 0;
    std::vector<double> values;

    template<class Archive>
    void
    serialize(Archive & ar, unsigned int const)
    {
      ar & local_slot & values;
    }
  };

  static bool
  needs_dof_sign_changes(dealii::FiniteElement<dim> const & fe)
  {
    for(unsigned int b = 0; b < fe.n_base_elements(); ++b)
      if(dynamic_cast<dealii::FE_PolyTensor<dim> const *>(&fe.base_element(b)) != nullptr)
        return true;
    return false;
  }

  static bool
  has_raviart_thomas_nodal(dealii::FiniteElement<dim> const & fe)
  {
    for(unsigned int b = 0; b < fe.n_base_elements(); ++b)
      if(dynamic_cast<dealii::FE_RaviartThomasNodal<dim> const *>(&fe.base_element(b)) != nullptr)
        return true;
    return false;
  }

  static std::vector<bool>
  compute_additive_restriction_flags(dealii::FiniteElement<dim> const & fe)
  {
    unsigned int const dpc = fe.n_dofs_per_cell();
    std::vector<bool>  flags(dpc, false);
    for(unsigned int i = 0; i < dpc; ++i)
    {
      auto const base_idx    = fe.system_to_base_index(i).first.first;
      bool const is_rt_nodal = (dynamic_cast<dealii::FE_RaviartThomasNodal<dim> const *>(
                                  &fe.base_element(base_idx)) != nullptr);
      flags[i]               = is_rt_nodal or fe.restriction_is_additive(i);
    }
    return flags;
  }

  static void
  reconstruct_cell_values(dealii::FiniteElement<dim> const &  fe,
                          std::vector<bool> const &           additive_flags,
                          unsigned int const                  n_vecs,
                          std::vector<DirectoryEntry> const & entries,
                          dealii::CellId const &              target_id,
                          std::vector<std::uint8_t> const &   target_ancestor_ref_cases,
                          std::vector<double> &               out_values)
  {
    unsigned int const dpc = fe.n_dofs_per_cell();
    out_values.assign(n_vecs * dpc, 0.0);

    // 1) Exact match or refinement (an old cell is equal to or an ancestor of
    //    target_id).
    for(auto const & entry : entries)
    {
      if(entry.id == target_id)
      {
        out_values = entry.values;
        return;
      }

      if(entry.id.is_ancestor_of(target_id))
      {
        auto const             old_path = entry.id.get_child_indices();
        auto const             new_path = target_id.get_child_indices();
        dealii::Vector<double> cur(dpc), next(dpc);

        for(unsigned int v = 0; v < n_vecs; ++v)
        {
          for(unsigned int i = 0; i < dpc; ++i)
            cur[i] = entry.values[v * dpc + i];

          for(unsigned int lvl = old_path.size(); lvl < new_path.size(); ++lvl)
          {
            fe.get_prolongation_matrix(new_path[lvl],
                                       dealii::RefinementCase<dim>(target_ancestor_ref_cases[lvl]))
              .vmult(next, cur);
            cur = next;
          }

          for(unsigned int i = 0; i < dpc; ++i)
            out_values[v * dpc + i] = cur[i];
        }
        return;
      }
    }

    // 2) Coarsening (target_id is an ancestor of multiple old cells).
    reconstruct_coarsened_recursive(fe, additive_flags, n_vecs, entries, target_id, out_values);
  }

  static void
  reconstruct_coarsened_recursive(dealii::FiniteElement<dim> const &  fe,
                                  std::vector<bool> const &           additive_flags,
                                  unsigned int const                  n_vecs,
                                  std::vector<DirectoryEntry> const & entries,
                                  dealii::CellId const &              current_id,
                                  std::vector<double> &               out_values)
  {
    unsigned int const dpc = fe.n_dofs_per_cell();

    for(auto const & entry : entries)
    {
      if(entry.id == current_id)
      {
        out_values = entry.values;
        return;
      }
    }

    auto const                cur_path = current_id.get_child_indices();
    unsigned int const        lvl      = cur_path.size();
    std::vector<std::uint8_t> child_path(cur_path.begin(), cur_path.end());
    child_path.push_back(0);

    // Determine refinement case and number of children from any descendant
    // under current_id.
    dealii::RefinementCase<dim> ref_case = dealii::RefinementCase<dim>::isotropic_refinement;
    for(auto const & entry : entries)
    {
      if(current_id.is_ancestor_of(entry.id) and lvl < entry.ancestor_ref_cases.size())
      {
        ref_case = dealii::RefinementCase<dim>(entry.ancestor_ref_cases[lvl]);
        break;
      }
    }
    unsigned int const n_children = fe.reference_cell().n_children(ref_case);

    out_values.assign(n_vecs * dpc, 0.0);
    std::vector<unsigned int> non_additive_counts(n_vecs * dpc, 0);
    dealii::Vector<double>    child_vec(dpc), restricted_vec(dpc);
    std::vector<double>       child_all(n_vecs * dpc);

    for(unsigned int c = 0; c < n_children; ++c)
    {
      child_path.back() = static_cast<std::uint8_t>(c);
      dealii::CellId const child_id(current_id.get_coarse_cell_id(), child_path);
      reconstruct_coarsened_recursive(fe, additive_flags, n_vecs, entries, child_id, child_all);

      auto const & R_c = fe.get_restriction_matrix(c, ref_case);

      std::vector<bool> row_active(dpc, false);
      for(unsigned int i = 0; i < dpc; ++i)
      {
        if(not additive_flags[i])
        {
          for(unsigned int j = 0; j < dpc; ++j)
            if(std::abs(R_c(i, j)) > 1.e-13)
            {
              row_active[i] = true;
              break;
            }
        }
      }

      for(unsigned int v = 0; v < n_vecs; ++v)
      {
        for(unsigned int i = 0; i < dpc; ++i)
          child_vec[i] = child_all[v * dpc + i];

        R_c.vmult(restricted_vec, child_vec);

        for(unsigned int i = 0; i < dpc; ++i)
        {
          if(additive_flags[i])
          {
            out_values[v * dpc + i] += restricted_vec[i];
          }
          else if(row_active[i])
          {
            out_values[v * dpc + i] += restricted_vec[i];
            ++non_additive_counts[v * dpc + i];
          }
        }
      }
    }

    for(unsigned int v = 0; v < n_vecs; ++v)
      for(unsigned int i = 0; i < dpc; ++i)
        if(not additive_flags[i] and non_additive_counts[v * dpc + i] > 1)
          out_values[v * dpc + i] /= static_cast<double>(non_additive_counts[v * dpc + i]);
  }

  std::shared_ptr<dealii::SolutionTransfer<dim, VectorType>> pd_solution_transfer;
  std::vector<VectorType>                                    pd_ghosted_vectors;

  dealii::ObserverPointer<dealii::DoFHandler<dim> const> dof_handler;

  bool                       use_cell_id_transfer = false;
  unsigned int               n_prepared_vectors   = 0;
  std::vector<OldCellRecord> old_cell_records;
};

} // namespace ExaDG

#endif /* EXADG_OPERATORS_SOLUTION_TRANSFER_H_ */
