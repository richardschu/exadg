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
#include <cmath>
#include <cstring>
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
#include <deal.II/grid/cell_status.h>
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
  using Number = typename VectorType::value_type;

  SolutionTransfer(dealii::DoFHandler<dim> const & dof_handler_in) : dof_handler(&dof_handler_in)
  {
  }

  void
  prepare_coarsening_and_refinement(std::vector<VectorType *> &               vectors,
                                    dealii::AffineConstraints<Number> const * constraints = nullptr)
  {
    n_prepared_vectors = vectors.size();
    if(vectors.empty())
      return;

    auto const & tria = dof_handler->get_triangulation();
    auto const & fe   = dof_handler->get_fe();

    use_cell_wise_transfer =
      (dynamic_cast<dealii::parallel::fullydistributed::Triangulation<dim> const *>(&tria) !=
       nullptr) or
      has_raviart_thomas_nodal(fe);

    // Build ghosted copies since the input vectors might not carry the locally
    // relevant entries of the locally owned cells.
    dealii::IndexSet const locally_relevant_dofs =
      dealii::DoFTools::extract_locally_relevant_dofs(*dof_handler);
    ghosted_vectors.clear();
    ghosted_vectors.resize(vectors.size());
    std::vector<VectorType const *> vectors_old_grid_ptr(vectors.size());
    for(unsigned int i = 0; i < vectors.size(); ++i)
    {
      ghosted_vectors[i].reinit(dof_handler->locally_owned_dofs(),
                                locally_relevant_dofs,
                                dof_handler->get_mpi_communicator());
      ghosted_vectors[i].copy_locally_owned_data_from(*vectors[i]);
      if(constraints != nullptr)
        constraints->distribute(ghosted_vectors[i]);
      ghosted_vectors[i].update_ghost_values();
      vectors_old_grid_ptr[i] = &ghosted_vectors[i];
    }

    if(use_cell_wise_transfer)
    {
      handle = get_triangulation().register_data_attach(
        [this](TriaCellIterator const & cell, dealii::CellStatus const status) {
          return pack_cell_values(cell, status);
        },
        false /* returns_variable_size_data */);
    }
    else
    {
      solution_transfer = std::make_shared<dealii::SolutionTransfer<dim, VectorType>>(*dof_handler);
      solution_transfer->prepare_for_coarsening_and_refinement(vectors_old_grid_ptr);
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

    ghosted_vectors.clear();

    if(not use_cell_wise_transfer)
    {
      for(auto * vec : vectors)
        vec->zero_out_ghost_values();
      solution_transfer->interpolate(vectors);
      if(constraints != nullptr)
      {
        for(auto * vec : vectors)
          constraints->distribute(*vec);
      }
      return;
    }

    // Assemble global vectors, averaging shared vertex/edge/face DoFs across
    // adjacent cells and MPI ranks.
    unsigned int const n_vecs = vectors.size();
    std::vector<bool>  has_ghost(n_vecs, false);
    for(unsigned int v = 0; v < n_vecs; ++v)
    {
      has_ghost[v] = vectors[v]->has_ghost_elements();
      vectors[v]->zero_out_ghost_values();
    }

    MPI_Comm const         mpi_comm           = dof_handler->get_mpi_communicator();
    dealii::IndexSet const locally_owned_dofs = dof_handler->locally_owned_dofs();
    dealii::IndexSet const locally_relevant_dofs =
      dealii::DoFTools::extract_locally_relevant_dofs(*dof_handler);

    std::vector<dealii::LinearAlgebra::distributed::Vector<double>> sum_vecs(n_vecs);
    dealii::LinearAlgebra::distributed::Vector<double>              count_vec(locally_owned_dofs,
                                                                 locally_relevant_dofs,
                                                                 mpi_comm);
    for(unsigned int v = 0; v < n_vecs; ++v)
    {
      sum_vecs[v].reinit(locally_owned_dofs, locally_relevant_dofs, mpi_comm);
    }

    get_triangulation().notify_ready_to_unpack(
      handle,
      [&](TriaCellIterator const &                                         cell,
          dealii::CellStatus const                                         status,
          boost::iterator_range<std::vector<char>::const_iterator> const & data) {
        add_cell_values(cell, status, data, sum_vecs, count_vec);
      });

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
  using TriaCellIterator = typename dealii::Triangulation<dim>::cell_iterator;

  dealii::Triangulation<dim> &
  get_triangulation() const
  {
    // Attaching data requires a non-const triangulation.
    return const_cast<dealii::Triangulation<dim> &>(dof_handler->get_triangulation());
  }

  /**
   * Return the DoF values of all vectors on `cell` before the mesh is changed.
   * If the cell is coarsened, the values of the children are restricted.
   */
  std::vector<char>
  pack_cell_values(TriaCellIterator const & cell, dealii::CellStatus const status) const
  {
    dealii::FiniteElement<dim> const & fe     = dof_handler->get_fe();
    unsigned int const                 dpc    = fe.n_dofs_per_cell();
    unsigned int const                 n_vecs = ghosted_vectors.size();

    std::vector<double> values(n_vecs * dpc, 0.0);
    if(status == dealii::CellStatus::children_will_be_coarsened)
      restrict_values_of_children(cell, values);
    else
      read_cell_values(cell, values);

    std::vector<char> data(values.size() * sizeof(double));
    std::memcpy(data.data(), values.data(), data.size());
    return data;
  }

  /**
   * Add the values received for `cell` to all DoFs of the active cell or, if
   * the cell has been refined, to those of its children.
   */
  void
  add_cell_values(TriaCellIterator const &                                          cell,
                  dealii::CellStatus const                                          status,
                  boost::iterator_range<std::vector<char>::const_iterator> const &  data,
                  std::vector<dealii::LinearAlgebra::distributed::Vector<double>> & sum_vecs,
                  dealii::LinearAlgebra::distributed::Vector<double> &              count_vec) const
  {
    dealii::FiniteElement<dim> const & fe     = dof_handler->get_fe();
    unsigned int const                 dpc    = fe.n_dofs_per_cell();
    unsigned int const                 n_vecs = sum_vecs.size();

    std::vector<double> values(n_vecs * dpc);
    AssertThrow(static_cast<std::size_t>(data.size()) == values.size() * sizeof(double),
                dealii::ExcMessage("Received data of unexpected size."));
    std::memcpy(values.data(), &*data.begin(), data.size());

    if(status == dealii::CellStatus::cell_will_be_refined)
    {
      std::vector<double> child_values(n_vecs * dpc);
      for(unsigned int c = 0; c < cell->n_children(); ++c)
      {
        auto const & P_c = fe.get_prolongation_matrix(c, cell->refinement_case());
        for(unsigned int v = 0; v < n_vecs; ++v)
        {
          for(unsigned int i = 0; i < dpc; ++i)
          {
            double val = 0.0;
            for(unsigned int j = 0; j < dpc; ++j)
              val += P_c(i, j) * values[v * dpc + j];
            child_values[v * dpc + i] = val;
          }
        }
        add_values_of_active_cell(cell->child(c), child_values, sum_vecs, count_vec);
      }
    }
    else
    {
      add_values_of_active_cell(cell, values, sum_vecs, count_vec);
    }
  }

  void
  add_values_of_active_cell(
    TriaCellIterator const &                                          tria_cell,
    std::vector<double> const &                                       values,
    std::vector<dealii::LinearAlgebra::distributed::Vector<double>> & sum_vecs,
    dealii::LinearAlgebra::distributed::Vector<double> &              count_vec) const
  {
    unsigned int const                           dpc = dof_handler->get_fe().n_dofs_per_cell();
    std::vector<dealii::types::global_dof_index> dof_indices(dpc);
    get_active_cell(tria_cell)->get_dof_indices(dof_indices);
    std::vector<double> const dof_signs = get_dof_signs(tria_cell);

    for(unsigned int i = 0; i < dpc; ++i)
    {
      count_vec(dof_indices[i]) += 1.0;
      for(unsigned int v = 0; v < sum_vecs.size(); ++v)
        sum_vecs[v](dof_indices[i]) += dof_signs[i] * values[v * dpc + i];
    }
  }

  /**
   * Read the values of an active cell, where the sign changes of H(div)
   * conforming elements are undone.
   */
  void
  read_cell_values(TriaCellIterator const & tria_cell, std::vector<double> & values) const
  {
    unsigned int const                           dpc = dof_handler->get_fe().n_dofs_per_cell();
    std::vector<dealii::types::global_dof_index> dof_indices(dpc);
    get_active_cell(tria_cell)->get_dof_indices(dof_indices);
    std::vector<double> const dof_signs = get_dof_signs(tria_cell);

    for(unsigned int v = 0; v < ghosted_vectors.size(); ++v)
      for(unsigned int i = 0; i < dpc; ++i)
        values[v * dpc + i] =
          dof_signs[i] * static_cast<double>(ghosted_vectors[v](dof_indices[i]));
  }

  typename dealii::DoFHandler<dim>::cell_iterator
  get_active_cell(TriaCellIterator const & cell) const
  {
    return typename dealii::DoFHandler<dim>::cell_iterator(*cell, &*dof_handler);
  }

  std::vector<double>
  get_dof_signs(TriaCellIterator const & cell) const
  {
    std::vector<double> dof_signs(dof_handler->get_fe().n_dofs_per_cell(), 1.0);
    if(needs_dof_sign_changes(dof_handler->get_fe()))
      dealii::FETools::get_dof_sign_changes(dof_handler->get_fe(), cell, dof_signs);
    return dof_signs;
  }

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

  /**
   * Restrict the values of the active children to `cell`. DoFs that are not
   * additive are averaged over all children contributing to them.
   */
  void
  restrict_values_of_children(TriaCellIterator const & cell, std::vector<double> & values) const
  {
    dealii::FiniteElement<dim> const & fe             = dof_handler->get_fe();
    unsigned int const                 dpc            = fe.n_dofs_per_cell();
    unsigned int const                 n_vecs         = ghosted_vectors.size();
    std::vector<bool> const            additive_flags = compute_additive_restriction_flags(fe);

    std::vector<unsigned int> non_additive_counts(dpc, 0);
    std::vector<double>       child_values(n_vecs * dpc);
    for(unsigned int c = 0; c < cell->n_children(); ++c)
    {
      read_cell_values(cell->child(c), child_values);
      auto const & R_c = fe.get_restriction_matrix(c, cell->refinement_case());

      for(unsigned int i = 0; i < dpc; ++i)
      {
        bool contributes = additive_flags[i];
        for(unsigned int j = 0; j < dpc and not contributes; ++j)
          contributes = std::abs(R_c(i, j)) > 1.e-13;
        if(not contributes)
          continue;

        ++non_additive_counts[i];
        for(unsigned int v = 0; v < n_vecs; ++v)
          for(unsigned int j = 0; j < dpc; ++j)
            values[v * dpc + i] += R_c(i, j) * child_values[v * dpc + j];
      }
    }

    for(unsigned int i = 0; i < dpc; ++i)
      if(not additive_flags[i] and non_additive_counts[i] > 1)
        for(unsigned int v = 0; v < n_vecs; ++v)
          values[v * dpc + i] /= static_cast<double>(non_additive_counts[i]);
  }

  dealii::ObserverPointer<dealii::DoFHandler<dim> const> dof_handler;

  std::shared_ptr<dealii::SolutionTransfer<dim, VectorType>> solution_transfer;
  std::vector<VectorType>                                    ghosted_vectors;

  bool         use_cell_wise_transfer = false;
  unsigned int n_prepared_vectors     = 0;
  unsigned int handle                 = dealii::numbers::invalid_unsigned_int;
};

} // namespace ExaDG

#endif /* EXADG_OPERATORS_SOLUTION_TRANSFER_H_ */
