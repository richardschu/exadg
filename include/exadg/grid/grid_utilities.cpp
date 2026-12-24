/*  ______________________________________________________________________
 *
 *  ExaDG - High-Order Discontinuous Galerkin for the Exa-Scale
 *
 *  Copyright (C) 2021 by the ExaDG authors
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

// C/C++
#include <numeric>

// deal.II
#include <deal.II/base/mpi.h>
#include <deal.II/distributed/fully_distributed_tria.h>
#include <deal.II/distributed/repartitioning_policy_tools.h>
#include <deal.II/distributed/tria.h>
#include <deal.II/fe/fe_simplex_p.h>
#include <deal.II/fe/mapping_fe.h>
#include <deal.II/fe/mapping_q.h>
#include <deal.II/grid/grid_in.h>
#include <deal.II/grid/tria_description.h>
#include <deal.II/lac/dynamic_sparsity_pattern.h>
#include <deal.II/lac/sparsity_pattern.h>
#include <deal.II/lac/sparsity_tools.h>
#include <deal.II/multigrid/mg_transfer_global_coarsening.h>

// ExaDG
#include <exadg/grid/balanced_granularity_partition_policy.h>
#include <exadg/grid/grid_utilities.h>
#include <exadg/grid/mapping_mixed.h>
#include <exadg/operators/finite_element.h>

namespace ExaDG
{
namespace GridUtilities
{
namespace
{
template<int dim>
void
copy_attached_manifolds(dealii::Triangulation<dim> const & src, dealii::Triangulation<dim> & dst)
{
  for(auto const id : src.get_manifold_ids())
  {
    if(id != dealii::numbers::flat_manifold_id)
      dst.set_manifold(id, src.get_manifold(id));
  }
}

template<int dim>
void
partition_serial_triangulation_deterministic(dealii::Triangulation<dim> & tria_serial,
                                             MPI_Comm const               mpi_comm,
                                             GridData const &             data,
                                             bool const                   construct_mg_hierarchy)
{
  unsigned int const n_procs = dealii::Utilities::MPI::n_mpi_processes(mpi_comm);
  unsigned int const rank    = dealii::Utilities::MPI::this_mpi_process(mpi_comm);

  if(data.partitioning_type == PartitioningType::Metis)
  {
    std::vector<unsigned int> subdomain_ids(tria_serial.n_active_cells(), 0);
    if(rank == 0)
    {
      dealii::GridTools::partition_triangulation(n_procs, tria_serial);
      unsigned int k = 0;
      for(auto const & cell : tria_serial.active_cell_iterators())
        subdomain_ids[k++] = cell->subdomain_id();
    }
    subdomain_ids = dealii::Utilities::MPI::broadcast(mpi_comm, subdomain_ids, 0);
    if(rank != 0)
    {
      unsigned int k = 0;
      for(auto & cell : tria_serial.active_cell_iterators())
        cell->set_subdomain_id(subdomain_ids[k++]);
    }
  }
  else if(data.partitioning_type == PartitioningType::z_order)
  {
    dealii::GridTools::partition_triangulation_zorder(n_procs, tria_serial);
  }
  else
  {
    AssertThrow(false, dealii::ExcNotImplemented());
  }

  if(construct_mg_hierarchy)
    dealii::GridTools::partition_multigrid_levels(tria_serial);
}

/**
 * Deleter of a fully distributed triangulation that keeps its partition policy
 * alive, since the triangulation only stores a pointer to the policy.
 */
template<int dim>
struct DeleterKeepingPartitionPolicy
{
  void
  operator()(dealii::Triangulation<dim> * triangulation) const
  {
    delete triangulation;
  }

  std::shared_ptr<dealii::RepartitioningPolicyTools::Base<dim> const> policy;
};

template<int dim>
void
build_fully_distributed_from_serial(
  dealii::Triangulation<dim> &                  tria_serial,
  std::shared_ptr<dealii::Triangulation<dim>> & triangulation,
  MPI_Comm const                                mpi_comm,
  GridData const &                              data,
  bool const                                    construct_multigrid_hierarchy,
  std::shared_ptr<dealii::RepartitioningPolicyTools::Base<dim> const> * partition_policy)
{
  // Partition policy for adaptive mesh refinement: the coarse cells are
  // ordered by METIS once, the Hilbert curve is used otherwise.
  std::shared_ptr<dealii::RepartitioningPolicyTools::Base<dim> const> policy;
  if(partition_policy != nullptr)
  {
    if(data.partitioning_type == PartitioningType::Metis)
    {
      std::vector<unsigned int> positions;
      if(dealii::Utilities::MPI::this_mpi_process(mpi_comm) == 0)
        positions = compute_coarse_cell_positions_by_bisection(tria_serial);
      positions = dealii::Utilities::MPI::broadcast(mpi_comm, positions, 0);
      policy    = std::make_shared<dealii::RepartitioningPolicyTools::SpaceFillingCurvePolicy<dim>>(
        std::move(positions));
    }
    else
    {
      policy = std::make_shared<dealii::RepartitioningPolicyTools::SpaceFillingCurvePolicy<dim>>();
    }
  }

  partition_serial_triangulation_deterministic(tria_serial,
                                               mpi_comm,
                                               data,
                                               construct_multigrid_hierarchy);

  typename dealii::TriangulationDescription::Settings settings =
    construct_multigrid_hierarchy ?
      dealii::TriangulationDescription::construct_multigrid_hierarchy :
      dealii::TriangulationDescription::default_setting;

  auto const description =
    dealii::TriangulationDescription::Utilities::create_description_from_triangulation(tria_serial,
                                                                                       mpi_comm,
                                                                                       settings);

  if(triangulation.get() == nullptr)
  {
    if(policy)
      triangulation = std::shared_ptr<dealii::Triangulation<dim>>(
        new dealii::parallel::fullydistributed::Triangulation<dim>(mpi_comm),
        DeleterKeepingPartitionPolicy<dim>());
    else
      triangulation =
        std::make_shared<dealii::parallel::fullydistributed::Triangulation<dim>>(mpi_comm);
  }
  else
    triangulation->clear();

  triangulation->create_triangulation(description);
  copy_attached_manifolds(tria_serial, *triangulation);

  if(partition_policy != nullptr)
  {
    // A triangulation not created here keeps the default policy, since the
    // lifetime of the policy cannot be tied to it.
    auto * const deleter = std::get_deleter<DeleterKeepingPartitionPolicy<dim>>(triangulation);
    if(deleter == nullptr)
      policy.reset();
    else
    {
      dynamic_cast<dealii::parallel::fullydistributed::Triangulation<dim> &>(*triangulation)
        .set_partitioner(*policy, settings);
      deleter->policy = policy;
    }
    *partition_policy = policy;
  }
}
} // namespace
template<int dim>
void
create_mapping(std::shared_ptr<dealii::Mapping<dim>> & mapping,
               ElementType const &                     element_type,
               unsigned int const &                    mapping_degree)
{
  if(element_type == ElementType::Hypercube)
  {
    mapping = std::make_shared<dealii::MappingQ<dim>>(mapping_degree);
  }
  else if(element_type == ElementType::Simplex)
  {
    mapping = std::make_shared<dealii::MappingFE<dim>>(dealii::FE_SimplexP<dim>(mapping_degree));
  }
  else if(element_type == ElementType::Mixed)
  {
    // dealii::MappingFE is also used for hypercube cells, since dealii::MappingQ
    // might describe a different geometry on faces shared with other cells.
    std::shared_ptr<dealii::hp::FECollection<dim>> const fe =
      create_finite_element<dim>(element_type, false /* is_dg */, 1, mapping_degree);

    std::vector<std::shared_ptr<dealii::Mapping<dim> const>> mappings;
    for(unsigned int i = 0; i < fe->size(); ++i)
      mappings.push_back(std::make_shared<dealii::MappingFE<dim>>((*fe)[i].base_element(0)));

    mapping = std::make_shared<MixedMapping<dim>>(mappings);
  }
  else
  {
    AssertThrow(false, dealii::ExcMessage("Invalid parameter element_type."));
  }
}


template<int dim, typename Number>
void
create_mapping_with_multigrid(std::shared_ptr<dealii::Mapping<dim>> &           mapping,
                              std::shared_ptr<MultigridMappings<dim, Number>> & multigrid_mappings,
                              ElementType const &                               element_type,
                              unsigned int const &                              mapping_degree_fine,
                              unsigned int const & mapping_degree_coarse,
                              bool const           involves_h_multigrid)
{
  // create fine mapping
  create_mapping(mapping, element_type, mapping_degree_fine);

  // create coarse mappings if needed
  std::shared_ptr<dealii::Mapping<dim>> coarse_mapping;
  if(involves_h_multigrid and (mapping_degree_coarse != mapping_degree_fine))
  {
    create_mapping(coarse_mapping, element_type, mapping_degree_coarse);
  }
  multigrid_mappings = std::make_shared<MultigridMappings<dim, Number>>(mapping, coarse_mapping);
}


template<int dim>
std::vector<dealii::GridTools::PeriodicFacePair<typename dealii::DoFHandler<dim>::cell_iterator>>
transform_periodic_face_pairs_to_dof_cell_iterator(
  std::vector<dealii::GridTools::PeriodicFacePair<
    typename dealii::Triangulation<dim>::cell_iterator>> const & periodic_faces,
  dealii::DoFHandler<dim> const &                                dof_handler)
{
  typedef typename std::vector<
    dealii::GridTools::PeriodicFacePair<typename dealii::DoFHandler<dim>::cell_iterator>>
    PeriodicFacesDoF;

  PeriodicFacesDoF periodic_faces_dof;

  for(auto it : periodic_faces)
  {
    dealii::GridTools::PeriodicFacePair<typename dealii::DoFHandler<dim>::cell_iterator>
      face_pair_dof_hander;

    // The cells of the face pairs may be refined (coarse-grid face pairs), so we create level
    // iterators instead of active ones. The face pairs may belong to a finer triangulation with
    // the same coarse cells than the one of the DoFHandler (coarse triangulations of multigrid).
    for(unsigned int i = 0; i < 2; ++i)
    {
      AssertThrow(it.cell[i]->level() == 0 or
                    &it.cell[i]->get_triangulation() == &dof_handler.get_triangulation(),
                  dealii::ExcMessage("The periodic face pairs need to consist of coarse cells."));

      face_pair_dof_hander.cell[i] = typename dealii::DoFHandler<dim>::cell_iterator(
        &dof_handler.get_triangulation(), it.cell[i]->level(), it.cell[i]->index(), &dof_handler);
    }

    face_pair_dof_hander.face_idx[0] = it.face_idx[0];
    face_pair_dof_hander.face_idx[1] = it.face_idx[1];

    face_pair_dof_hander.orientation = it.orientation;
    face_pair_dof_hander.matrix      = it.matrix;

    periodic_faces_dof.push_back(face_pair_dof_hander);
  }

  return periodic_faces_dof;
}


template<int dim>
void
create_triangulation(
  std::shared_ptr<dealii::Triangulation<dim>> &                  triangulation,
  PeriodicFacePairs<dim> &                                       periodic_face_pairs,
  MPI_Comm const &                                               mpi_comm,
  GridData const &                                               data,
  bool const                                                     construct_multigrid_hierarchy,
  std::function<void(dealii::Triangulation<dim> &,
                     PeriodicFacePairs<dim> &,
                     unsigned int const,
                     std::vector<unsigned int> const &)> const & lambda_create_triangulation,
  unsigned int const                                             global_refinements,
  std::vector<unsigned int> const &                              vector_local_refinements,
  std::shared_ptr<dealii::RepartitioningPolicyTools::Base<dim> const> * partition_policy)
{
  if(partition_policy != nullptr)
    partition_policy->reset();

  if(vector_local_refinements.size() != 0)
  {
    AssertThrow(
      data.element_type == ElementType::Hypercube,
      dealii::ExcMessage(
        "Local refinements are currently only supported for meshes composed of hypercube elements."));
  }

  // The mesh used for a simulation should not depend on the preconditioner used
  // to solve the problem (like whether multigrid is used or not). Hence, we
  // always enforce the 2:1 level balance at vertices for
  // ElementType::Hypercube. Simplex meshes only have hanging nodes with
  // adaptive mesh refinement, which is balanced by the fully distributed
  // triangulation.
  auto mesh_smoothing = dealii::Triangulation<dim>::none;
  if(data.element_type == ElementType::Hypercube)
  {
    mesh_smoothing = dealii::Triangulation<dim>::limit_level_difference_at_vertices;
  }

  if(data.triangulation_type == TriangulationType::Serial)
  {
    AssertDimension(dealii::Utilities::MPI::n_mpi_processes(mpi_comm), 1);
    triangulation = std::make_shared<dealii::Triangulation<dim>>(mesh_smoothing);

    lambda_create_triangulation(*triangulation,
                                periodic_face_pairs,
                                global_refinements,
                                vector_local_refinements);
  }
  else if(data.triangulation_type == TriangulationType::Distributed)
  {
    AssertThrow(data.element_type != ElementType::Mixed,
                dealii::ExcMessage("TriangulationType::Distributed is based on p4est, which only "
                                   "supports hypercube cells. Use "
                                   "TriangulationType::FullyDistributed for mixed meshes."));

    typename dealii::parallel::distributed::Triangulation<dim>::Settings distributed_settings =
      dealii::parallel::distributed::Triangulation<dim>::default_setting;

    if(construct_multigrid_hierarchy)
    {
      distributed_settings =
        dealii::parallel::distributed::Triangulation<dim>::construct_multigrid_hierarchy;
    }

    triangulation =
      std::make_shared<dealii::parallel::distributed::Triangulation<dim>>(mpi_comm,
                                                                          mesh_smoothing,
                                                                          distributed_settings);

    lambda_create_triangulation(*triangulation,
                                periodic_face_pairs,
                                global_refinements,
                                vector_local_refinements);
  }
  else if(data.triangulation_type == TriangulationType::FullyDistributed)
  {
    auto tria_serial = std::make_shared<dealii::Triangulation<dim>>(mesh_smoothing);
    lambda_create_triangulation(*tria_serial,
                                periodic_face_pairs,
                                global_refinements,
                                vector_local_refinements);

    build_fully_distributed_from_serial(
      *tria_serial, triangulation, mpi_comm, data, construct_multigrid_hierarchy, partition_policy);

    // Locally refined simplex meshes provided by the user might not be
    // balanced.
    if(data.element_type == ElementType::Simplex and triangulation->has_hanging_nodes())
    {
      if(triangulation->prepare_coarsening_and_refinement())
        triangulation->execute_coarsening_and_refinement();
    }
  }
  else
  {
    AssertThrow(false, dealii::ExcMessage("Invalid parameter triangulation_type."));
  }
}


template<int dim>
std::vector<unsigned int>
compute_coarse_cell_positions_by_bisection(dealii::Triangulation<dim> const & tria)
{
  unsigned int const n_coarse_cells = tria.n_cells(0);

  // weights: number of active descendants
  std::vector<unsigned int> weights(n_coarse_cells, 0);
  for(auto const & cell : tria.active_cell_iterators())
  {
    auto coarse_cell = typename dealii::Triangulation<dim>::cell_iterator(cell);
    while(coarse_cell->level() > 0)
      coarse_cell = coarse_cell->parent();
    ++weights[coarse_cell->index()];
  }

  // Bisect the graph of face neighbors recursively, the coarse cells of the
  // first half come first. Index of a coarse cell within the current part:
  std::vector<unsigned int> local_index(n_coarse_cells, dealii::numbers::invalid_unsigned_int);
  std::vector<unsigned int> order;
  order.reserve(n_coarse_cells);

  std::function<void(std::vector<unsigned int> const &)> bisect =
    [&](std::vector<unsigned int> const & part) {
      if(part.size() <= 8)
      {
        order.insert(order.end(), part.begin(), part.end());
        return;
      }

      for(unsigned int i = 0; i < part.size(); ++i)
        local_index[part[i]] = i;
      dealii::DynamicSparsityPattern dsp(part.size(), part.size());
      for(unsigned int i = 0; i < part.size(); ++i)
      {
        typename dealii::Triangulation<dim>::cell_iterator const cell(&tria, 0, part[i]);
        for(unsigned int const f : cell->face_indices())
          if(not cell->at_boundary(f))
          {
            unsigned int const j = local_index[cell->neighbor_index(f)];
            if(j != dealii::numbers::invalid_unsigned_int)
              dsp.add(i, j);
          }
      }
      for(unsigned int const c : part)
        local_index[c] = dealii::numbers::invalid_unsigned_int;
      dealii::SparsityPattern sparsity;
      sparsity.copy_from(dsp);

      std::vector<unsigned int> part_weights(part.size()), half(part.size());
      for(unsigned int i = 0; i < part.size(); ++i)
        part_weights[i] = weights[part[i]];
      dealii::SparsityTools::partition(sparsity, part_weights, 2, half);

      std::vector<unsigned int> first, second;
      for(unsigned int i = 0; i < part.size(); ++i)
        (half[i] == 0 ? first : second).push_back(part[i]);
      if(first.empty() or second.empty())
      {
        order.insert(order.end(), part.begin(), part.end());
        return;
      }
      bisect(first);
      bisect(second);
    };

  std::vector<unsigned int> all(n_coarse_cells);
  std::iota(all.begin(), all.end(), 0);
  bisect(all);

  std::vector<unsigned int> positions(n_coarse_cells);
  for(unsigned int i = 0; i < n_coarse_cells; ++i)
    positions[order[i]] = i;
  return positions;
}


template<int dim>
void
remove_manifolds(dealii::Triangulation<dim> & tria)
{
  tria.reset_all_manifolds();
  for(auto const & cell : tria.cell_iterators())
    cell->set_all_manifold_ids(dealii::numbers::flat_manifold_id);
}


template<int dim>
void
create_coarse_triangulations_automatically_from_fine_triangulation(
  dealii::Triangulation<dim> const &                               fine_triangulation,
  PeriodicFacePairs<dim> const &                                   fine_periodic_face_pairs,
  std::vector<std::shared_ptr<dealii::Triangulation<dim> const>> & coarse_triangulations_const,
  std::vector<PeriodicFacePairs<dim>> &                            coarse_periodic_face_pairs,
  GridData const &                                                 data,
  dealii::RepartitioningPolicyTools::Base<dim> const *             partition_policy)
{
  if(data.triangulation_type == TriangulationType::Serial)
  {
    coarse_triangulations_const =
      dealii::MGTransferGlobalCoarseningTools::create_geometric_coarsening_sequence(
        fine_triangulation);
  }
  else if(data.triangulation_type == TriangulationType::Distributed)
  {
    AssertThrow(
      fine_triangulation.all_reference_cells_are_hyper_cube(),
      dealii::ExcMessage(
        "dealii::parallel::distributed::Triangulation does not support simplicial elements."));

    coarse_triangulations_const =
      dealii::MGTransferGlobalCoarseningTools::create_geometric_coarsening_sequence(
        fine_triangulation,
        BalancedGranularityPartitionPolicy<dim>(
          dealii::Utilities::MPI::n_mpi_processes(fine_triangulation.get_mpi_communicator())));
  }
  else if(data.triangulation_type == TriangulationType::FullyDistributed)
  {
    if(partition_policy != nullptr)
      coarse_triangulations_const =
        dealii::MGTransferGlobalCoarseningTools::create_geometric_coarsening_sequence(
          fine_triangulation, *partition_policy);
    else
      coarse_triangulations_const =
        dealii::MGTransferGlobalCoarseningTools::create_geometric_coarsening_sequence(
          fine_triangulation, dealii::RepartitioningPolicyTools::SpaceFillingCurvePolicy<dim>());
  }
  else
  {
    AssertThrow(false, dealii::ExcMessage("Invalid parameter triangulation_type."));
  }

  // deal.II adds the fine triangulation as the last entry of the vector.
  // According to our convention in ExaDG, we only include the triangulations
  // coarser than the fine level. Hence, we remove the last entry of the vector.
  coarse_triangulations_const.pop_back();

  coarse_periodic_face_pairs.resize(coarse_triangulations_const.size());
  for(unsigned int level = 0; level < coarse_periodic_face_pairs.size(); ++level)
  {
    coarse_periodic_face_pairs[level] = fine_periodic_face_pairs;
  }
}


template<int dim>
void
create_coarse_triangulations_for_fully_distributed_triangulation(
  dealii::Triangulation<dim> const &                               fine_triangulation,
  std::vector<std::shared_ptr<dealii::Triangulation<dim> const>> & coarse_triangulations_const,
  std::vector<PeriodicFacePairs<dim>> &                            coarse_periodic_face_pairs,
  GridData const &                                                 data,
  std::function<void(dealii::Triangulation<dim> &,
                     PeriodicFacePairs<dim> &,
                     unsigned int const,
                     std::vector<unsigned int> const &)> const &   lambda_create_triangulation,
  std::vector<unsigned int> const                                  vector_local_refinements)
{
  // In case of a fully distributed triangulation, deal.II cannot automatically
  // generate the coarse triangulations. Create the coarse traingulations using
  // the lambda function and the vector of local refinements.
  AssertThrow(data.triangulation_type == TriangulationType::FullyDistributed,
              dealii::ExcMessage("Invalid parameter triangulation_type."));

  if(fine_triangulation.n_global_levels() >= 2)
  {
    // Resize the empty coarse_triangulations and coarse_periodic_face_pairs
    // vectors.
    std::vector<std::shared_ptr<dealii::Triangulation<dim>>> coarse_triangulations =
      std::vector<std::shared_ptr<dealii::Triangulation<dim>>>(
        fine_triangulation.n_global_levels() - 1);

    coarse_periodic_face_pairs = std::vector<PeriodicFacePairs<dim>>(coarse_triangulations.size());

    // Start one level below the fine triangulation.
    unsigned int              level        = fine_triangulation.n_global_levels() - 2;
    std::vector<unsigned int> refine_local = vector_local_refinements;

    // Undo global refinements.
    if(data.n_refine_global >= 1)
    {
      unsigned int const n_refine_global_start = (unsigned int)(data.n_refine_global - 1);
      for(int refine_global = n_refine_global_start; refine_global >= 0; --refine_global)
      {
        GridUtilities::create_triangulation<dim>(coarse_triangulations[level],
                                                 coarse_periodic_face_pairs[level],
                                                 fine_triangulation.get_mpi_communicator(),
                                                 data,
                                                 false /*construct_multigrid_hierarchy */,
                                                 lambda_create_triangulation,
                                                 refine_global,
                                                 refine_local);

        if(level > 0)
        {
          level--;
        }
      }
    }

    // Undo local refinements.
    if(refine_local.size() > 0)
    {
      while(*std::max_element(refine_local.begin(), refine_local.end()) != 0)
      {
        for(size_t material_id = 0; material_id < refine_local.size(); material_id++)
        {
          if(refine_local[material_id] > 0)
          {
            refine_local[material_id]--;
          }
        }

        GridUtilities::create_triangulation<dim>(coarse_triangulations[level],
                                                 coarse_periodic_face_pairs[level],
                                                 fine_triangulation.get_mpi_communicator(),
                                                 data,
                                                 false /*construct_multigrid_hierarchy */,
                                                 lambda_create_triangulation,
                                                 0 /*refine_global*/,
                                                 refine_local);

        if(level > 0)
        {
          level--;
        }
      }
    }

    AssertThrow(
      level == 0,
      dealii::ExcMessage(
        "There occurred a logical error when creating the geometric coarsening sequence."));

    coarse_triangulations_const.assign(coarse_triangulations.begin(), coarse_triangulations.end());
  }
}


template<int dim>
void
create_coarse_triangulations(
  dealii::Triangulation<dim> const &                               fine_triangulation,
  PeriodicFacePairs<dim> const &                                   fine_periodic_face_pairs,
  std::vector<std::shared_ptr<dealii::Triangulation<dim> const>> & coarse_triangulations_const,
  std::vector<PeriodicFacePairs<dim>> &                            coarse_periodic_face_pairs,
  GridData const &                                                 data,
  std::function<void(dealii::Triangulation<dim> &,
                     PeriodicFacePairs<dim> &,
                     unsigned int const,
                     std::vector<unsigned int> const &)> const &   lambda_create_triangulation,
  std::vector<unsigned int> const                                  vector_local_refinements)
{
  // In case of a serial or distributed triangulation, deal.II can automatically
  // generate the coarse triangulations, otherwise, the coarse triangulations
  // have to be explicitily created using the provided lambda function and the
  // vector of local refinements.
  if(data.triangulation_type == TriangulationType::Serial or
     data.triangulation_type == TriangulationType::Distributed)
  {
    create_coarse_triangulations_automatically_from_fine_triangulation(fine_triangulation,
                                                                       fine_periodic_face_pairs,
                                                                       coarse_triangulations_const,
                                                                       coarse_periodic_face_pairs,
                                                                       data);
  }
  else if(data.triangulation_type == TriangulationType::FullyDistributed)
  {
    create_coarse_triangulations_for_fully_distributed_triangulation(fine_triangulation,
                                                                     coarse_triangulations_const,
                                                                     coarse_periodic_face_pairs,
                                                                     data,
                                                                     lambda_create_triangulation,
                                                                     vector_local_refinements);
  }
  else
  {
    AssertThrow(false, dealii::ExcMessage("Invalid parameter triangulation_type."));
  }
}


template<int dim>
void
create_triangulation(
  Grid<dim> &                                                    grid,
  MPI_Comm const &                                               mpi_comm,
  GridData const &                                               data,
  std::function<void(dealii::Triangulation<dim> &,
                     PeriodicFacePairs<dim> &,
                     unsigned int const,
                     std::vector<unsigned int> const &)> const & lambda_create_triangulation,
  std::vector<unsigned int> const                                vector_local_refinements)
{
  GridUtilities::create_triangulation(grid.triangulation,
                                      grid.periodic_face_pairs,
                                      mpi_comm,
                                      data,
                                      false /*construct_multigrid_hierarchy */,
                                      lambda_create_triangulation,
                                      data.n_refine_global,
                                      vector_local_refinements,
                                      &grid.partition_policy);
}


template<int dim>
void
create_triangulation_with_multigrid(
  Grid<dim> &                                                    grid,
  MPI_Comm const &                                               mpi_comm,
  GridData const &                                               data,
  bool const                                                     involves_h_multigrid,
  std::function<void(dealii::Triangulation<dim> &,
                     PeriodicFacePairs<dim> &,
                     unsigned int const,
                     std::vector<unsigned int> const &)> const & lambda_create_triangulation,
  std::vector<unsigned int> const                                vector_local_refinements)
{
  if(involves_h_multigrid)
  {
    // Make sure that we create coarse triangulations in case of simplex and
    // mixed meshes.
    if(data.element_type != ElementType::Hypercube)
    {
      AssertThrow(data.create_coarse_triangulations == true,
                  dealii::ExcMessage(
                    "You need to set GridData::create_coarse_triangulations = true "
                    "in order to use h-multigrid for simplex or mixed meshes."));
    }

    // create fine triangulation
    GridUtilities::create_triangulation(grid.triangulation,
                                        grid.periodic_face_pairs,
                                        mpi_comm,
                                        data,
                                        not data.create_coarse_triangulations,
                                        lambda_create_triangulation,
                                        data.n_refine_global,
                                        vector_local_refinements,
                                        &grid.partition_policy);

    // Make sure that we create coarse triangulations in case of meshes with
    // hanging nodes.
    if(grid.triangulation->has_hanging_nodes())
    {
      AssertThrow(data.create_coarse_triangulations == true,
                  dealii::ExcMessage(
                    "You need to set GridData::create_coarse_triangulations = true "
                    "in order to use h-multigrid for meshes with hanging nodes."));
    }

    // create coarse triangulations
    if(data.create_coarse_triangulations)
    {
      if(data.element_type == ElementType::Simplex and grid.triangulation->has_hanging_nodes())
      {
        GridUtilities::create_coarse_triangulations_after_coarsening_and_refinement(
          grid, data, true /* amr_preserves_boundary_cells */);
      }
      else
      {
        GridUtilities::create_coarse_triangulations(*grid.triangulation,
                                                    grid.periodic_face_pairs,
                                                    grid.coarse_triangulations,
                                                    grid.coarse_periodic_face_pairs,
                                                    data,
                                                    lambda_create_triangulation,
                                                    vector_local_refinements);
      }
    }
  }
  else
  {
    // If no h-multigrid is involved, simply re-direct to the other function
    // that creates the fine triangulation only.
    GridUtilities::create_triangulation<dim>(
      grid, mpi_comm, data, lambda_create_triangulation, vector_local_refinements);
  }
}


template<int dim>
void
create_coarse_triangulations_after_coarsening_and_refinement(
  dealii::Triangulation<dim> const &                               fine_triangulation,
  PeriodicFacePairs<dim> const &                                   fine_periodic_face_pairs,
  std::vector<std::shared_ptr<dealii::Triangulation<dim> const>> & coarse_triangulations_const,
  std::vector<PeriodicFacePairs<dim>> &                            coarse_periodic_face_pairs,
  GridData const &                                                 data,
  bool const                                                       amr_preserves_boundary_cells,
  dealii::RepartitioningPolicyTools::Base<dim> const *             partition_policy)
{
  // Update periodic face pairs if existent.
  if(fine_periodic_face_pairs.size() > 0)
  {
    AssertThrow(amr_preserves_boundary_cells,
                dealii::ExcMessage("Combination of adaptive mesh refinement and periodic face pairs"
                                   " requires boundary cells to be preserved."));
  }

  create_coarse_triangulations_automatically_from_fine_triangulation(fine_triangulation,
                                                                     fine_periodic_face_pairs,
                                                                     coarse_triangulations_const,
                                                                     coarse_periodic_face_pairs,
                                                                     data,
                                                                     partition_policy);
}


template<int dim>
void
create_coarse_triangulations_after_coarsening_and_refinement(
  Grid<dim> &      grid,
  GridData const & data,
  bool const       amr_preserves_boundary_cells)
{
  create_coarse_triangulations_after_coarsening_and_refinement(*grid.triangulation,
                                                               grid.periodic_face_pairs,
                                                               grid.coarse_triangulations,
                                                               grid.coarse_periodic_face_pairs,
                                                               data,
                                                               amr_preserves_boundary_cells,
                                                               grid.partition_policy.get());
}


template<int dim>
void
execute_coarsening_and_refinement(Grid<dim> &      grid,
                                  GridData const & data,
                                  bool const       involves_h_multigrid,
                                  bool const       amr_preserves_boundary_cells)
{
  // The fully distributed triangulation is created anew from its description,
  // which does not contain the periodic faces.
  AssertThrow(grid.periodic_face_pairs.empty() or
                dynamic_cast<dealii::parallel::fullydistributed::Triangulation<dim> const *>(
                  grid.triangulation.get()) == nullptr,
              dealii::ExcMessage("Periodic boundaries are not supported with adaptive mesh "
                                 "refinement on a FullyDistributed triangulation."));

  AssertThrow(data.element_type != ElementType::Mixed,
              dealii::ExcMessage("Adaptive mesh refinement is not supported for mixed meshes."));

  grid.triangulation->prepare_coarsening_and_refinement();

  grid.notify_prepare_coarsening_and_refinement();

  grid.triangulation->execute_coarsening_and_refinement();

  if(involves_h_multigrid and data.create_coarse_triangulations)
  {
    create_coarse_triangulations_after_coarsening_and_refinement(grid,
                                                                 data,
                                                                 amr_preserves_boundary_cells);
  }

  grid.notify_interpolate_after_coarsening_and_refinement();
}


template<int dim>
void
read_external_triangulation(dealii::Triangulation<dim, dim> & tria, GridData const & data)
{
  AssertThrow(not data.file_name.empty(),
              dealii::ExcMessage(
                "You are trying to read a grid file, but the string, which is supposed to contain"
                " the file name, is empty."));

  dealii::GridIn<dim> grid_in;

  grid_in.attach_triangulation(tria);

  // find the file extension from the file name
  std::string extension = data.file_name.substr(data.file_name.find_last_of('.') + 1);

  AssertThrow(not extension.empty(),
              dealii::ExcMessage("You are trying to read a grid file, but the file extension is"
                                 " empty."));

  // decide the file format
  typename dealii::GridIn<dim>::Format format;
  if(extension == "e" || extension == "exo")
    format = dealii::GridIn<dim>::Format::exodusii;
  else
    format = grid_in.parse_format(extension);

  // TODO: check if the exodusIIData is needed
  // typename dealii::GridIn<dim>::ExodusIIData exodusIIData;

  grid_in.read(data.file_name, format);

  AssertThrow(get_element_type(tria) == data.element_type,
              dealii::ExcMessage("You are trying to read a grid file, but the element type of the"
                                 " external grid file and the element type specified in GridData"
                                 " don't match. Most likely, you forgot to change the element_type"
                                 " parameter of GridData to the desired element type."));
}


template void
create_mapping<2>(std::shared_ptr<dealii::Mapping<2>> & mapping,
                  ElementType const &                   element_type,
                  unsigned int const &                  mapping_degree);

template void
create_mapping<3>(std::shared_ptr<dealii::Mapping<3>> & mapping,
                  ElementType const &                   element_type,
                  unsigned int const &                  mapping_degree);

template void
create_mapping_with_multigrid<2, float>(
  std::shared_ptr<dealii::Mapping<2>> &          mapping,
  std::shared_ptr<MultigridMappings<2, float>> & multigrid_mappings,
  ElementType const &                            element_type,
  unsigned int const &                           mapping_degree_fine,
  unsigned int const &                           mapping_degree_coarse,
  bool const                                     involves_h_multigrid);

template void
create_mapping_with_multigrid<2, double>(
  std::shared_ptr<dealii::Mapping<2>> &           mapping,
  std::shared_ptr<MultigridMappings<2, double>> & multigrid_mappings,
  ElementType const &                             element_type,
  unsigned int const &                            mapping_degree_fine,
  unsigned int const &                            mapping_degree_coarse,
  bool const                                      involves_h_multigrid);

template void
create_mapping_with_multigrid<3, float>(
  std::shared_ptr<dealii::Mapping<3>> &          mapping,
  std::shared_ptr<MultigridMappings<3, float>> & multigrid_mappings,
  ElementType const &                            element_type,
  unsigned int const &                           mapping_degree_fine,
  unsigned int const &                           mapping_degree_coarse,
  bool const                                     involves_h_multigrid);

template void
create_mapping_with_multigrid<3, double>(
  std::shared_ptr<dealii::Mapping<3>> &           mapping,
  std::shared_ptr<MultigridMappings<3, double>> & multigrid_mappings,
  ElementType const &                             element_type,
  unsigned int const &                            mapping_degree_fine,
  unsigned int const &                            mapping_degree_coarse,
  bool const                                      involves_h_multigrid);

template std::vector<
  dealii::GridTools::PeriodicFacePair<typename dealii::DoFHandler<2>::cell_iterator>>
transform_periodic_face_pairs_to_dof_cell_iterator<2>(
  std::vector<dealii::GridTools::PeriodicFacePair<
    typename dealii::Triangulation<2>::cell_iterator>> const & periodic_faces,
  dealii::DoFHandler<2> const &                                dof_handler);

template std::vector<
  dealii::GridTools::PeriodicFacePair<typename dealii::DoFHandler<3>::cell_iterator>>
transform_periodic_face_pairs_to_dof_cell_iterator<3>(
  std::vector<dealii::GridTools::PeriodicFacePair<
    typename dealii::Triangulation<3>::cell_iterator>> const & periodic_faces,
  dealii::DoFHandler<3> const &                                dof_handler);

template void
create_triangulation<2>(
  std::shared_ptr<dealii::Triangulation<2>> &                         triangulation,
  PeriodicFacePairs<2> &                                              periodic_face_pairs,
  MPI_Comm const &                                                    mpi_comm,
  GridData const &                                                    data,
  bool const                                                          construct_multigrid_hierarchy,
  std::function<void(dealii::Triangulation<2> &,
                     PeriodicFacePairs<2> &,
                     unsigned int const,
                     std::vector<unsigned int> const &)> const &      lambda_create_triangulation,
  unsigned int const                                                  global_refinements,
  std::vector<unsigned int> const &                                   vector_local_refinements,
  std::shared_ptr<dealii::RepartitioningPolicyTools::Base<2> const> * partition_policy);

template void
create_triangulation<3>(
  std::shared_ptr<dealii::Triangulation<3>> &                         triangulation,
  PeriodicFacePairs<3> &                                              periodic_face_pairs,
  MPI_Comm const &                                                    mpi_comm,
  GridData const &                                                    data,
  bool const                                                          construct_multigrid_hierarchy,
  std::function<void(dealii::Triangulation<3> &,
                     PeriodicFacePairs<3> &,
                     unsigned int const,
                     std::vector<unsigned int> const &)> const &      lambda_create_triangulation,
  unsigned int const                                                  global_refinements,
  std::vector<unsigned int> const &                                   vector_local_refinements,
  std::shared_ptr<dealii::RepartitioningPolicyTools::Base<3> const> * partition_policy);

template std::vector<unsigned int>
compute_coarse_cell_positions_by_bisection<2>(dealii::Triangulation<2> const & tria);

template std::vector<unsigned int>
compute_coarse_cell_positions_by_bisection<3>(dealii::Triangulation<3> const & tria);

template void
remove_manifolds<2>(dealii::Triangulation<2> & tria);

template void
remove_manifolds<3>(dealii::Triangulation<3> & tria);

template void
create_coarse_triangulations_automatically_from_fine_triangulation<2>(
  dealii::Triangulation<2> const &                               fine_triangulation,
  PeriodicFacePairs<2> const &                                   fine_periodic_face_pairs,
  std::vector<std::shared_ptr<dealii::Triangulation<2> const>> & coarse_triangulations_const,
  std::vector<PeriodicFacePairs<2>> &                            coarse_periodic_face_pairs,
  GridData const &                                               data,
  dealii::RepartitioningPolicyTools::Base<2> const *             partition_policy);

template void
create_coarse_triangulations_automatically_from_fine_triangulation<3>(
  dealii::Triangulation<3> const &                               fine_triangulation,
  PeriodicFacePairs<3> const &                                   fine_periodic_face_pairs,
  std::vector<std::shared_ptr<dealii::Triangulation<3> const>> & coarse_triangulations_const,
  std::vector<PeriodicFacePairs<3>> &                            coarse_periodic_face_pairs,
  GridData const &                                               data,
  dealii::RepartitioningPolicyTools::Base<3> const *             partition_policy);

template void
create_coarse_triangulations_for_fully_distributed_triangulation<2>(
  dealii::Triangulation<2> const &                               fine_triangulation,
  std::vector<std::shared_ptr<dealii::Triangulation<2> const>> & coarse_triangulations_const,
  std::vector<PeriodicFacePairs<2>> &                            coarse_periodic_face_pairs,
  GridData const &                                               data,
  std::function<void(dealii::Triangulation<2> &,
                     PeriodicFacePairs<2> &,
                     unsigned int const,
                     std::vector<unsigned int> const &)> const & lambda_create_triangulation,
  std::vector<unsigned int> const                                vector_local_refinements);

template void
create_coarse_triangulations_for_fully_distributed_triangulation<3>(
  dealii::Triangulation<3> const &                               fine_triangulation,
  std::vector<std::shared_ptr<dealii::Triangulation<3> const>> & coarse_triangulations_const,
  std::vector<PeriodicFacePairs<3>> &                            coarse_periodic_face_pairs,
  GridData const &                                               data,
  std::function<void(dealii::Triangulation<3> &,
                     PeriodicFacePairs<3> &,
                     unsigned int const,
                     std::vector<unsigned int> const &)> const & lambda_create_triangulation,
  std::vector<unsigned int> const                                vector_local_refinements);

template void
create_coarse_triangulations<2>(
  dealii::Triangulation<2> const &                               fine_triangulation,
  PeriodicFacePairs<2> const &                                   fine_periodic_face_pairs,
  std::vector<std::shared_ptr<dealii::Triangulation<2> const>> & coarse_triangulations_const,
  std::vector<PeriodicFacePairs<2>> &                            coarse_periodic_face_pairs,
  GridData const &                                               data,
  std::function<void(dealii::Triangulation<2> &,
                     PeriodicFacePairs<2> &,
                     unsigned int const,
                     std::vector<unsigned int> const &)> const & lambda_create_triangulation,
  std::vector<unsigned int> const                                vector_local_refinements);

template void
create_coarse_triangulations<3>(
  dealii::Triangulation<3> const &                               fine_triangulation,
  PeriodicFacePairs<3> const &                                   fine_periodic_face_pairs,
  std::vector<std::shared_ptr<dealii::Triangulation<3> const>> & coarse_triangulations_const,
  std::vector<PeriodicFacePairs<3>> &                            coarse_periodic_face_pairs,
  GridData const &                                               data,
  std::function<void(dealii::Triangulation<3> &,
                     PeriodicFacePairs<3> &,
                     unsigned int const,
                     std::vector<unsigned int> const &)> const & lambda_create_triangulation,
  std::vector<unsigned int> const                                vector_local_refinements);

template void
create_triangulation<2>(
  Grid<2> &                                                      grid,
  MPI_Comm const &                                               mpi_comm,
  GridData const &                                               data,
  std::function<void(dealii::Triangulation<2> &,
                     PeriodicFacePairs<2> &,
                     unsigned int const,
                     std::vector<unsigned int> const &)> const & lambda_create_triangulation,
  std::vector<unsigned int> const                                vector_local_refinements);

template void
create_triangulation<3>(
  Grid<3> &                                                      grid,
  MPI_Comm const &                                               mpi_comm,
  GridData const &                                               data,
  std::function<void(dealii::Triangulation<3> &,
                     PeriodicFacePairs<3> &,
                     unsigned int const,
                     std::vector<unsigned int> const &)> const & lambda_create_triangulation,
  std::vector<unsigned int> const                                vector_local_refinements);

template void
create_triangulation_with_multigrid<2>(
  Grid<2> &                                                      grid,
  MPI_Comm const &                                               mpi_comm,
  GridData const &                                               data,
  bool const                                                     involves_h_multigrid,
  std::function<void(dealii::Triangulation<2> &,
                     PeriodicFacePairs<2> &,
                     unsigned int const,
                     std::vector<unsigned int> const &)> const & lambda_create_triangulation,
  std::vector<unsigned int> const                                vector_local_refinements);

template void
create_triangulation_with_multigrid<3>(
  Grid<3> &                                                      grid,
  MPI_Comm const &                                               mpi_comm,
  GridData const &                                               data,
  bool const                                                     involves_h_multigrid,
  std::function<void(dealii::Triangulation<3> &,
                     PeriodicFacePairs<3> &,
                     unsigned int const,
                     std::vector<unsigned int> const &)> const & lambda_create_triangulation,
  std::vector<unsigned int> const                                vector_local_refinements);

template void
create_coarse_triangulations_after_coarsening_and_refinement<2>(
  dealii::Triangulation<2> const &                               fine_triangulation,
  PeriodicFacePairs<2> const &                                   fine_periodic_face_pairs,
  std::vector<std::shared_ptr<dealii::Triangulation<2> const>> & coarse_triangulations_const,
  std::vector<PeriodicFacePairs<2>> &                            coarse_periodic_face_pairs,
  GridData const &                                               data,
  bool const                                                     amr_preserves_boundary_cells,
  dealii::RepartitioningPolicyTools::Base<2> const *             partition_policy);

template void
create_coarse_triangulations_after_coarsening_and_refinement<3>(
  dealii::Triangulation<3> const &                               fine_triangulation,
  PeriodicFacePairs<3> const &                                   fine_periodic_face_pairs,
  std::vector<std::shared_ptr<dealii::Triangulation<3> const>> & coarse_triangulations_const,
  std::vector<PeriodicFacePairs<3>> &                            coarse_periodic_face_pairs,
  GridData const &                                               data,
  bool const                                                     amr_preserves_boundary_cells,
  dealii::RepartitioningPolicyTools::Base<3> const *             partition_policy);

template void
create_coarse_triangulations_after_coarsening_and_refinement<2>(
  Grid<2> &        grid,
  GridData const & data,
  bool const       amr_preserves_boundary_cells);

template void
create_coarse_triangulations_after_coarsening_and_refinement<3>(
  Grid<3> &        grid,
  GridData const & data,
  bool const       amr_preserves_boundary_cells);

template void
execute_coarsening_and_refinement<2>(Grid<2> &        grid,
                                     GridData const & data,
                                     bool const       involves_h_multigrid,
                                     bool const       amr_preserves_boundary_cells);

template void
execute_coarsening_and_refinement<3>(Grid<3> &        grid,
                                     GridData const & data,
                                     bool const       involves_h_multigrid,
                                     bool const       amr_preserves_boundary_cells);

template void
read_external_triangulation<2>(dealii::Triangulation<2, 2> & tria, GridData const & data);

template void
read_external_triangulation<3>(dealii::Triangulation<3, 3> & tria, GridData const & data);

} // namespace GridUtilities
} // namespace ExaDG
