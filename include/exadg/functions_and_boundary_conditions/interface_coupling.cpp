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

// deal.II
#include <deal.II/base/mpi.h>
#include <deal.II/base/mpi_remote_point_evaluation.h>
#include <deal.II/grid/grid_tools.h>
#include <deal.II/matrix_free/fe_point_evaluation.h>

// ExaDG
#include <exadg/functions_and_boundary_conditions/interface_coupling.h>
#include <exadg/postprocessor/write_output.h>

namespace ExaDG
{
template<int rank, int dim, typename Number>
InterfaceCoupling<rank, dim, Number>::InterfaceCoupling() : dof_handler_src(nullptr)
{
}

template<int rank, int dim, typename Number>
void
InterfaceCoupling<rank, dim, Number>::setup(
  std::shared_ptr<ContainerInterfaceData<rank, dim, double>> interface_data_dst_,
  dealii::DoFHandler<dim> const &                            dof_handler_src_,
  dealii::Mapping<dim> const &                               mapping_src_,
  std::vector<bool> const &                                  marked_vertices_src_,
  double const                                               tolerance_)
{
  AssertThrow(interface_data_dst_.get(),
              dealii::ExcMessage("Received uninitialized variable. Aborting."));

  if(marked_vertices_src_.size() > 0)
  {
    AssertThrow(marked_vertices_src_.size() ==
                  (unsigned int)dof_handler_src_.get_triangulation().n_vertices(),
                dealii::ExcMessage("Vector marked_vertices_src_ has invalid size."));
  }

  interface_data_dst = interface_data_dst_;
  dof_handler_src    = &dof_handler_src_;
  last_tolerance     = tolerance_;
  ++n_point_searches;

  map_evaluator.clear();

  for(auto quad_index : interface_data_dst->get_quad_indices())
  {
    // exchange quadrature points with their owners
    typename dealii::Utilities::MPI::RemotePointEvaluation<dim>::AdditionalData rpe_data;
    rpe_data.tolerance              = tolerance_;
    rpe_data.enforce_unique_mapping = false;
    rpe_data.rtree_level            = 0;
    rpe_data.marked_vertices        = [marked_vertices_src_]() { return marked_vertices_src_; };

    map_evaluator.emplace(
      quad_index, std::make_unique<dealii::Utilities::MPI::RemotePointEvaluation<dim>>(rpe_data));

    auto const * points = &interface_data_dst->get_array_q_points(quad_index);

    map_evaluator[quad_index]->reinit(*points, dof_handler_src_.get_triangulation(), mapping_src_);

    if(not map_evaluator[quad_index]->all_points_found())
    {
      // get vector of points not found
      std::vector<dealii::Point<dim>> points_not_found;
      points_not_found.reserve(points->size());
      unsigned int n_points_not_found = 0;
      for(unsigned int i = 0; i < points->size(); ++i)
      {
        if(not map_evaluator[quad_index]->point_found(i))
        {
          n_points_not_found += 1;
          points_not_found.push_back((*points)[i]);
        }
      }
      MPI_Comm const mpi_comm = dof_handler_src->get_mpi_communicator();
      n_points_not_found      = dealii::Utilities::MPI::sum(n_points_not_found, mpi_comm);

      std::string const file_name =
        "interface_coupling_quad_index_" + dealii::Utilities::to_string(quad_index);

      write_grid(dof_handler_src->get_triangulation(),
                 mapping_src_,
                 4,
                 "./",
                 file_name,
                 0 /* counter */,
                 mpi_comm);

      write_points_in_dummy_triangulation(
        points_not_found, "./", file_name, 0 /* counter */, mpi_comm);

      AssertThrow(map_evaluator[quad_index]->all_points_found(),
                  dealii::ExcMessage(std::string("Setup of InterfaceCoupling was not successful: " +
                                                 std::to_string(n_points_not_found) +
                                                 " points have not been found.")));
    }
  }
}

template<int rank, int dim, typename Number>
void
InterfaceCoupling<rank, dim, Number>::update_data(VectorType const & dof_vector_src)
{
  dof_vector_src.update_ghost_values();

  for(auto quadrature_index : interface_data_dst->get_quad_indices())
  {
    std::vector<
      typename dealii::FEPointEvaluation<n_components, dim, dim, Number>::value_type> const
      solution_src =
        dealii::VectorTools::point_values<n_components>(*map_evaluator[quadrature_index],
                                                        *dof_handler_src,
                                                        dof_vector_src,
                                                        dealii::VectorTools::EvaluationFlags::avg);

    auto & array_solution_dst = interface_data_dst->get_array_solution(quadrature_index);

    AssertThrow(solution_src.size() == array_solution_dst.size(),
                dealii::ExcMessage("Vectors must have the same length."));

    for(unsigned int i = 0; i < solution_src.size(); ++i)
    {
      array_solution_dst[i] = solution_src[i];
    }
  }
}

template<int rank, int dim, typename Number>
void
InterfaceCoupling<rank, dim, Number>::integrate_transposed(
  VectorType &                                           dof_vector_src,
  quad_index const                                       quad_index_dst,
  std::vector<dealii::Tensor<rank, dim, double>> const & values_dst,
  dealii::AffineConstraints<Number> const &              constraints_src) const
{
  using PointEvaluation = dealii::FEPointEvaluation<n_components, dim, dim, Number>;
  using value_type      = typename PointEvaluation::value_type;

  auto const it = map_evaluator.find(quad_index_dst);
  AssertThrow(it != map_evaluator.end(),
              dealii::ExcMessage("Specified quad_index_dst = " + std::to_string(quad_index_dst) +
                                 " does not exist in map_evaluator."));
  dealii::Utilities::MPI::RemotePointEvaluation<dim> const & evaluator = *it->second;

  // Points found in several cells are evaluated as the average over these
  // cells in update_data(). The transpose distributes the value of such a point
  // equally to these cells.
  std::vector<unsigned int> const & point_ptrs = evaluator.get_point_ptrs();
  AssertThrow(values_dst.size() + 1 == point_ptrs.size(),
              dealii::ExcMessage("Vectors must have the same length."));

  std::vector<value_type> values(values_dst.size());
  for(unsigned int i = 0; i < values_dst.size(); ++i)
  {
    unsigned int const n_cells = point_ptrs[i + 1] - point_ptrs[i];
    if(n_cells > 0)
      values[i] = value_type(values_dst[i]) / static_cast<Number>(n_cells);
  }

  dof_vector_src = 0.0;
  dof_vector_src.zero_out_ghost_values();

  // one evaluator per type of cell
  std::vector<std::unique_ptr<PointEvaluation>> point_evaluations;
  for(dealii::FiniteElement<dim> const & fe : dof_handler_src->get_fe_collection())
    point_evaluations.push_back(
      std::make_unique<PointEvaluation>(evaluator.get_mapping(), fe, dealii::update_values));

  dealii::Vector<Number>                       cell_vector;
  std::vector<dealii::types::global_dof_index> dof_indices;

  auto const integrate_function =
    [&](dealii::ArrayView<value_type const> const &                                   values_cells,
        typename dealii::Utilities::MPI::RemotePointEvaluation<dim>::CellData const & cell_data) {
      for(auto const cell_index : cell_data.cell_indices())
      {
        auto const cell =
          cell_data.get_active_cell_iterator(cell_index)->as_dof_handler_iterator(*dof_handler_src);

        auto const unit_points = cell_data.get_unit_points(cell_index);
        auto const values_cell = cell_data.get_data_view(cell_index, values_cells);

        PointEvaluation & point_evaluation = *point_evaluations[cell->active_fe_index()];
        cell_vector.reinit(cell->get_fe().n_dofs_per_cell());
        dof_indices.resize(cell->get_fe().n_dofs_per_cell());

        point_evaluation.reinit(cell, unit_points);
        for(unsigned int q = 0; q < unit_points.size(); ++q)
          point_evaluation.submit_value(values_cell[q], q);

        point_evaluation.test_and_sum(dealii::make_array_view(cell_vector),
                                      dealii::EvaluationFlags::values);

        cell->get_dof_indices(dof_indices);
        constraints_src.distribute_local_to_global(cell_vector, dof_indices, dof_vector_src);
      }
    };

  std::vector<value_type> buffer;
  evaluator.template process_and_evaluate<value_type>(values, buffer, integrate_function);

  dof_vector_src.compress(dealii::VectorOperation::add);
}

template<int rank, int dim, typename Number>
void
InterfaceCoupling<rank, dim, Number>::snapshot_before_amr()
{
  AssertThrow(interface_data_dst.get() != nullptr and dof_handler_src != nullptr,
              dealii::ExcMessage("InterfaceCoupling::snapshot_before_amr requires initialized "
                                 "coupling."));

  amr_snapshot_hits.clear();
  static constexpr unsigned int n_bin_words  = std::tuple_size<BinaryCellId>::value;
  static constexpr unsigned int n_u32_chunks = 2 * n_bin_words;
  using PackedHit                            = dealii::Tensor<1, n_u32_chunks + dim, double>;

  for(auto const q_index : interface_data_dst->get_quad_indices())
  {
    auto const & evaluator = *map_evaluator.at(q_index);
    auto const   eval_fn   = [&](dealii::ArrayView<PackedHit> const & values_cells,
                               typename dealii::Utilities::MPI::RemotePointEvaluation<
                                 dim>::CellData const & cell_data) {
      for(auto const cell_idx : cell_data.cell_indices())
      {
        auto const         cell     = cell_data.get_active_cell_iterator(cell_idx);
        BinaryCellId const bin_id   = cell->id().template to_binary<dim>();
        auto const         u_pts    = cell_data.get_unit_points(cell_idx);
        auto const         out_view = cell_data.get_data_view(cell_idx, values_cells);
        for(unsigned int q = 0; q < u_pts.size(); ++q)
        {
          PackedHit packed;
          for(unsigned int k = 0; k < n_bin_words; ++k)
          {
            std::uint32_t const lo = static_cast<std::uint32_t>(bin_id[k] & 0xFFFFFFFFULL);
            std::uint32_t const hi = static_cast<std::uint32_t>((bin_id[k] >> 32) & 0xFFFFFFFFULL);
            packed[2 * k]          = static_cast<double>(lo);
            packed[2 * k + 1]      = static_cast<double>(hi);
          }
          for(unsigned int d = 0; d < dim; ++d)
            packed[n_u32_chunks + d] = u_pts[q][d];
          out_view[q] = packed;
        }
      }
    };

    std::vector<PackedHit> const all_hits =
      evaluator.template evaluate_and_process<PackedHit>(eval_fn);
    auto const & point_ptrs = evaluator.get_point_ptrs();
    auto const & old_keys   = interface_data_dst->get_snapshot_point_keys(q_index);
    AssertThrow(old_keys.size() + 1 == point_ptrs.size(), dealii::ExcInternalError());

    auto & hits_by_key = amr_snapshot_hits[q_index];
    for(unsigned int i = 0; i < old_keys.size(); ++i)
    {
      auto const & key = old_keys[i];
      if(hits_by_key.find(key) != hits_by_key.end())
        continue;

      auto & vec = hits_by_key[key];
      vec.reserve(point_ptrs[i + 1] - point_ptrs[i]);
      for(unsigned int p = point_ptrs[i]; p < point_ptrs[i + 1]; ++p)
      {
        BinaryCellId src_bin;
        for(unsigned int k = 0; k < n_bin_words; ++k)
        {
          std::uint64_t const lo = static_cast<std::uint32_t>(all_hits[p][2 * k]);
          std::uint64_t const hi = static_cast<std::uint32_t>(all_hits[p][2 * k + 1]);
          src_bin[k]             = lo | (hi << 32);
        }
        dealii::Point<dim> u_pt;
        for(unsigned int d = 0; d < dim; ++d)
          u_pt[d] = all_hits[p][n_u32_chunks + d];
        vec.emplace_back(src_bin, u_pt);
      }
    }
  }
}

template<int rank, int dim, typename Number>
void
InterfaceCoupling<rank, dim, Number>::rebind_after_amr(
  std::shared_ptr<ContainerInterfaceData<rank, dim, double>> interface_data_dst_,
  dealii::DoFHandler<dim> const &                            dof_handler_src_,
  dealii::Mapping<dim> const &                               mapping_src_)
{
  AssertThrow(interface_data_dst_.get() != nullptr,
              dealii::ExcMessage("InterfaceCoupling::rebind_after_amr received null container."));

  interface_data_dst = interface_data_dst_;
  dof_handler_src    = &dof_handler_src_;
  map_evaluator.clear();

  MPI_Comm const     mpi_comm = dof_handler_src->get_mpi_communicator();
  unsigned int const n_procs  = dealii::Utilities::MPI::n_mpi_processes(mpi_comm);
  unsigned int const my_rank  = dealii::Utilities::MPI::this_mpi_process(mpi_comm);

  // Publish post-AMR active locally owned src cells to deterministic CellId hash buckets
  using SrcOwnerInfo = std::tuple<BinaryCellId, unsigned int, std::pair<int, int>>;
  std::map<unsigned int, std::vector<SrcOwnerInfo>> src_cells_to_buckets;
  for(auto const & cell : dof_handler_src->get_triangulation().active_cell_iterators())
  {
    if(not cell->is_locally_owned())
      continue;
    BinaryCellId const bin_id = cell->id().template to_binary<dim>();
    unsigned int const b =
      ContainerInterfaceData<rank, dim, double>::hash_cell_id_to_rank(bin_id, n_procs);
    src_cells_to_buckets[b].emplace_back(bin_id, my_rank, std::make_pair(cell->level(), cell->index()));
  }
  auto const src_cells_at_buckets =
    dealii::Utilities::MPI::some_to_some(mpi_comm, src_cells_to_buckets);
  std::map<BinaryCellId, std::pair<unsigned int, std::pair<int, int>>> active_src_directory;
  for(auto const & rk : src_cells_at_buckets)
    for(auto const & info : rk.second)
      active_src_directory[std::get<0>(info)] =
        std::make_pair(std::get<1>(info), std::get<2>(info));

  using KeyHitsPush  = std::pair<PointCellKey, std::vector<SrcHit>>;
  using KeyHitsQuery = std::pair<PointCellKey, unsigned int>;
  using KeyHitsReply = std::pair<unsigned int, std::vector<SrcHit>>;
  using SrcJoinQuery =
    std::tuple<BinaryCellId, dealii::Point<dim>, unsigned int, unsigned int, dealii::Point<dim>>;
  using SendCompItem =
    std::tuple<std::pair<int, int>, unsigned int, unsigned int, dealii::Point<dim>, dealii::Point<dim>>;
  using RecvCompItem = std::pair<unsigned int, unsigned int>;

  for(auto const q_index : interface_data_dst->get_quad_indices())
  {
    // 1. Route pre-AMR (dst PointCellKey -> vector<SrcHit>) to post-AMR dst point owners
    std::map<unsigned int, std::vector<KeyHitsPush>> hits_to_buckets;
    auto const snap_it = amr_snapshot_hits.find(q_index);
    if(snap_it != amr_snapshot_hits.end())
    {
      for(auto const & kv : snap_it->second)
      {
        unsigned int const b =
          ContainerInterfaceData<rank, dim, double>::hash_cell_id_to_rank(std::get<0>(kv.first),
                                                                          n_procs);
        hits_to_buckets[b].push_back(kv);
      }
    }
    auto const hits_at_buckets = dealii::Utilities::MPI::some_to_some(mpi_comm, hits_to_buckets);
    std::map<PointCellKey, std::vector<SrcHit>> bucket_hits;
    for(auto const & rk : hits_at_buckets)
      for(auto const & kv : rk.second)
        bucket_hits[kv.first] = kv.second;

    auto const & new_keys    = interface_data_dst->get_post_amr_point_keys(q_index);
    auto const & real_points = interface_data_dst->get_array_q_points(q_index);
    AssertThrow(new_keys.size() == real_points.size(), dealii::ExcInternalError());

    std::map<unsigned int, std::vector<KeyHitsQuery>> key_queries;
    for(unsigned int idx = 0; idx < new_keys.size(); ++idx)
    {
      unsigned int const b =
        ContainerInterfaceData<rank, dim, double>::hash_cell_id_to_rank(std::get<0>(new_keys[idx]),
                                                                        n_procs);
      key_queries[b].emplace_back(new_keys[idx], idx);
    }
    auto const key_queries_at_buckets =
      dealii::Utilities::MPI::some_to_some(mpi_comm, key_queries);

    std::map<unsigned int, std::vector<KeyHitsReply>> key_replies_to_dst;
    for(auto const & req : key_queries_at_buckets)
    {
      auto & out = key_replies_to_dst[req.first];
      out.reserve(req.second.size());
      for(auto const & q_item : req.second)
      {
        auto const found = bucket_hits.find(q_item.first);
        AssertThrow(found != bucket_hits.end(),
                    dealii::ExcMessage(
                      "InterfaceCoupling::rebind_after_amr failed to find pre-AMR hits for "
                      "interface quadrature point."));
        out.emplace_back(q_item.second, found->second);
      }
    }
    auto const key_replies = dealii::Utilities::MPI::some_to_some(mpi_comm, key_replies_to_dst);

    // 2. Join each SrcHit against post-AMR active src cells via src_bin_id hash buckets
    std::map<unsigned int, std::vector<SrcJoinQuery>> join_queries;
    for(auto const & rk : key_replies)
      for(auto const & rep : rk.second)
      {
        unsigned int const new_idx = rep.first;
        for(auto const & hit : rep.second)
        {
          unsigned int const b =
            ContainerInterfaceData<rank, dim, double>::hash_cell_id_to_rank(hit.first, n_procs);
          join_queries[b].emplace_back(hit.first, hit.second, my_rank, new_idx, real_points[new_idx]);
        }
      }

    auto const join_at_buckets = dealii::Utilities::MPI::some_to_some(mpi_comm, join_queries);
    std::map<unsigned int, std::vector<SendCompItem>> send_to_src;
    std::map<unsigned int, std::vector<RecvCompItem>> recv_to_dst;
    for(auto const & rk : join_at_buckets)
      for(auto const & jq : rk.second)
      {
        auto const found = active_src_directory.find(std::get<0>(jq));
        if(found == active_src_directory.end())
          continue;

        unsigned int const        src_rank   = found->second.first;
        std::pair<int, int> const level_idx  = found->second.second;
        unsigned int const        dst_rank   = std::get<2>(jq);
        unsigned int const        dst_pt_idx = std::get<3>(jq);

        send_to_src[src_rank].emplace_back(
          level_idx, dst_rank, dst_pt_idx, std::get<1>(jq), std::get<4>(jq));
        recv_to_dst[dst_rank].emplace_back(src_rank, dst_pt_idx);
      }

    auto const local_send_items = dealii::Utilities::MPI::some_to_some(mpi_comm, send_to_src);
    auto const local_recv_items = dealii::Utilities::MPI::some_to_some(mpi_comm, recv_to_dst);

    dealii::GridTools::internal::DistributedComputePointLocationsInternal<dim, dim> data;
    data.n_searched_points = static_cast<unsigned int>(new_keys.size());
    for(auto const & rk : local_send_items)
      for(auto const & item : rk.second)
        data.send_components.emplace_back(std::get<0>(item),
                                          std::get<1>(item),
                                          std::get<2>(item),
                                          std::get<3>(item),
                                          std::get<4>(item),
                                          0u);
    for(auto const & rk : local_recv_items)
      for(auto const & item : rk.second)
        data.recv_components.emplace_back(item.first, item.second, 0u);

    data.finalize_setup();

    typename dealii::Utilities::MPI::RemotePointEvaluation<dim>::AdditionalData rpe_data;
    rpe_data.tolerance              = last_tolerance;
    rpe_data.enforce_unique_mapping = false;
    rpe_data.rtree_level            = 0;

    auto evaluator = std::make_unique<dealii::Utilities::MPI::RemotePointEvaluation<dim>>(rpe_data);
    evaluator->reinit(data, dof_handler_src_.get_triangulation(), mapping_src_);
    AssertThrow(evaluator->all_points_found(),
                dealii::ExcMessage("InterfaceCoupling::rebind_after_amr: not all interface points "
                                   "matched active post-AMR source cells."));
    map_evaluator.emplace(q_index, std::move(evaluator));
  }

  amr_snapshot_hits.clear();
}

template class InterfaceCoupling<0, 2, float>;
template class InterfaceCoupling<1, 2, float>;
template class InterfaceCoupling<0, 3, float>;
template class InterfaceCoupling<1, 3, float>;

template class InterfaceCoupling<0, 2, double>;
template class InterfaceCoupling<1, 2, double>;
template class InterfaceCoupling<0, 3, double>;
template class InterfaceCoupling<1, 3, double>;

} // namespace ExaDG
